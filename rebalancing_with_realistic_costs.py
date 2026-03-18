"""
포트폴리오 리밸런싱 시스템 (거래비용 반영)

21일마다 리밸런싱:
1. 현재 비중 + 21일 수익률 → 실제 비중 계산
2. GMP 비중으로 역최적화 → 내재 초과수익률
3. LSTM Views + Black-Litterman → 기대수익률
4. 현재 포트폴리오 비중으로 한계 SCR → 페널티
5. 21일 후 공분산 계산
6. MVO로 최적 비중 도출
7. 리밸런싱 시 거래비용 차감
8. 누적 수익률 추적
"""

import pandas as pd
import numpy as np

# 모듈 임포트
from calculate_historical_covariance import get_covariance_matrix
from reverse_optimization import reverse_optimization
from MCR import compute_marginal_mcr, compute_mcr, CorrConfig
from black_litterman import black_litterman
from load_omega import get_omega_matrix
from mvo import mean_variance_optimization
from calculate_actual_weights import calculate_actual_weights_after_period


# 설정
START_DATE = "2025-01-02"
END_DATE = "2026-02-11"  # 2025년 1월부터 전체 데이터 끝까지

# 리밸런싱 설정 (Calendar + Threshold 혼합 방식)
CALENDAR_REBALANCING_DAYS = 63  # 3개월 (약 63영업일)
THRESHOLD_CHECK_DAYS = 5  # 매주(5영업일)마다 threshold 체크
THRESHOLD_PERCENTAGE = 0.10  # 자산군 비중 변화 임계값 (±10%)

TOTAL_VALUE = 20e12  # 20조원
RISK_AVERSION = 2.5
CAPITAL_COST = 0.05
SCR_MULTIPLIER = 1.8
TAU = 0.025
SCR_PENALTY_CONFIDENCE = 0.1
SCR_LIMIT_RATIO = 999.0  # 전체 포트폴리오 가치 대비 SCR 상한 (제약 없음)

# 거래비용 설정 (자산별로 설정 가능)
TRANSACTION_COSTS = {
    "DM Stocks": 0.0012,      # 12bp
    "EM Stocks": 0.0018,      # 18bp
    "Korea Stocks": 0.0008,   # 8bp
    "Global Treasury": 0.00015, # 1.5bp
    "Global Corp IG": 0.0004,   # 4bp
    "Global Corp HY": 0.0020,   # 20bp
    "Korea Corp": 0.0004       # 4bp
}

ASSET_NAME_MAPPING = {
    "DM Stocks": "MSCI World Index",
    "EM Stocks": "MSCI Emerging Markets Index",
    "Korea Stocks": "MSCI Korea Index",
    "Global Corp IG": "Bloomberg Global Aggregate Corporate Total Return",
    "Global Corp HY": "Bloomberg Global High Yield Total Return",
    "Global Treasury": "Bloomberg Global Treasury Total Return",
    "Korea Corp": "국내(KRW) 회사채 Total Return 지수",
}

EQUITY_BUCKET_MAP = {
    "MSCI World Index": "DM",
    "MSCI Emerging Markets Index": "EM",
    "MSCI Korea Index": "EM",
}

CORR_CONFIG = CorrConfig(
    equity_dm_em=0.75,
    equity_fx=-0.25,
    market_credit=0.25,
)


# Bid-Ask Spread 비용
SPREAD_COSTS = {
    "DM Stocks": 0.0005,        # 5bp
    "EM Stocks": 0.0010,        # 10bp (유동성 낮음)
    "Korea Stocks": 0.0003,     # 3bp
    "Global Treasury": 0.0002,  # 2bp (유동성 높음)
    "Global Corp IG": 0.0005,   # 5bp
    "Global Corp HY": 0.0015,   # 15bp (유동성 낮음)
    "Korea Corp": 0.0005        # 5bp
}

# 최소 거래 단위 제약
MIN_TRADE_THRESHOLD = 0.005  # 0.5% 미만 변화는 거래 안 함

# Slippage 설정 (티어 기반)
SLIPPAGE_THRESHOLDS = {
    'small': 50_000_000_000,    # 500억
    'medium': 100_000_000_000,  # 1000억
    'large': 200_000_000_000    # 2000억
}

SLIPPAGE_RATES = {
    'small': 0.0001,    # 1bp
    'medium': 0.0003,   # 3bp
    'large': 0.0007,    # 7bp
    'xlarge': 0.0015    # 15bp
}

# 자산별 유동성 배수
LIQUIDITY_MULTIPLIER = {
    "DM Stocks": 1.0,
    "EM Stocks": 1.5,
    "Korea Stocks": 0.8,
    "Global Treasury": 0.5,
    "Global Corp IG": 1.0,
    "Global Corp HY": 2.0,
    "Korea Corp": 1.2
}


def calculate_slippage(trade_amount, asset):
    """거래량 기반 슬리피지 계산 (티어 방식)"""
    multiplier = LIQUIDITY_MULTIPLIER.get(asset, 1.0)

    if trade_amount < SLIPPAGE_THRESHOLDS['small']:
        base_slippage = SLIPPAGE_RATES['small']
    elif trade_amount < SLIPPAGE_THRESHOLDS['medium']:
        base_slippage = SLIPPAGE_RATES['medium']
    elif trade_amount < SLIPPAGE_THRESHOLDS['large']:
        base_slippage = SLIPPAGE_RATES['large']
    else:
        base_slippage = SLIPPAGE_RATES['xlarge']

    return base_slippage * multiplier


def calculate_transaction_cost(old_weights, new_weights, portfolio_value, cost_dict):
    """
    현실적인 거래비용 계산 (수수료 + 스프레드 + 슬리피지)

    Parameters:
    -----------
    old_weights : pd.Series
        리밸런싱 전 비중
    new_weights : pd.Series
        리밸런싱 후 비중
    portfolio_value : float
        현재 포트폴리오 가치
    cost_dict : dict
        자산별 거래수수료율

    Returns:
    --------
    dict : 거래비용 상세 정보
    """
    weight_changes = (new_weights - old_weights).copy()

    # 최소 거래 단위 제약 적용
    for asset in weight_changes.index:
        if abs(weight_changes[asset]) < MIN_TRADE_THRESHOLD:
            weight_changes[asset] = 0.0

    # 비용 집계
    costs_by_asset = {}
    total_fee = 0.0
    total_spread = 0.0
    total_slippage = 0.0

    for asset in weight_changes.index:
        if weight_changes[asset] == 0:
            costs_by_asset[asset] = 0.0
            continue

        trade_amount = abs(weight_changes[asset]) * portfolio_value

        # 1. 거래 수수료
        fee_rate = cost_dict.get(asset, 0.001)
        fee = trade_amount * fee_rate

        # 2. Bid-Ask Spread (평균적으로 스프레드의 절반 손실)
        spread_rate = SPREAD_COSTS.get(asset, 0.0005)
        spread_cost = trade_amount * (spread_rate / 2)

        # 3. Slippage
        slippage_rate = calculate_slippage(trade_amount, asset)
        slippage_cost = trade_amount * slippage_rate

        total_fee += fee
        total_spread += spread_cost
        total_slippage += slippage_cost

        costs_by_asset[asset] = fee + spread_cost + slippage_cost

    total_cost = total_fee + total_spread + total_slippage

    return {
        'total_cost': total_cost,
        'cost_ratio': total_cost / portfolio_value if portfolio_value > 0 else 0,
        'costs_by_asset': costs_by_asset,
        'weight_changes': weight_changes,
        'total_fee': total_fee,
        'total_spread': total_spread,
        'total_slippage': total_slippage
    }


def check_rebalancing_needed(current_weights, last_week_weights, days_since_last_rebalancing,
                             calendar_days=CALENDAR_REBALANCING_DAYS,
                             threshold_pct=THRESHOLD_PERCENTAGE):
    """
    리밸런싱이 필요한지 체크 (Calendar + Threshold 혼합 방식)

    Parameters:
    -----------
    current_weights : pd.Series
        현재 드리프트된 비중 (위험자산만)
    last_week_weights : pd.Series
        전주(5영업일 전) 비중 (위험자산만)
    days_since_last_rebalancing : int
        마지막 리밸런싱 이후 경과 영업일 수
    calendar_days : int
        Calendar 방식: 이 일수가 지나면 무조건 리밸런싱 (기본값: 63영업일 = 3개월)
    threshold_pct : float
        Threshold 방식: 전주 대비 비중 변화율 임계값 (기본값: 0.25 = 25%)

    Returns:
    --------
    dict : {
        'rebalancing_needed': bool,
        'reason': str ('calendar', 'threshold', 'none'),
        'days_since_last': int,
        'max_drift_pct': float,
        'max_drift_asset': str
    }
    """
    # 1. Calendar 조건: 일정 기간 경과 (3개월)
    if days_since_last_rebalancing >= calendar_days:
        return {
            'rebalancing_needed': True,
            'reason': 'calendar',
            'days_since_last': days_since_last_rebalancing,
            'max_drift_pct': None,
            'max_drift_asset': None
        }

    # 2. Threshold 조건: 전주 대비 절대 비중 변화율이 임계값 초과
    if last_week_weights is None:
        # 전주 비중이 없으면 threshold 체크 불가
        return {
            'rebalancing_needed': False,
            'reason': 'none',
            'days_since_last': days_since_last_rebalancing,
            'max_drift_pct': None,
            'max_drift_asset': None
        }

    # 절대 비중으로 변화율 계산 (정규화하지 않음)
    # 예: 60% → 75% = (75-60)/60 = +25%
    weight_drift_pct = {}
    for asset in last_week_weights.index:
        if last_week_weights[asset] > 1e-6:  # 전주 비중이 0.0001% 이상인 경우만
            if asset in current_weights.index:
                current_weight = current_weights[asset]
                drift = (current_weight - last_week_weights[asset]) / last_week_weights[asset]
                weight_drift_pct[asset] = drift

    if len(weight_drift_pct) > 0:
        weight_drift_pct = pd.Series(weight_drift_pct)

        # 절댓값 기준으로 최대 변화율
        max_drift_asset = weight_drift_pct.abs().idxmax()
        max_drift_pct = weight_drift_pct[max_drift_asset]

        if abs(max_drift_pct) >= threshold_pct:
            return {
                'rebalancing_needed': True,
                'reason': 'threshold',
                'days_since_last': days_since_last_rebalancing,
                'max_drift_pct': max_drift_pct,
                'max_drift_asset': max_drift_asset
            }
        else:
            # Threshold 미달이지만 변화는 있음
            return {
                'rebalancing_needed': False,
                'reason': 'none',
                'days_since_last': days_since_last_rebalancing,
                'max_drift_pct': max_drift_pct,
                'max_drift_asset': max_drift_asset
            }

    # 3. 리밸런싱 불필요
    return {
        'rebalancing_needed': False,
        'reason': 'none',
        'days_since_last': days_since_last_rebalancing,
        'max_drift_pct': None,
        'max_drift_asset': None
    }


def rebalance_portfolio(
    current_date,
    current_weights,
    gmp_weights_df,
    scr_shocks_df,
    predicted_returns_df,
    rf_us_df,
    rf_kr_df,
    returns_df,
    portfolio_value
):
    """
    단일 리밸런싱 실행 (거래비용 반영)

    Parameters:
    -----------
    current_date : str or Timestamp
        현재 리밸런싱 날짜
    current_weights : pd.Series
        현재 포트폴리오 비중
    gmp_weights_df : pd.DataFrame
        GMP 비중 데이터
    scr_shocks_df : pd.DataFrame
        SCR 충격 데이터
    predicted_returns_df : pd.DataFrame
        LSTM 예측 총수익률
    rf_us_df : pd.DataFrame
        미국 무위험 수익률 (BL 계산용)
    rf_kr_df : pd.DataFrame
        한국 무위험 수익률 (MVO Sharpe Ratio용)
    returns_df : pd.DataFrame
        실제 수익률 데이터
    portfolio_value : float
        현재 포트폴리오 가치

    Returns:
    --------
    dict : 리밸런싱 결과
    """
    current_date = pd.Timestamp(current_date)

    print(f"\n{'='*80}")
    print(f"리밸런싱: {current_date.date()}")
    print(f"{'='*80}")

    # 1. 현재 비중 출력
    print(f"\n[현재 포트폴리오 비중]")
    for asset, weight in current_weights.items():
        print(f"  {asset:20s}: {weight*100:6.2f}%")

    # 2. GMP 비중으로 역최적화
    gmp_weights = gmp_weights_df.loc[current_date]
    cov_matrix = get_covariance_matrix()
    asset_order = cov_matrix.index
    gmp_weights = gmp_weights.reindex(asset_order)
    if gmp_weights.isna().any():
        missing = gmp_weights[gmp_weights.isna()].index.tolist()
        raise ValueError(f"GMP weights missing for assets on {current_date.date()}: {missing}")

    implied_excess_returns = reverse_optimization(
        market_weights=gmp_weights,
        cov_matrix=cov_matrix,
        risk_aversion=RISK_AVERSION
    )

    print(f"\n[1단계] 역최적화 - 내재 초과수익률 (GMP 비중 기준)")
    for asset, ret in implied_excess_returns.items():
        print(f"  {asset:20s}: {ret*100:6.2f}%")

    # GMP Tangency 포트폴리오 계산 (SCR 제약 적용)
    # 전체 포트폴리오 가치 = 현재 가치 (리밸런싱 전 실제 가치, 거래비용 차감 전)
    total_portfolio_value = portfolio_value
    scr_limit = total_portfolio_value * SCR_LIMIT_RATIO

    # GMP 비중의 SCR 계산
    mapped_index_gmp = [ASSET_NAME_MAPPING[name] for name in gmp_weights.index]
    portfolio_df_gmp = pd.DataFrame({
        "asset_name": mapped_index_gmp,
        "비중": gmp_weights.values,
        "V": gmp_weights.values * portfolio_value,
    })
    merged_gmp = portfolio_df_gmp.merge(scr_shocks_df, on="asset_name", how="left")
    merged_gmp = merged_gmp.rename(columns={"asset_name": "Unnamed: 0"})

    scr_result_gmp = compute_mcr(
        df=merged_gmp,
        corr=CORR_CONFIG,
        equity_bucket_map=EQUITY_BUCKET_MAP,
        portfolio_weights=gmp_weights,
        total_value=portfolio_value
    )
    gmp_scr = scr_result_gmp['MCR_total']

    print(f"\n[GMP Tangency] SCR 제약 적용")
    print(f"  SCR 상한: {scr_limit/1e12:.4f}조원 ({SCR_LIMIT_RATIO*100:.1f}%)")
    print(f"  GMP 포트폴리오 SCR: {gmp_scr/1e12:.4f}조원 ({gmp_scr/portfolio_value*100:.2f}%)")

    if gmp_scr > scr_limit:
        # SCR이 상한을 초과하면 위험자산 비중을 줄이고 현금 추가
        gmp_scaling_factor = scr_limit / gmp_scr
        gmp_tangency_weights = gmp_weights * gmp_scaling_factor
        gmp_cash_weight = 1 - gmp_scaling_factor

        print(f"  ⚠️  SCR 상한 초과! 위험자산 축소 및 현금 추가")
        print(f"  축소 비율: {gmp_scaling_factor*100:.2f}%")
        print(f"  현금 비중: {gmp_cash_weight*100:.2f}%")
    else:
        # SCR이 상한 이하면 그대로 사용
        gmp_tangency_weights = gmp_weights
        gmp_cash_weight = 0.0
        print(f"  ✓ SCR 상한 준수")
        print(f"  현금 비중: 0.00%")

    print(f"\n[GMP 최종 포트폴리오 비중 (현금 포함)]")
    if gmp_cash_weight > 0.0001:
        print(f"  {'Cash':20s}: {gmp_cash_weight*100:6.2f}%")
    for asset, weight in gmp_tangency_weights.items():
        if weight > 0.0001:
            print(f"  {asset:20s}: {weight*100:6.2f}%")

    # 3. 한계 SCR 계산
    mapped_index = [ASSET_NAME_MAPPING[name] for name in current_weights.index]
    portfolio_df = pd.DataFrame({
        "asset_name": mapped_index,
        "비중": current_weights.values,
        "V": current_weights.values * portfolio_value,
    })
    merged = portfolio_df.merge(scr_shocks_df, on="asset_name", how="left")
    merged = merged.rename(columns={"asset_name": "Unnamed: 0"})

    scr_result = compute_mcr(
        df=merged,
        corr=CORR_CONFIG,
        equity_bucket_map=EQUITY_BUCKET_MAP,
        portfolio_weights=current_weights,
        total_value=portfolio_value
    )
    total_scr = scr_result['MCR_total']

    marginal_df = compute_marginal_mcr(
        df=merged,
        corr=CORR_CONFIG,
        equity_bucket_map=EQUITY_BUCKET_MAP,
        portfolio_weights=current_weights,
        total_value=portfolio_value
    )

    reverse_mapping = {v: k for k, v in ASSET_NAME_MAPPING.items()}
    marginal_mcr = pd.Series({
        reverse_mapping[scr_name]: value
        for scr_name, value in marginal_df.set_index("asset_name")["marginal_mcr"].items()
        if scr_name in reverse_mapping
    })
    marginal_mcr = marginal_mcr.reindex(current_weights.index)

    scr_penalty = marginal_mcr * SCR_MULTIPLIER * CAPITAL_COST

    print(f"\n[2단계] SCR 및 페널티 (현재 포트폴리오 비중 기준)")
    print(f"  총 SCR                : {total_scr/1e12:.4f}조원  ({total_scr/portfolio_value*100:.2f}%)")
    print(f"  {'자산':20s}  {'한계SCR':>10}  {'SCR 페널티':>10}")
    print(f"  {'-'*38}")
    for asset in current_weights.index:
        print(f"  {asset:20s}  {marginal_mcr[asset]:>10.4f}  {scr_penalty[asset]*100:>9.2f}%")

    # 4. LSTM Views
    rf_us_rate = rf_us_df.loc[current_date, 'Annualized_LogReturn']
    lstm_monthly_returns = predicted_returns_df.loc[current_date].reindex(asset_order)
    if lstm_monthly_returns.isna().any():
        missing = lstm_monthly_returns[lstm_monthly_returns.isna()].index.tolist()
        raise ValueError(f"Predicted returns missing for assets on {current_date.date()}: {missing}")

    lstm_total_returns = lstm_monthly_returns * 12
    lstm_excess_returns = lstm_total_returns - rf_us_rate

    print(f"\n[3단계] LSTM Views (미국 무위험수익률 {rf_us_rate:.2%} 차감)")
    for asset in asset_order:
        print(f"  {asset:20s}: 월간 {lstm_monthly_returns[asset]*100:6.2f}% → 연간 {lstm_total_returns[asset]*100:6.2f}% → 초과 {lstm_excess_returns[asset]*100:6.2f}%")

    # 5. LSTM only Black-Litterman
    n = len(asset_order)
    rf_kr_rate = rf_kr_df.loc[current_date, 'Annualized_LogReturn']

    P_lstm_only = np.eye(n)
    Q_lstm_only = lstm_excess_returns.values
    omega_lstm_only = get_omega_matrix()

    bl_excess_returns_lstm_only = black_litterman(
        implied_excess_returns=implied_excess_returns,
        cov_matrix=cov_matrix,
        P=P_lstm_only,
        Q=Q_lstm_only,
        tau=TAU,
        omega=omega_lstm_only
    )

    bl_total_returns_lstm_only = bl_excess_returns_lstm_only.copy()
    for asset in bl_total_returns_lstm_only.index:
        if asset in ['Korea Corp', 'Korea Stocks']:
            bl_total_returns_lstm_only[asset] += rf_kr_rate
        else:
            bl_total_returns_lstm_only[asset] += rf_us_rate

    print(f"\n[4-A단계] LSTM Views만 사용 → Black-Litterman 총수익률")
    for asset, ret in bl_total_returns_lstm_only.items():
        print(f"  {asset:20s}: {ret*100:6.2f}%")

    mvo_result_lstm_only = mean_variance_optimization(
        expected_returns=bl_total_returns_lstm_only,
        cov_matrix=cov_matrix,
        risk_free_rate=rf_kr_rate
    )

    optimal_weights_lstm_only = mvo_result_lstm_only['weights']
    print(f"\n[4-B단계] MVO 최적 비중 (LSTM only)")
    for asset, weight in optimal_weights_lstm_only.items():
        if weight > 0.0001:
            print(f"  {asset:20s}: {weight*100:6.2f}%")
    print(f"\n  예상 수익률: {mvo_result_lstm_only['return']:.2%}  |  변동성: {mvo_result_lstm_only['volatility']:.2%}  |  샤프 비율: {mvo_result_lstm_only['sharpe_ratio']:.4f}")

    # 6. LSTM + SCR Views 결합
    P = np.vstack([np.eye(n), np.eye(n)])
    scr_penalty_aligned = scr_penalty.reindex(asset_order)
    implied_excess_returns_aligned = implied_excess_returns.reindex(asset_order)
    Q = np.concatenate([
        lstm_excess_returns.values,
        implied_excess_returns_aligned.values - scr_penalty_aligned.values
    ])

    lstm_omega = get_omega_matrix()
    P_scr = np.eye(n)
    tau_Sigma = TAU * cov_matrix.values
    scr_omega_diag = np.diag(P_scr @ tau_Sigma @ P_scr.T) / SCR_PENALTY_CONFIDENCE
    scr_omega = np.diag(scr_omega_diag)

    omega_combined = np.block([
        [lstm_omega, np.zeros((n, n))],
        [np.zeros((n, n)), scr_omega]
    ])

    bl_excess_returns = black_litterman(
        implied_excess_returns=implied_excess_returns,
        cov_matrix=cov_matrix,
        P=P,
        Q=Q,
        tau=TAU,
        omega=omega_combined
    )

    bl_total_returns = bl_excess_returns.copy()
    for asset in bl_total_returns.index:
        if asset in ['Korea Corp', 'Korea Stocks']:
            bl_total_returns[asset] += rf_kr_rate
        else:
            bl_total_returns[asset] += rf_us_rate

    print(f"\n[5단계] LSTM + SCR Views 결합 → Black-Litterman 총수익률")
    for asset, ret in bl_total_returns.items():
        rf_used = "KRW" if asset in ['Korea Corp', 'Korea Stocks'] else "USD"
        print(f"  {asset:20s}: {ret*100:6.2f}% ({rf_used} RF)")

    # 7. MVO (Tangency Portfolio - 위험자산만)
    mvo_result = mean_variance_optimization(
        expected_returns=bl_total_returns,
        cov_matrix=cov_matrix,
        risk_free_rate=rf_kr_rate
    )

    tangency_weights = mvo_result['weights']
    print(f"\n[6단계] MVO Tangency 포트폴리오 비중 (위험자산만, LSTM + SCR 결합)")
    for asset, weight in tangency_weights.items():
        if weight > 0.0001:
            print(f"  {asset:20s}: {weight*100:6.2f}%")
    print(f"\n  예상 수익률: {mvo_result['return']:.2%}  |  변동성: {mvo_result['volatility']:.2%}  |  샤프 비율: {mvo_result['sharpe_ratio']:.4f}")

    # 8. SCR 제약 적용 및 현금 비중 계산
    # scr_limit은 이미 위에서 계산됨 (전체 포트폴리오 가치의 25%)

    # Tangency 포트폴리오의 SCR 계산
    mapped_index_tangency = [ASSET_NAME_MAPPING[name] for name in tangency_weights.index]
    portfolio_df_tangency = pd.DataFrame({
        "asset_name": mapped_index_tangency,
        "비중": tangency_weights.values,
        "V": tangency_weights.values * portfolio_value,
    })
    merged_tangency = portfolio_df_tangency.merge(scr_shocks_df, on="asset_name", how="left")
    merged_tangency = merged_tangency.rename(columns={"asset_name": "Unnamed: 0"})

    scr_result_tangency = compute_mcr(
        df=merged_tangency,
        corr=CORR_CONFIG,
        equity_bucket_map=EQUITY_BUCKET_MAP,
        portfolio_weights=tangency_weights,
        total_value=portfolio_value
    )
    tangency_scr = scr_result_tangency['MCR_total']

    print(f"\n[7단계] SCR 제약 적용 및 현금 비중 계산")
    print(f"  SCR 상한: {scr_limit/1e12:.4f}조원 ({SCR_LIMIT_RATIO*100:.1f}%)")
    print(f"  Tangency 포트폴리오 SCR: {tangency_scr/1e12:.4f}조원 ({tangency_scr/portfolio_value*100:.2f}%)")

    if tangency_scr > scr_limit:
        # SCR이 상한을 초과하면 위험자산 비중을 줄이고 현금 추가
        scaling_factor = scr_limit / tangency_scr
        optimal_weights = tangency_weights * scaling_factor
        cash_weight = 1 - scaling_factor

        print(f"  ⚠️  SCR 상한 초과! 위험자산 축소 및 현금 추가")
        print(f"  축소 비율: {scaling_factor*100:.2f}%")
        print(f"  현금 비중: {cash_weight*100:.2f}%")
    else:
        # SCR이 상한 이하면 그대로 사용
        optimal_weights = tangency_weights
        cash_weight = 0.0
        print(f"  ✓ SCR 상한 준수")
        print(f"  현금 비중: 0.00%")

    print(f"\n[최종 포트폴리오 비중 (현금 포함)]")
    if cash_weight > 0.0001:
        print(f"  {'Cash':20s}: {cash_weight*100:6.2f}%")
    for asset, weight in optimal_weights.items():
        if weight > 0.0001:
            print(f"  {asset:20s}: {weight*100:6.2f}%")

    # 9. 거래비용 계산 (BL+SCR 전략)
    cost_info = calculate_transaction_cost(
        old_weights=current_weights,
        new_weights=optimal_weights,
        portfolio_value=portfolio_value,
        cost_dict=TRANSACTION_COSTS
    )

    print(f"\n[8단계] 거래비용 계산 (BL+SCR 전략)")
    print(f"  총 거래비용: {cost_info['total_cost']/1e12:.4f}조원 ({cost_info['cost_ratio']*100:.4f}%)")
    print(f"  {'자산':20s}  {'비중 변화':>10}  {'거래비용':>12}")
    print(f"  {'-'*48}")
    for asset in optimal_weights.index:
        if cost_info['weight_changes'][asset] > 0.0001:
            print(f"  {asset:20s}  {cost_info['weight_changes'][asset]*100:>9.2f}%  {cost_info['costs_by_asset'][asset]/1e9:>10.2f}억원")

    # GMP 전략 거래비용 계산
    cost_info_gmp = calculate_transaction_cost(
        old_weights=current_weights,
        new_weights=gmp_tangency_weights,
        portfolio_value=portfolio_value,
        cost_dict=TRANSACTION_COSTS
    )

    print(f"\n[GMP 전략 거래비용]")
    print(f"  총 거래비용: {cost_info_gmp['total_cost']/1e12:.4f}조원 ({cost_info_gmp['cost_ratio']*100:.4f}%)")

    # 거래비용 차감 후 포트폴리오 가치
    portfolio_value_after_cost = portfolio_value - cost_info['total_cost']
    gmp_portfolio_value_after_cost = portfolio_value - cost_info_gmp['total_cost']

    return {
        'date': current_date,
        'current_weights': current_weights,
        # BL+SCR 전략
        'optimal_weights': optimal_weights,
        'tangency_weights': tangency_weights,
        'cash_weight': cash_weight,
        'optimal_weights_lstm_only': optimal_weights_lstm_only,
        # GMP 전략
        'gmp_weights': gmp_weights,
        'gmp_tangency_weights': gmp_tangency_weights,
        'gmp_cash_weight': gmp_cash_weight,
        'gmp_scr': gmp_scr,
        # 공통
        'implied_excess_returns': implied_excess_returns,
        'bl_excess_returns': bl_excess_returns,
        'bl_total_returns': bl_total_returns,
        'total_scr': total_scr,
        'tangency_scr': tangency_scr,
        'scr_limit': scr_limit,
        'marginal_mcr': marginal_mcr,
        'scr_penalty': scr_penalty,
        'expected_return': mvo_result['return'],
        'volatility': mvo_result['volatility'],
        'sharpe_ratio': mvo_result['sharpe_ratio'],
        'rf_us_rate': rf_us_rate,
        'rf_kr_rate': rf_kr_rate,
        'cov_matrix': cov_matrix,
        'asset_order': asset_order,
        # BL+SCR 거래비용
        'transaction_cost': cost_info['total_cost'],
        'transaction_cost_ratio': cost_info['cost_ratio'],
        'costs_by_asset': cost_info['costs_by_asset'],
        'portfolio_value_before_cost': portfolio_value,
        'portfolio_value_after_cost': portfolio_value_after_cost,
        # GMP 거래비용
        'gmp_transaction_cost': cost_info_gmp['total_cost'],
        'gmp_transaction_cost_ratio': cost_info_gmp['cost_ratio'],
        'gmp_costs_by_asset': cost_info_gmp['costs_by_asset'],
        'gmp_portfolio_value_after_cost': gmp_portfolio_value_after_cost,
    }


def run_rebalancing_strategy():
    """
    전체 리밸런싱 전략 실행 (거래비용 반영)
    """
    print("="*80)
    print("포트폴리오 리밸런싱 시스템 시작 (거래비용 반영)")
    print("="*80)

    # 데이터 로드
    print("\n[데이터 로드]")
    gmp_weights_df = pd.read_csv("gmp_weights.csv", index_col=0, parse_dates=True)
    scr_shocks_df = pd.read_excel("MCR.xlsx").rename(columns={"Unnamed: 0": "asset_name"})
    scr_shocks_df = scr_shocks_df[["asset_name", "주식", "외환", "신용"]]
    predicted_returns_df = pd.read_csv("predicted_returns_2025_onward.csv", index_col=0, parse_dates=True)
    returns_df = pd.read_csv("gmp_returns.csv", index_col=0, parse_dates=True)

    # 무위험 수익률 로드
    rf_us_df = pd.read_csv("risk_free_rate_log_annualized.csv", parse_dates=['Date'])
    rf_us_df = rf_us_df.set_index('Date')

    rf_kr_monthly = pd.read_csv("시장금리(월,분기,년)_17204226.csv", header=None, names=['date', 'rate'])
    rf_kr_monthly['date'] = pd.to_datetime(rf_kr_monthly['date'])
    rf_kr_monthly = rf_kr_monthly.set_index('date')
    rf_kr_daily = rf_kr_monthly.reindex(returns_df.index, method='ffill')
    rf_kr_df = pd.DataFrame({
        'Annualized_LogReturn': np.log(1 + rf_kr_daily['rate'] / 100)
    }, index=rf_kr_daily.index)

    # 오메가 차원 검증
    omega = get_omega_matrix()
    n_assets = returns_df.shape[1]
    if omega.shape != (n_assets, n_assets):
        raise ValueError(
            f"Omega shape {omega.shape} does not match asset dimension {(n_assets, n_assets)}"
        )

    print("데이터 로드 완료")

    # 유효한 거래일 목록 생성
    start_date = pd.Timestamp(START_DATE)
    end_date = pd.Timestamp(END_DATE)

    valid_dates = returns_df.index[(returns_df.index >= start_date) & (returns_df.index <= end_date)]
    valid_dates = valid_dates[
        valid_dates.isin(gmp_weights_df.index)
        & valid_dates.isin(predicted_returns_df.index)
        & valid_dates.isin(rf_us_df.index)
        & valid_dates.isin(rf_kr_df.index)
    ]

    if len(valid_dates) == 0:
        raise ValueError("No valid dates found in the requested period")

    print(f"\n[리밸런싱 방식: Calendar + Threshold 혼합]")
    print(f"  - Calendar: {CALENDAR_REBALANCING_DAYS}영업일(약 3개월)마다 무조건 리밸런싱")
    print(f"  - Threshold: 매주({THRESHOLD_CHECK_DAYS}영업일)마다 체크, 자산군 비중 변화 ±{THRESHOLD_PERCENTAGE*100}% 초과 시 리밸런싱")
    print(f"\n분석 기간: {valid_dates[0].date()} ~ {valid_dates[-1].date()}")
    print(f"총 영업일 수: {len(valid_dates)}일")

    # 초기 포트폴리오
    results = []
    initial_weights = gmp_weights_df.loc[valid_dates[0]]
    current_portfolio_value = TOTAL_VALUE
    gmp_current_portfolio_value = TOTAL_VALUE

    print(f"\n초기 포트폴리오: GMP 비중 (시장 포트폴리오)")
    for asset, weight in initial_weights.items():
        print(f"  {asset:20s}: {weight*100:6.2f}%")

    # 첫 리밸런싱 (시작일)
    first_result = rebalance_portfolio(
        current_date=valid_dates[0],
        current_weights=initial_weights,
        gmp_weights_df=gmp_weights_df,
        scr_shocks_df=scr_shocks_df,
        predicted_returns_df=predicted_returns_df,
        rf_us_df=rf_us_df,
        rf_kr_df=rf_kr_df,
        returns_df=returns_df,
        portfolio_value=current_portfolio_value
    )

    results.append(first_result)
    # BL+SCR 전략
    current_weights = first_result['optimal_weights']
    current_portfolio_value = first_result['portfolio_value_after_cost']  # 거래비용 차감
    last_rebalancing_date = valid_dates[0]
    last_week_weights = None  # 첫 주는 전주 비중이 없음

    # GMP 전략
    gmp_current_weights = first_result['gmp_tangency_weights']
    gmp_current_portfolio_value = first_result['gmp_portfolio_value_after_cost']
    gmp_last_rebalancing_date = valid_dates[0]
    gmp_last_week_weights = None

    # 누적 거래비용 추적
    cumulative_transaction_cost = first_result['transaction_cost']
    gmp_cumulative_transaction_cost = first_result['gmp_transaction_cost']

    rebalancing_count = 1

    # 일별 루프 (동적 리밸런싱)
    for i, current_date in enumerate(valid_dates[1:], start=1):
        days_since_last_rebalancing = i - valid_dates.get_loc(last_rebalancing_date)

        # 현재 날짜까지의 실제 비중 계산
        risky_asset_weights_normalized = current_weights / current_weights.sum()

        try:
            weights_result = calculate_actual_weights_after_period(
                initial_weights=risky_asset_weights_normalized,
                returns_data=returns_df,
                start_date=last_rebalancing_date,
                holding_days=days_since_last_rebalancing,
                include_start=False,
            )
            actual_weights = weights_result['actual_weights']
            risky_asset_return = weights_result['total_return']
        except:
            # 데이터 부족 시 스킵
            continue

        # Threshold 체크 (매주)
        if days_since_last_rebalancing % THRESHOLD_CHECK_DAYS == 0:
            # 리밸런싱 필요 여부 체크
            rebal_check = check_rebalancing_needed(
                current_weights=actual_weights,
                last_week_weights=last_week_weights,
                days_since_last_rebalancing=days_since_last_rebalancing
            )

            # 디버깅: threshold 체크 결과 출력 (전주 비중이 있는 경우만)
            if last_week_weights is not None:
                if rebal_check['max_drift_pct'] is not None:
                    print(f"[{current_date.date()}] Threshold 체크: 최대 변화 {rebal_check['max_drift_asset']} {rebal_check['max_drift_pct']:+.2%} (임계값: ±{THRESHOLD_PERCENTAGE:.0%})")
                else:
                    print(f"[{current_date.date()}] Threshold 체크: 비중 변화 없음")

            # 전주 비중 업데이트 (다음 주 비교용)
            last_week_weights = actual_weights.copy()

            if rebal_check['rebalancing_needed']:
                # Threshold 트리거 시 루프 계속
                pass
            else:
                continue
        else:
            # 매주가 아닌 날은 Calendar만 체크
            rebal_check = check_rebalancing_needed(
                current_weights=actual_weights,
                last_week_weights=None,  # Threshold 체크 안 함
                days_since_last_rebalancing=days_since_last_rebalancing
            )

            if not rebal_check['rebalancing_needed']:
                continue

        # 리밸런싱 실행
        print(f"\n{'='*80}")
        print(f"리밸런싱 #{rebalancing_count + 1}")
        print(f"날짜: {current_date.date()}")
        print(f"사유: {rebal_check['reason'].upper()}")
        if rebal_check['reason'] == 'calendar':
            print(f"  - 마지막 리밸런싱 이후 {days_since_last_rebalancing}일 경과")
        elif rebal_check['reason'] == 'threshold':
            print(f"  - {rebal_check['max_drift_asset']}: {rebal_check['max_drift_pct']:+.2%} 변화 (임계값: ±{THRESHOLD_PERCENTAGE:.0%})")
        print(f"{'='*80}")

        # 포트폴리오 가치 업데이트
        cash_weight_current = results[-1]['cash_weight']
        risky_weight_current = 1 - cash_weight_current

        period_dates_idx = returns_df.index[(returns_df.index > last_rebalancing_date) &
                                             (returns_df.index <= current_date)]
        rf_kr_daily = rf_kr_df.loc[period_dates_idx, 'Annualized_LogReturn'] / 252
        cash_return = rf_kr_daily.sum()

        portfolio_return = risky_weight_current * risky_asset_return + cash_weight_current * cash_return
        new_portfolio_value = current_portfolio_value * np.exp(portfolio_return)

        print(f"\n포트폴리오 가치: {current_portfolio_value/1e12:.2f}조 → {new_portfolio_value/1e12:.2f}조")

        # 리밸런싱 실행
        result = rebalance_portfolio(
            current_date=current_date,
            current_weights=actual_weights,
            gmp_weights_df=gmp_weights_df,
            scr_shocks_df=scr_shocks_df,
            predicted_returns_df=predicted_returns_df,
            rf_us_df=rf_us_df,
            rf_kr_df=rf_kr_df,
            returns_df=returns_df,
            portfolio_value=new_portfolio_value
        )

        result['actual_weights_before_rebalancing'] = actual_weights
        result['period_return'] = portfolio_return
        result['portfolio_value_before_rebalancing'] = new_portfolio_value

        results.append(result)
        current_weights = result['optimal_weights']
        current_portfolio_value = result['portfolio_value_after_cost']
        last_rebalancing_date = current_date
        last_week_weights = None  # 리밸런싱 후 전주 비중 초기화
        cumulative_transaction_cost += result['transaction_cost']
        rebalancing_count += 1

    # 최종 결과
    final_return = (current_portfolio_value / TOTAL_VALUE) - 1
    print(f"\n총 리밸런싱 횟수: {rebalancing_count}회")

    print(f"\n{'='*80}")
    print(f"리밸런싱 완료")
    print(f"{'='*80}")
    print(f"\n최종 포트폴리오 가치: {current_portfolio_value/1e12:.2f}조원")
    print(f"누적 수익률 (거래비용 차감 후): {final_return:.2%}")
    print(f"총 거래비용: {cumulative_transaction_cost/1e12:.4f}조원 ({cumulative_transaction_cost/TOTAL_VALUE*100:.4f}%)")

    # 결과 저장
    save_results_with_cost(results, current_portfolio_value, cumulative_transaction_cost)

    return results, current_portfolio_value


def save_results_with_cost(results, final_portfolio_value, cumulative_transaction_cost):
    """
    결과 저장 (거래비용 포함)
    """
    print(f"\n[결과 저장]")

    # 1. 리밸런싱 이력
    rebalancing_history = []
    for r in results:
        row = {
            'date': r['date'],
            'expected_return': r['expected_return'],
            'volatility': r['volatility'],
            'sharpe_ratio': r['sharpe_ratio'],
            'rf_us_rate': r['rf_us_rate'],
            'rf_kr_rate': r['rf_kr_rate'],
            'total_scr': r['total_scr'],
            'scr_ratio': r['total_scr'] / r['portfolio_value_before_cost'],
            'transaction_cost': r['transaction_cost'],
            'transaction_cost_ratio': r['transaction_cost_ratio'],
            'portfolio_value_before_cost': r['portfolio_value_before_cost'],
            'portfolio_value_after_cost': r['portfolio_value_after_cost'],
        }

        # 최적 비중
        for asset in r['optimal_weights'].index:
            row[f'weight_{asset}'] = r['optimal_weights'][asset]

        # 현금 비중
        row['cash_weight'] = r['cash_weight']
        row['tangency_scr'] = r['tangency_scr']
        row['scr_limit'] = r['scr_limit']

        # GMP 전략
        for asset in r['gmp_tangency_weights'].index:
            row[f'gmp_weight_{asset}'] = r['gmp_tangency_weights'][asset]
        row['gmp_cash_weight'] = r['gmp_cash_weight']
        row['gmp_scr'] = r['gmp_scr']
        row['gmp_transaction_cost'] = r['gmp_transaction_cost']
        row['gmp_transaction_cost_ratio'] = r['gmp_transaction_cost_ratio']

        # LSTM only BL 비중
        for asset in r['optimal_weights_lstm_only'].index:
            row[f'weight_lstm_{asset}'] = r['optimal_weights_lstm_only'][asset]

        # BL 총수익률
        for asset in r['bl_total_returns'].index:
            row[f'bl_total_return_{asset}'] = r['bl_total_returns'][asset]

        # 한계 MCR
        for asset in r['marginal_mcr'].index:
            row[f'marginal_mcr_{asset}'] = r['marginal_mcr'][asset]

        # 거래비용 (자산별)
        for asset, cost in r['costs_by_asset'].items():
            row[f'cost_{asset}'] = cost

        if 'period_return' in r:
            row['period_return'] = r['period_return']
            row['portfolio_value_before_rebalancing'] = r['portfolio_value_before_rebalancing']

        rebalancing_history.append(row)

    history_df = pd.DataFrame(rebalancing_history)
    history_df.to_csv('rebalancing_history_realistic_costs.csv', index=False)
    print("저장 완료: rebalancing_history_realistic_costs.csv")

    # 2. 거래비용 요약
    cost_summary = pd.DataFrame({
        '지표': ['총 거래비용 (조원)', '총 거래비용 비율 (%)', '평균 리밸런싱당 거래비용 (조원)', '평균 리밸런싱당 비용 비율 (%)'],
        '값': [
            f"{cumulative_transaction_cost/1e12:.4f}",
            f"{cumulative_transaction_cost/TOTAL_VALUE*100:.4f}",
            f"{cumulative_transaction_cost/len(results)/1e12:.4f}",
            f"{np.mean([r['transaction_cost_ratio'] for r in results])*100:.4f}"
        ]
    })
    cost_summary.to_csv('transaction_cost_summary_realistic.csv', index=False)
    print("저장 완료: transaction_cost_summary_realistic.csv")

    # 거래비용 차감 전/후 비교를 위해 기존 코드와 동일하게 성과 계산
    returns_df_vol = pd.read_csv("gmp_returns.csv", index_col=0, parse_dates=True)
    rebal_dates = [r['date'] for r in results]

    # 무위험 수익률 로드
    rf_kr_monthly = pd.read_csv("시장금리(월,분기,년)_17204226.csv", header=None, names=['date', 'rate'])
    rf_kr_monthly['date'] = pd.to_datetime(rf_kr_monthly['date'])
    rf_kr_monthly = rf_kr_monthly.set_index('date')
    rf_kr_daily_temp = rf_kr_monthly.reindex(returns_df_vol.index, method='ffill')
    rf_kr_df = pd.DataFrame({
        'Annualized_LogReturn': np.log(1 + rf_kr_daily_temp['rate'] / 100)
    }, index=rf_kr_daily_temp.index)

    # BL+SCR 전략 성과 계산 (거래비용 반영)
    from calculate_actual_weights import calculate_actual_weights_after_period

    all_dates = []
    daily_bl_scr_weights = []
    daily_cash_weights = []

    # 무위험 수익률 로드 (일별)
    rf_kr_daily = rf_kr_df['Annualized_LogReturn'] / 252  # 일별 로그 수익률

    # 1. 일별 비중 계산 (현금 포함)
    for i in range(len(rebal_dates) - 1):
        start_date = rebal_dates[i]
        end_date = rebal_dates[i + 1]

        mask = (returns_df_vol.index >= start_date) & (returns_df_vol.index < end_date)
        period_dates = returns_df_vol.index[mask]

        bl_w0 = results[i]['optimal_weights']
        cash_w0 = results[i]['cash_weight']

        for days_elapsed, current_date in enumerate(period_dates):
            if days_elapsed == 0:
                daily_bl_scr_weights.append(bl_w0)
                daily_cash_weights.append(cash_w0)
            else:
                bl_result = calculate_actual_weights_after_period(
                    initial_weights=bl_w0,
                    returns_data=returns_df_vol,
                    start_date=start_date,
                    holding_days=days_elapsed,
                    include_start=True
                )
                # 위험자산 비중의 실제 비중 (현금 제외한 부분만)
                actual_risky_weights = bl_result['actual_weights']
                # 전체 포트폴리오 가치 대비 비중으로 재조정
                total_risky_value = bl_result['total_return'] + 1  # 위험자산 부분의 총 가치 비율
                total_cash_value = cash_w0  # 현금은 초기 비중 유지 (수익률 반영 전)

                # 현금 수익률 반영 (days_elapsed일간)
                cash_return = rf_kr_daily.loc[start_date:current_date].sum() if current_date in rf_kr_daily.index else 0
                total_cash_value = cash_w0 * (1 + cash_return)

                # 전체 포트폴리오 가치
                total_portfolio_value = total_risky_value + total_cash_value

                # 비중 재조정
                adjusted_risky_weights = actual_risky_weights * (total_risky_value / total_portfolio_value)
                adjusted_cash_weight = total_cash_value / total_portfolio_value

                daily_bl_scr_weights.append(adjusted_risky_weights)
                daily_cash_weights.append(adjusted_cash_weight)

            all_dates.append(current_date)

    # 2. 일별 누적 수익률 계산 (현금 수익률 포함)
    daily_returns = []
    for i, (date, w, cash_w) in enumerate(zip(all_dates[:-1], daily_bl_scr_weights[:-1], daily_cash_weights[:-1])):
        next_date = all_dates[i + 1]

        # 위험자산 수익률
        ret = returns_df_vol.loc[next_date].reindex(w.index, fill_value=0)
        risky_ret = (w * ret).sum()

        # 현금 수익률 (일별 무위험수익률)
        cash_ret = rf_kr_daily.loc[next_date] if next_date in rf_kr_daily.index else 0
        cash_contribution = cash_w * cash_ret

        # 전체 포트폴리오 수익률
        daily_ret = risky_ret + cash_contribution
        daily_returns.append(daily_ret)

    cum_returns_without_cost = np.exp(np.cumsum(daily_returns)) - 1
    total_return_without_cost = cum_returns_without_cost[-1]

    # 거래비용 차감 후 수익률
    total_return_with_cost = (final_portfolio_value / TOTAL_VALUE) - 1

    # 3. 포트폴리오 가치 추적 (거래비용 반영)
    daily_dates = all_dates
    daily_values_without_cost = [TOTAL_VALUE] + [TOTAL_VALUE * (1 + cr) for cr in cum_returns_without_cost]
    daily_cum_returns_without_cost = [0.0] + list(cum_returns_without_cost)

    # 거래비용 반영: 리밸런싱 시점마다 거래비용 차감
    daily_values_with_cost = [TOTAL_VALUE]
    daily_cum_returns_with_cost = [0.0]

    cumulative_cost = 0
    cost_by_date = {r['date']: r['transaction_cost'] for r in results}

    for i, (date, value_no_cost) in enumerate(zip(daily_dates[1:], daily_values_without_cost[1:]), 1):
        # 해당 날짜가 리밸런싱 날짜면 거래비용 누적
        if date in cost_by_date:
            cumulative_cost += cost_by_date[date]

        # 거래비용 차감
        value_with_cost = value_no_cost - cumulative_cost
        daily_values_with_cost.append(value_with_cost)
        daily_cum_returns_with_cost.append((value_with_cost / TOTAL_VALUE) - 1)

    portfolio_df = pd.DataFrame({
        'date': daily_dates,
        'portfolio_value_without_cost': daily_values_without_cost,
        'portfolio_value_with_cost': daily_values_with_cost,
        'cumulative_return_without_cost': daily_cum_returns_without_cost,
        'cumulative_return_with_cost': daily_cum_returns_with_cost,
        'cumulative_transaction_cost': [cumulative_cost if i > 0 else 0 for i in range(len(daily_dates))]
    })
    portfolio_df.to_csv('portfolio_tracking_realistic_costs.csv', index=False)
    print("저장 완료: portfolio_tracking_realistic_costs.csv")

    # 4. 성과 요약
    daily_log_rets = np.array(daily_returns)
    total_log_return = daily_log_rets.sum()
    n_days = len(daily_log_rets)
    annualized_return_without_cost = np.exp(total_log_return * 252 / n_days) - 1
    annualized_return_with_cost = (1 + total_return_with_cost) ** (252 / n_days) - 1

    returns_volatility = np.std(daily_log_rets, ddof=1) * np.sqrt(252)
    avg_rf = np.mean([r['rf_kr_rate'] for r in results])
    sharpe_ratio_without_cost = (annualized_return_without_cost - avg_rf) / returns_volatility if returns_volatility > 0 else 0
    sharpe_ratio_with_cost = (annualized_return_with_cost - avg_rf) / returns_volatility if returns_volatility > 0 else 0

    summary_stats = pd.DataFrame({
        '지표': ['누적 수익률 (거래비용 제외)', '누적 수익률 (거래비용 포함)',
                 '연율화 수익률 (거래비용 제외)', '연율화 수익률 (거래비용 포함)',
                 '변동성 (연율)', '샤프 비율 (거래비용 제외)', '샤프 비율 (거래비용 포함)',
                 '총 거래비용 (조원)', '총 거래비용 비율 (%)'],
        '값': [
            f"{total_return_without_cost:.2%}",
            f"{total_return_with_cost:.2%}",
            f"{annualized_return_without_cost:.2%}",
            f"{annualized_return_with_cost:.2%}",
            f"{returns_volatility:.2%}",
            f"{sharpe_ratio_without_cost:.4f}",
            f"{sharpe_ratio_with_cost:.4f}",
            f"{cumulative_transaction_cost/1e12:.4f}",
            f"{cumulative_transaction_cost/TOTAL_VALUE*100:.4f}"
        ]
    })
    summary_stats.to_csv('performance_summary_realistic_costs.csv', index=False)
    print("저장 완료: performance_summary_realistic_costs.csv")

    print("\n[BL+SCR 성과 요약 (거래비용 반영)]")
    print(summary_stats.to_string(index=False))


if __name__ == "__main__":
    results, final_value = run_rebalancing_strategy()
