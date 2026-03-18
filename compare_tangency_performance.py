"""
GMP Tangency vs BL+SCR Tangency 성과 비교
"""
import pandas as pd
import numpy as np
from performance_metrics import calculate_all_metrics
from calculate_actual_weights import calculate_actual_weights_after_period


def calculate_daily_portfolio_returns(rebalancing_history, returns_df, rf_kr_df,
                                      weight_prefix='weight_', cash_weight_col='cash_weight',
                                      rebalancing_days=21):
    """
    리밸런싱 구간별 일별 포트폴리오 수익률 계산

    Parameters:
    -----------
    rebalancing_history : pd.DataFrame
        리밸런싱 히스토리
    returns_df : pd.DataFrame
        자산별 일별 로그 수익률
    rf_kr_df : pd.DataFrame
        한국 무위험수익률
    weight_prefix : str
        비중 컬럼 prefix (예: 'weight_', 'gmp_weight_')
    cash_weight_col : str
        현금 비중 컬럼명
    rebalancing_days : int
        리밸런싱 주기 (영업일)

    Returns:
    --------
    pd.Series : 일별 포트폴리오 수익률 (로그)
    """
    # 자산 비중 컬럼 추출
    weight_cols = [col for col in rebalancing_history.columns
                   if col.startswith(weight_prefix) and not col.startswith('weight_lstm')]

    asset_names = [col.replace(weight_prefix, '') for col in weight_cols]

    # 일별 수익률 저장
    daily_portfolio_returns = []
    dates = []

    for i in range(len(rebalancing_history)):
        rebal_date = pd.to_datetime(rebalancing_history.iloc[i]['date'])

        # 현재 리밸런싱의 비중 추출
        weights = pd.Series({
            asset: rebalancing_history.iloc[i][weight_prefix + asset]
            for asset in asset_names
        })

        # 현금 비중
        cash_weight = rebalancing_history.iloc[i][cash_weight_col]

        # 위험자산 비중 정규화 (현금 제외한 부분)
        if weights.sum() > 0:
            risky_weights_normalized = weights / weights.sum()
        else:
            risky_weights_normalized = weights

        # 다음 리밸런싱까지 기간 결정
        if i < len(rebalancing_history) - 1:
            next_rebal_date = pd.to_datetime(rebalancing_history.iloc[i + 1]['date'])
            period_dates_idx = returns_df.index[(returns_df.index > rebal_date) &
                                                  (returns_df.index <= next_rebal_date)]
        else:
            # 마지막 리밸런싱: 데이터 끝까지
            period_dates_idx = returns_df.index[returns_df.index > rebal_date]

        if len(period_dates_idx) == 0:
            continue

        # 각 날짜별로 포트폴리오 수익률 계산
        for date in period_dates_idx:
            # 해당 날짜의 자산 수익률
            daily_asset_returns = returns_df.loc[date, asset_names]

            # 위험자산 부분의 수익률
            risky_return = (risky_weights_normalized * daily_asset_returns).sum()

            # 현금 수익률
            rf_kr_daily = rf_kr_df.loc[date, 'Annualized_LogReturn'] / 252

            # 전체 포트폴리오 수익률
            portfolio_return = (1 - cash_weight) * risky_return + cash_weight * rf_kr_daily

            daily_portfolio_returns.append(portfolio_return)
            dates.append(date)

    return pd.Series(daily_portfolio_returns, index=dates)


def main():
    print("=" * 80)
    print("GMP Tangency vs BL+SCR Tangency 성과 비교")
    print("=" * 80)
    print()

    # 데이터 로드
    print("데이터 로드 중...")
    rebal_history = pd.read_csv('rebalancing_history_realistic_costs.csv')
    returns_df = pd.read_csv('gmp_returns.csv', index_col=0, parse_dates=True)

    # 무위험수익률 로드
    rf_kr_monthly = pd.read_csv("시장금리(월,분기,년)_17204226.csv", header=None, names=['date', 'rate'])
    rf_kr_monthly['date'] = pd.to_datetime(rf_kr_monthly['date'])
    rf_kr_monthly = rf_kr_monthly.set_index('date')
    rf_kr_daily_temp = rf_kr_monthly.reindex(returns_df.index, method='ffill')
    rf_kr_df = pd.DataFrame({
        'Annualized_LogReturn': np.log(1 + rf_kr_daily_temp['rate'] / 100)
    }, index=rf_kr_daily_temp.index)

    # 성과 측정 기간: 2025년 1월 2일부터
    start_date = pd.Timestamp("2025-01-02")

    # 데이터 필터링
    returns_df = returns_df[returns_df.index >= start_date]
    rf_kr_df = rf_kr_df[rf_kr_df.index >= start_date]
    rebal_history = rebal_history[pd.to_datetime(rebal_history['date']) >= start_date].reset_index(drop=True)

    # 평균 무위험수익률 (연율)
    avg_rf_rate = rf_kr_df['Annualized_LogReturn'].mean()

    print(f"분석 기간: {returns_df.index[0].date()} ~ {returns_df.index[-1].date()}")
    print(f"리밸런싱 횟수: {len(rebal_history)}회")
    print(f"평균 무위험수익률 (연율): {avg_rf_rate:.4f} ({np.exp(avg_rf_rate)-1:.2%})")
    print()

    # 1. BL+SCR Tangency 포트폴리오 일별 수익률 계산
    print("=" * 80)
    print("1. BL+SCR Tangency 포트폴리오 성과 계산")
    print("=" * 80)

    blscr_daily_returns = calculate_daily_portfolio_returns(
        rebalancing_history=rebal_history,
        returns_df=returns_df,
        rf_kr_df=rf_kr_df,
        weight_prefix='weight_',
        cash_weight_col='cash_weight'
    )

    print(f"일별 수익률 개수: {len(blscr_daily_returns)}개")

    # BL+SCR 성과 지표 계산
    blscr_metrics = calculate_all_metrics(
        daily_returns=blscr_daily_returns,
        rebalancing_history=rebal_history,
        rf_rate=avg_rf_rate,
        returns_df=returns_df,
        weight_prefix='weight_',
        cash_weight_col='cash_weight'
    )

    print()
    print("[BL+SCR Tangency 성과 지표]")
    print(f"  누적 수익률              : {blscr_metrics['cumulative_return']:>8.2%}")
    print(f"  연율화 수익률            : {blscr_metrics['annualized_return']:>8.2%}")
    print(f"  연율화 변동성            : {blscr_metrics['annualized_volatility']:>8.2%}")
    print(f"  Sharpe Ratio            : {blscr_metrics['sharpe_ratio']:>8.4f}")
    print(f"  Sortino Ratio           : {blscr_metrics['sortino_ratio']:>8.4f}")
    print(f"  Calmar Ratio            : {blscr_metrics['calmar_ratio']:>8.4f}")
    print(f"  Maximum Drawdown        : {blscr_metrics['mdd']:>8.2%}")
    print(f"    - 고점 날짜: {blscr_metrics['mdd_peak_date'].date()}")
    print(f"    - 저점 날짜: {blscr_metrics['mdd_trough_date'].date()}")
    print(f"  연간 Turnover           : {blscr_metrics['annual_turnover']:>8.2%}")
    print(f"  리밸런싱당 평균 Turnover : {blscr_metrics['avg_turnover_per_rebalancing']:>8.2%}")
    print()

    # 2. GMP Tangency 포트폴리오 일별 수익률 계산
    print("=" * 80)
    print("2. GMP Tangency 포트폴리오 성과 계산")
    print("=" * 80)

    gmp_daily_returns = calculate_daily_portfolio_returns(
        rebalancing_history=rebal_history,
        returns_df=returns_df,
        rf_kr_df=rf_kr_df,
        weight_prefix='gmp_weight_',
        cash_weight_col='gmp_cash_weight'
    )

    print(f"일별 수익률 개수: {len(gmp_daily_returns)}개")

    # GMP 성과 지표 계산
    gmp_metrics = calculate_all_metrics(
        daily_returns=gmp_daily_returns,
        rebalancing_history=rebal_history,
        rf_rate=avg_rf_rate,
        returns_df=returns_df,
        weight_prefix='gmp_weight_',
        cash_weight_col='gmp_cash_weight'
    )

    print()
    print("[GMP Tangency 성과 지표]")
    print(f"  누적 수익률              : {gmp_metrics['cumulative_return']:>8.2%}")
    print(f"  연율화 수익률            : {gmp_metrics['annualized_return']:>8.2%}")
    print(f"  연율화 변동성            : {gmp_metrics['annualized_volatility']:>8.2%}")
    print(f"  Sharpe Ratio            : {gmp_metrics['sharpe_ratio']:>8.4f}")
    print(f"  Sortino Ratio           : {gmp_metrics['sortino_ratio']:>8.4f}")
    print(f"  Calmar Ratio            : {gmp_metrics['calmar_ratio']:>8.4f}")
    print(f"  Maximum Drawdown        : {gmp_metrics['mdd']:>8.2%}")
    print(f"    - 고점 날짜: {gmp_metrics['mdd_peak_date'].date()}")
    print(f"    - 저점 날짜: {gmp_metrics['mdd_trough_date'].date()}")
    print(f"  연간 Turnover           : {gmp_metrics['annual_turnover']:>8.2%}")
    print(f"  리밸런싱당 평균 Turnover : {gmp_metrics['avg_turnover_per_rebalancing']:>8.2%}")
    print()

    # 3. Information Ratio 계산 (GMP를 벤치마크로)
    print("=" * 80)
    print("3. Information Ratio (BL+SCR vs GMP)")
    print("=" * 80)

    from performance_metrics import calculate_information_ratio

    ir = calculate_information_ratio(blscr_daily_returns, gmp_daily_returns)

    print(f"  Information Ratio       : {ir:>8.4f}")
    print()
    print("  * GMP Tangency를 벤치마크로 한 BL+SCR Tangency의 Information Ratio")
    print()

    # 4. 성과 비교 요약
    print("=" * 80)
    print("4. 성과 비교 요약")
    print("=" * 80)
    print()

    comparison = pd.DataFrame({
        'GMP Tangency': [
            f"{gmp_metrics['cumulative_return']:.2%}",
            f"{gmp_metrics['annualized_return']:.2%}",
            f"{gmp_metrics['annualized_volatility']:.2%}",
            f"{gmp_metrics['sharpe_ratio']:.4f}",
            f"{gmp_metrics['sortino_ratio']:.4f}",
            f"{gmp_metrics['calmar_ratio']:.4f}",
            f"{gmp_metrics['mdd']:.2%}",
            f"{gmp_metrics['annual_turnover']:.2%}",
            "-"
        ],
        'BL+SCR Tangency': [
            f"{blscr_metrics['cumulative_return']:.2%}",
            f"{blscr_metrics['annualized_return']:.2%}",
            f"{blscr_metrics['annualized_volatility']:.2%}",
            f"{blscr_metrics['sharpe_ratio']:.4f}",
            f"{blscr_metrics['sortino_ratio']:.4f}",
            f"{blscr_metrics['calmar_ratio']:.4f}",
            f"{blscr_metrics['mdd']:.2%}",
            f"{blscr_metrics['annual_turnover']:.2%}",
            f"{ir:.4f}"
        ]
    }, index=[
        '누적 수익률',
        '연율화 수익률',
        '연율화 변동성',
        'Sharpe Ratio',
        'Sortino Ratio',
        'Calmar Ratio',
        'Maximum Drawdown',
        '연간 Turnover',
        'Information Ratio'
    ])

    print(comparison)
    print()

    # CSV로 저장
    comparison.to_csv('tangency_performance_comparison.csv', encoding='utf-8-sig')
    print("저장 완료: tangency_performance_comparison.csv")
    print()

    # 5. 일별 수익률 저장
    daily_returns_combined = pd.DataFrame({
        'GMP_Tangency': gmp_daily_returns,
        'BLSCR_Tangency': blscr_daily_returns
    })
    daily_returns_combined.to_csv('tangency_daily_returns.csv')
    print("저장 완료: tangency_daily_returns.csv")
    print()

    print("완료!")


if __name__ == "__main__":
    main()
