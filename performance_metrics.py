"""
포트폴리오 성과 지표 계산 함수 모음
"""
import numpy as np
import pandas as pd


def calculate_sharpe_ratio(returns, rf_rate, annualization_factor=252):
    """
    Sharpe Ratio 계산

    Parameters:
    -----------
    returns : pd.Series
        일별 로그 수익률
    rf_rate : float or pd.Series
        무위험수익률 (연율화된 로그 수익률)
    annualization_factor : int
        연율화 계수 (일별: 252, 월별: 12)

    Returns:
    --------
    float : Sharpe Ratio
    """
    # 무위험수익률을 일별로 변환
    if isinstance(rf_rate, (int, float)):
        daily_rf = rf_rate / annualization_factor
    else:
        daily_rf = rf_rate.mean() / annualization_factor

    # 초과 수익률
    excess_returns = returns - daily_rf

    # 연율화
    annualized_excess_return = excess_returns.mean() * annualization_factor
    annualized_volatility = returns.std() * np.sqrt(annualization_factor)

    if annualized_volatility == 0:
        return np.nan

    sharpe = annualized_excess_return / annualized_volatility
    return sharpe


def calculate_information_ratio(portfolio_returns, benchmark_returns, annualization_factor=252):
    """
    Information Ratio 계산

    Parameters:
    -----------
    portfolio_returns : pd.Series
        포트폴리오 일별 로그 수익률
    benchmark_returns : pd.Series
        벤치마크 일별 로그 수익률
    annualization_factor : int
        연율화 계수

    Returns:
    --------
    float : Information Ratio
    """
    # 초과 수익률 (Active Return)
    active_returns = portfolio_returns - benchmark_returns

    # 연율화된 초과 수익률
    annualized_active_return = active_returns.mean() * annualization_factor

    # 추적오차 (Tracking Error)
    tracking_error = active_returns.std() * np.sqrt(annualization_factor)

    if tracking_error == 0:
        return np.nan

    ir = annualized_active_return / tracking_error
    return ir


def calculate_maximum_drawdown(cumulative_values):
    """
    Maximum Drawdown (MDD) 계산

    Parameters:
    -----------
    cumulative_values : pd.Series
        누적 포트폴리오 가치 (시계열)

    Returns:
    --------
    dict : {'mdd': float, 'peak_date': timestamp, 'trough_date': timestamp}
    """
    # 누적 최고점
    running_max = cumulative_values.expanding().max()

    # Drawdown 계산
    drawdown = (cumulative_values - running_max) / running_max

    # 최대 낙폭
    mdd = drawdown.min()

    # MDD 발생 시점
    trough_date = drawdown.idxmin()

    # MDD 이전 고점 시점
    peak_date = cumulative_values[:trough_date].idxmax()

    return {
        'mdd': mdd,
        'peak_date': peak_date,
        'trough_date': trough_date
    }


def calculate_calmar_ratio(returns, cumulative_values, annualization_factor=252):
    """
    Calmar Ratio 계산

    Parameters:
    -----------
    returns : pd.Series
        일별 로그 수익률
    cumulative_values : pd.Series
        누적 포트폴리오 가치
    annualization_factor : int
        연율화 계수

    Returns:
    --------
    float : Calmar Ratio
    """
    # 연율화 수익률
    annualized_return = returns.mean() * annualization_factor

    # MDD 계산
    mdd_result = calculate_maximum_drawdown(cumulative_values)
    mdd = abs(mdd_result['mdd'])

    if mdd == 0:
        return np.nan

    calmar = annualized_return / mdd
    return calmar


def calculate_sortino_ratio(returns, target_return=0, annualization_factor=252):
    """
    Sortino Ratio 계산

    Parameters:
    -----------
    returns : pd.Series
        일별 로그 수익률
    target_return : float
        목표 수익률 (연율화된 로그 수익률, 기본값 0)
    annualization_factor : int
        연율화 계수

    Returns:
    --------
    float : Sortino Ratio
    """
    # 목표 수익률을 일별로 변환
    daily_target = target_return / annualization_factor

    # 초과 수익률
    excess_returns = returns - daily_target

    # 하방편차 계산 (목표 이하 수익률만 고려, 전체 기간 기준)
    downside_returns = excess_returns.copy()
    downside_returns[downside_returns > 0] = 0  # 양수는 0으로

    if (downside_returns < 0).sum() == 0:
        return np.inf  # 하방위험이 없는 경우

    # 하방 반분산(semi-variance)의 제곱근
    downside_deviation = np.sqrt((downside_returns ** 2).mean()) * np.sqrt(annualization_factor)

    # 연율화된 초과 수익률
    annualized_excess_return = excess_returns.mean() * annualization_factor

    if downside_deviation == 0:
        return np.nan

    sortino = annualized_excess_return / downside_deviation
    return sortino


def calculate_turnover(rebalancing_history, returns_df, weight_prefix='weight_',
                      cash_weight_col='cash_weight', rebalancing_days=21):
    """
    포트폴리오 회전율 (Turnover) 계산

    실제 턴오버 = 리밸런싱 직전 드리프트된 비중과 새로운 목표 비중 간의 차이

    Parameters:
    -----------
    rebalancing_history : pd.DataFrame
        리밸런싱 히스토리 (날짜, 비중, 포트폴리오 가치 포함)
    returns_df : pd.DataFrame
        자산별 일별 로그 수익률
    weight_prefix : str
        비중 컬럼 prefix
    cash_weight_col : str
        현금 비중 컬럼명
    rebalancing_days : int
        리밸런싱 주기

    Returns:
    --------
    dict : {'annual_turnover': float, 'avg_turnover_per_rebalancing': float}
    """
    from calculate_actual_weights import calculate_actual_weights_after_period

    # 자산 비중 컬럼 추출
    weight_cols = [col for col in rebalancing_history.columns
                   if col.startswith(weight_prefix) and not col.startswith('weight_lstm')]

    if len(weight_cols) == 0:
        return {'annual_turnover': np.nan, 'avg_turnover_per_rebalancing': np.nan}

    asset_names = [col.replace(weight_prefix, '') for col in weight_cols]

    turnovers = []

    # 각 리밸런싱 시점의 turnover 계산
    for i in range(1, len(rebalancing_history)):
        prev_date = pd.to_datetime(rebalancing_history.iloc[i-1]['date'])
        curr_date = pd.to_datetime(rebalancing_history.iloc[i]['date'])

        # 이전 리밸런싱의 목표 비중
        prev_weights = pd.Series({
            asset: rebalancing_history.iloc[i-1][weight_prefix + asset]
            for asset in asset_names
        })
        prev_cash_weight = rebalancing_history.iloc[i-1][cash_weight_col]

        # 위험자산 비중 정규화
        if prev_weights.sum() > 0:
            prev_risky_normalized = prev_weights / prev_weights.sum()
        else:
            prev_risky_normalized = prev_weights

        # 21일 후 드리프트된 비중 계산
        try:
            weights_result = calculate_actual_weights_after_period(
                initial_weights=prev_risky_normalized,
                returns_data=returns_df,
                start_date=prev_date,
                holding_days=rebalancing_days,
                include_start=False
            )
            drifted_risky_weights = weights_result['actual_weights']

            # 전체 포트폴리오에서 위험자산 부분의 비중 (현금 제외)
            risky_portion = 1 - prev_cash_weight
            drifted_weights_full = drifted_risky_weights * risky_portion

        except Exception as e:
            # 데이터 부족 시 목표 비중 사용
            drifted_weights_full = prev_weights

        # 현재 리밸런싱의 새로운 목표 비중
        new_weights = pd.Series({
            asset: rebalancing_history.iloc[i][weight_prefix + asset]
            for asset in asset_names
        })

        # 비중 변화 (절댓값 합)
        weight_change = (new_weights - drifted_weights_full).abs().sum()
        turnovers.append(weight_change)

    # 평균 turnover
    avg_turnover_per_rebalancing = np.mean(turnovers) if len(turnovers) > 0 else 0.0

    # 연간 turnover 추정
    if len(rebalancing_history) > 1:
        start_date = pd.to_datetime(rebalancing_history['date'].iloc[0])
        end_date = pd.to_datetime(rebalancing_history['date'].iloc[-1])
        days_elapsed = (end_date - start_date).days
        years_elapsed = days_elapsed / 365.25

        num_rebalancings = len(rebalancing_history) - 1
        rebalancing_frequency = num_rebalancings / years_elapsed if years_elapsed > 0 else 0

        annual_turnover = avg_turnover_per_rebalancing * rebalancing_frequency
    else:
        annual_turnover = 0.0

    return {
        'annual_turnover': annual_turnover,
        'avg_turnover_per_rebalancing': avg_turnover_per_rebalancing,
        'total_weight_change': sum(turnovers)
    }


def calculate_all_metrics(daily_returns, rebalancing_history, rf_rate, returns_df,
                         weight_prefix='weight_', cash_weight_col='cash_weight',
                         benchmark_returns=None):
    """
    모든 성과 지표를 한 번에 계산

    Parameters:
    -----------
    daily_returns : pd.Series
        일별 로그 수익률 (시계열)
    rebalancing_history : pd.DataFrame
        리밸런싱 히스토리
    rf_rate : float or pd.Series
        무위험수익률 (연율화된 로그 수익률)
    returns_df : pd.DataFrame
        자산별 일별 로그 수익률 (turnover 계산용)
    weight_prefix : str
        비중 컬럼 prefix
    cash_weight_col : str
        현금 비중 컬럼명
    benchmark_returns : pd.Series, optional
        벤치마크 수익률 (Information Ratio 계산용)

    Returns:
    --------
    dict : 모든 지표를 담은 딕셔너리
    """
    # 누적 가치 계산 (로그 수익률을 사용하므로 exp 적용)
    cumulative_log_returns = daily_returns.cumsum()
    cumulative_values = np.exp(cumulative_log_returns)

    # 각 지표 계산
    metrics = {}

    # 1. Sharpe Ratio
    metrics['sharpe_ratio'] = calculate_sharpe_ratio(daily_returns, rf_rate)

    # 2. Calmar Ratio
    metrics['calmar_ratio'] = calculate_calmar_ratio(daily_returns, cumulative_values)

    # 3. Sortino Ratio
    metrics['sortino_ratio'] = calculate_sortino_ratio(daily_returns, target_return=0)

    # 4. Maximum Drawdown
    mdd_result = calculate_maximum_drawdown(cumulative_values)
    metrics['mdd'] = mdd_result['mdd']
    metrics['mdd_peak_date'] = mdd_result['peak_date']
    metrics['mdd_trough_date'] = mdd_result['trough_date']

    # 5. Turnover
    turnover_result = calculate_turnover(rebalancing_history, returns_df,
                                        weight_prefix=weight_prefix,
                                        cash_weight_col=cash_weight_col)
    metrics['annual_turnover'] = turnover_result['annual_turnover']
    metrics['avg_turnover_per_rebalancing'] = turnover_result['avg_turnover_per_rebalancing']

    # 6. Information Ratio (벤치마크가 있는 경우)
    if benchmark_returns is not None:
        metrics['information_ratio'] = calculate_information_ratio(daily_returns, benchmark_returns)

    # 추가 기본 지표
    metrics['annualized_return'] = daily_returns.mean() * 252
    metrics['annualized_volatility'] = daily_returns.std() * np.sqrt(252)
    metrics['cumulative_return'] = cumulative_values.iloc[-1] - 1

    return metrics


if __name__ == "__main__":
    # 테스트 코드
    print("포트폴리오 성과 지표 계산 함수 모듈")
    print("=" * 80)
    print("사용 가능한 함수:")
    print("  - calculate_sharpe_ratio()")
    print("  - calculate_information_ratio()")
    print("  - calculate_maximum_drawdown()")
    print("  - calculate_calmar_ratio()")
    print("  - calculate_sortino_ratio()")
    print("  - calculate_turnover()")
    print("  - calculate_all_metrics()")
