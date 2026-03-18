"""
21일간 수익률 반영하여 실제 포트폴리오 비중 계산

초기 MVO로 도출된 최적 비중이 21일 동안 각 자산의 수익률에 따라
실제로는 비중이 변화하게 됨. 이를 계산하는 함수.
"""

import pandas as pd
import numpy as np


def calculate_actual_weights_after_period(
    initial_weights: pd.Series,
    returns_data: pd.DataFrame,
    start_date: str,
    holding_days: int = 21,
    include_start: bool = False,
) -> dict:
    """
    초기 비중과 수익률 데이터를 받아 보유 기간 후 실제 비중 계산

    Args:
        initial_weights: 초기 포트폴리오 비중 (Series)
        returns_data: 일별 수익률 데이터 (DataFrame)
        start_date: 포트폴리오 시작일
        holding_days: 보유 기간 (기본값: 21일)
        include_start: 시작일 수익률 포함 여부 (기본값: False)

    Returns:
        dict: {
            'start_date': 시작일,
            'end_date': 종료일,
            'initial_weights': 초기 비중,
            'cumulative_returns': 기간 누적 수익률,
            'actual_weights': 기간 후 실제 비중,
            'initial_value': 초기 자산별 가치 (비율),
            'final_value': 최종 자산별 가치 (비율),
            'total_return': 포트폴리오 전체 수익률
        }
    """
    start_date = pd.Timestamp(start_date)

    # 시작일 이후 holding_days 만큼의 수익률 데이터 가져오기
    try:
        start_idx = returns_data.index.get_loc(start_date)
    except KeyError:
        # 시작일이 없으면 가장 가까운 이후 날짜 사용
        available = returns_data.loc[start_date:]
        if len(available) == 0:
            raise ValueError(f"No return data available after {start_date}")
        start_idx = returns_data.index.get_loc(available.index[0])

    # 시작일 포함 여부에 따라 수익률 구간 조정
    if not include_start:
        start_idx = start_idx + 1

    # holding_days 기간의 수익률 데이터
    end_idx = start_idx + holding_days
    if end_idx > len(returns_data):
        raise ValueError(f"Not enough data: need {holding_days} days from {start_date}")

    period_returns = returns_data.iloc[start_idx:end_idx]
    end_date = returns_data.index[end_idx - 1]

    # 로그 수익률 누적 계산: exp(sum(log_returns)) - 1
    cumulative_returns = np.exp(period_returns.sum()) - 1

    # 초기 가치 (비중 그대로, 총 가치를 1로 정규화)
    initial_value = initial_weights.copy()

    # 기간 후 가치 = 초기 가치 × (1 + 누적 수익률)
    final_value = initial_value * (1 + cumulative_returns)

    # 실제 비중 = 최종 가치 / 최종 총 가치
    total_final_value = final_value.sum()
    actual_weights = final_value / total_final_value

    # 포트폴리오 전체 수익률 (로그 수익률)
    portfolio_return = np.log(total_final_value)

    return {
        'start_date': start_date,
        'end_date': end_date,
        'initial_weights': initial_weights,
        'cumulative_returns': cumulative_returns,
        'actual_weights': actual_weights,
        'initial_value': initial_value,
        'final_value': final_value,
        'total_return': portfolio_return,
        'total_final_value': total_final_value,
    }


if __name__ == "__main__":
    # 테스트
    print("=" * 80)
    print("21일간 수익률 반영 후 실제 비중 계산 테스트")
    print("=" * 80)

    # 실제 데이터 로드
    returns_data = pd.read_csv("gmp_returns_test.csv", index_col=0, parse_dates=True)

    # 2025-01-02 MVO 결과 (예시)
    initial_weights = pd.Series({
        'DM Stocks': 0.90297,
        'EM Stocks': 0.00000,
        'Korea Stocks': 0.09703,
        'Global Corp IG': 0.00000,
        'Global Corp HY': 0.00000,
        'Global Treasury': 0.00000,
        'Korea Corp': 0.00000,
    })

    print("\n=== 초기 비중 (2025-01-02 MVO 결과) ===")
    for asset, weight in initial_weights.items():
        print(f"{asset:20s}: {weight:>8.2%}")
    print(f"합계: {initial_weights.sum():.6f}")

    # 21일 후 실제 비중 계산
    result = calculate_actual_weights_after_period(
        initial_weights=initial_weights,
        returns_data=returns_data,
        start_date="2025-01-02",
        holding_days=21
    )

    print(f"\n=== 보유 기간 ===")
    print(f"시작일: {result['start_date'].strftime('%Y-%m-%d')}")
    print(f"종료일: {result['end_date'].strftime('%Y-%m-%d')}")
    print(f"보유 기간: 21일")

    print(f"\n=== 21일간 누적 수익률 ===")
    for asset, ret in result['cumulative_returns'].items():
        if result['initial_weights'][asset] > 0.001:  # 보유 자산만 출력
            print(f"{asset:20s}: {ret:>8.2%}")

    print(f"\n=== 21일 후 실제 비중 ===")
    for asset, weight in result['actual_weights'].items():
        if weight > 0.001:
            print(f"{asset:20s}: {weight:>8.2%}")
    print(f"합계: {result['actual_weights'].sum():.6f}")

    print(f"\n=== 포트폴리오 전체 수익률 ===")
    print(f"총 수익률: {result['total_return']:>8.2%}")
    print(f"최종 가치 배율: {result['total_final_value']:.6f}")

    print(f"\n=== 비중 변화 ===")
    for asset in initial_weights.index:
        if result['initial_weights'][asset] > 0.001:
            initial = result['initial_weights'][asset]
            actual = result['actual_weights'][asset]
            change = actual - initial
            print(f"{asset:20s}: {initial:>8.2%} → {actual:>8.2%} (변화: {change:>+7.2%}p)")

    print("\n" + "=" * 80)
