"""
역사적 공분산 행렬 계산

gmp_returns.csv 데이터 (2013-05 ~ 2024-12-31)로 고정 공분산 행렬 계산
리밸런싱 기간(2025-2026) 전체에서 동일한 공분산 행렬 사용
"""

import pandas as pd

# 전역 변수로 공분산 행렬 캐싱
_COV_MATRIX = None
_RETURNS_DATA = None


def get_covariance_matrix():
    """
    고정 공분산 행렬 반환 (2013-05 ~ 2024-12-31 historical 데이터 기준)

    Returns:
    --------
    pd.DataFrame
        공분산 행렬 (연율화, 일별 → 연간 × 252)

    Example:
    --------
    >>> cov_matrix = get_covariance_matrix()
    """
    global _COV_MATRIX, _RETURNS_DATA

    # 공분산 행렬이 이미 계산되어 있으면 재사용
    if _COV_MATRIX is not None:
        return _COV_MATRIX

    # 데이터 로드 (최초 1회만)
    if _RETURNS_DATA is None:
        _RETURNS_DATA = pd.read_csv('gmp_returns.csv', index_col=0, parse_dates=True)

    # 2024-12-31까지의 historical 데이터만 사용
    historical_end = pd.Timestamp('2024-12-31')
    historical_returns = _RETURNS_DATA.loc[:historical_end]

    print(f"\n[공분산 행렬 계산]")
    print(f"  기간: {historical_returns.index[0].date()} ~ {historical_returns.index[-1].date()}")
    print(f"  관측치 수: {len(historical_returns)}일")

    # 공분산 행렬 계산 (일별)
    cov_matrix_daily = historical_returns.cov()

    # 연율화 (일별 → 연간)
    _COV_MATRIX = cov_matrix_daily * 252

    return _COV_MATRIX
