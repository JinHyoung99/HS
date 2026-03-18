"""
Reverse Optimization Module

시장 균형 상태에서 역최적화를 통해 내재 초과수익률(Implied Excess Returns)을 계산하는 모듈
Black-Litterman 모델의 Prior로 사용됨

이론적 배경:
-----------
시장 균형 상태에서 접선 포트폴리오(Tangency Portfolio)의 1차 조건:
    μ - rf = λ * Σ * w

여기서:
    μ: 자산의 기대 총수익률
    rf: 무위험 수익률
    λ: 위험 회피 계수 (risk aversion coefficient)
    Σ: 공분산 행렬
    w: 시장 균형 가중치

역최적화 공식:
    Π = λ * Σ * w

여기서 Π는 내재 초과수익률(Implied Excess Returns)

Reference:
----------
He, G., & Litterman, R. (1999). The Intuition Behind Black-Litterman Model Portfolios.
Goldman Sachs Asset Management.
"""

import pandas as pd
import numpy as np


def reverse_optimization(
    market_weights,
    cov_matrix,
    risk_aversion=2.5
):
    """
    Reverse Optimization을 통해 시장 균형 상태에서의 내재 초과수익률 계산

    시장 균형에서 접선 포트폴리오의 1차 조건:
    μ - rf = λ * Σ * w

    Parameters:
    -----------
    market_weights : pd.Series or np.array
        시장 균형 가중치 (합이 1이 되도록 정규화됨)
    cov_matrix : pd.DataFrame or np.array
        자산들의 공분산 행렬 (연율화)
    risk_aversion : float, optional
        위험 회피 계수 (λ, lambda)
        - 일반적으로 2~4 범위
        - 2.5가 널리 사용되는 기본값
        - 값이 클수록 투자자가 더 위험 회피적
        - 이론적 의미: 단위 위험당 요구하는 초과 수익률

    Returns:
    --------
    pd.Series or np.array
        내재 초과수익률 Π (연율화, 무위험 수익률 제외)
        - 시장이 암묵적으로 가격에 반영하고 있는 초과수익률
        - Black-Litterman 모델의 Prior로 사용됨

    Example:
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> from covariance_matrix import shrinkage_covariance_matrix
    >>>
    >>> # 공분산 행렬 계산
    >>> cov = shrinkage_covariance_matrix('2024-12-31')
    >>>
    >>> # 시장 가중치 (예시)
    >>> weights = pd.Series([0.3, 0.3, 0.2, 0.1, 0.1], index=cov.index)
    >>>
    >>> # 역최적화
    >>> implied_returns = reverse_optimization(weights, cov, risk_aversion=2.5)
    >>> print(implied_returns)
    """
    # 입력값을 numpy array로 변환
    if isinstance(market_weights, pd.Series):
        w = market_weights.values
        asset_names = market_weights.index
    else:
        w = np.array(market_weights)
        asset_names = None

    if isinstance(cov_matrix, pd.DataFrame):
        Sigma = cov_matrix.values
        if asset_names is None:
            asset_names = cov_matrix.index
    else:
        Sigma = np.array(cov_matrix)

    # 가중치 정규화 (합이 1이 되도록)
    w = w / w.sum()

    # Reverse Optimization 공식: Π = λ * Σ * w
    implied_excess_returns = risk_aversion * (Sigma @ w)

    # pd.Series로 반환 (asset_names가 있는 경우)
    if asset_names is not None:
        return pd.Series(implied_excess_returns, index=asset_names, name='implied_excess_returns')
    else:
        return implied_excess_returns

