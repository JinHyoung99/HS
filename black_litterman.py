"""
Black-Litterman Model

시장 균형 초과수익률(Prior)과 투자자 전망(Views)을 결합
고정 오메가 사용
"""

import pandas as pd
import numpy as np
from load_omega import get_omega_matrix


def black_litterman(implied_excess_returns, cov_matrix, P, Q, tau=0.025, omega=None):
    """
    Black-Litterman 모델: 사후 초과수익률 계산

    Parameters:
    -----------
    implied_excess_returns : pd.Series
        내재 초과수익률 Π (연율화)
    cov_matrix : pd.DataFrame
        공분산 행렬 (연율화)
    P : np.array
        View matrix (k x n)
    Q : np.array
        예상 초과수익률 벡터 (k,)
    tau : float
        스칼라 파라미터 (default: 0.025)
    omega : np.array, optional
        View의 불확실성 행렬 (k x k). None이면 고정 오메가 로드

    Returns:
    --------
    pd.Series : 사후 초과수익률
    """
    pi = implied_excess_returns.values
    Sigma = cov_matrix.values
    asset_names = implied_excess_returns.index

    # Omega 처리: 전달되지 않으면 고정 오메가 로드
    if omega is None:
        omega = get_omega_matrix()

    # Black-Litterman 공식
    tau_Sigma_inv = np.linalg.inv(tau * Sigma)
    omega_inv = np.linalg.inv(omega)

    M_inv = tau_Sigma_inv + P.T @ omega_inv @ P
    M = np.linalg.inv(M_inv)

    posterior_excess_returns = M @ (tau_Sigma_inv @ pi + P.T @ omega_inv @ Q)

    return pd.Series(posterior_excess_returns, index=asset_names)
