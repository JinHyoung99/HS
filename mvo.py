"""
Mean-Variance Optimization (MVO)

Sharpe Ratio 최대화를 통한 포트폴리오 최적 비중 계산
"""

import pandas as pd
import numpy as np
from scipy.optimize import minimize


def mean_variance_optimization(expected_returns, cov_matrix, risk_free_rate=0.0):
    """
    Mean-Variance Optimization (Sharpe Ratio 최대화)

    Parameters:
    -----------
    expected_returns : pd.Series
        기대수익률 (연율화)
    cov_matrix : pd.DataFrame
        공분산 행렬 (연율화)
    risk_free_rate : float
        무위험 수익률 (연율화, default: 0.0)

    Returns:
    --------
    dict : {
        'weights': 최적 가중치 (pd.Series),
        'return': 포트폴리오 기대수익률,
        'volatility': 포트폴리오 변동성,
        'sharpe_ratio': 샤프 비율,
        'success': 최적화 성공 여부
    }
    """
    mu = expected_returns.values
    Sigma = cov_matrix.values
    asset_names = expected_returns.index
    n_assets = len(mu)

    # 초과 수익률 확인
    excess_returns = mu - risk_free_rate

    # 모든 자산의 초과 수익률이 음수인 경우: 최소 분산 포트폴리오
    if (excess_returns <= 0).all():
        def objective(weights):
            return weights.T @ Sigma @ weights
    else:
        # Sharpe Ratio 최대화
        def objective(weights):
            portfolio_return = weights @ mu
            portfolio_volatility = np.sqrt(weights.T @ Sigma @ weights)
            if portfolio_volatility < 1e-10:
                return 1e10
            sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_volatility
            return -sharpe_ratio

    # 제약 조건: 가중치 합 = 1
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]

    # 경계 조건: 공매도 금지 (0 <= weight <= 1)
    bounds = tuple((0, 1) for _ in range(n_assets))

    # 초기 가중치: 균등 배분
    initial_weights = np.array([1/n_assets] * n_assets)

    # 최적화 실행
    result = minimize(
        objective,
        initial_weights,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000}
    )

    # 결과 처리
    if result.success:
        optimal_weights = result.x
        portfolio_return = optimal_weights @ mu
        portfolio_volatility = np.sqrt(optimal_weights.T @ Sigma @ optimal_weights)
        sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_volatility if portfolio_volatility > 0 else 0

        return {
            'weights': pd.Series(optimal_weights, index=asset_names, name='weights'),
            'return': portfolio_return,
            'volatility': portfolio_volatility,
            'sharpe_ratio': sharpe_ratio,
            'success': True
        }
    else:
        return {
            'weights': None,
            'return': None,
            'volatility': None,
            'sharpe_ratio': None,
            'success': False,
            'message': result.message
        }
