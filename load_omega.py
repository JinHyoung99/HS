"""
고정된 오메가 로드

2025-2026 LSTM 예측 오차로 미리 계산된 오메가 행렬 로드
"""

import pandas as pd
import numpy as np


def get_omega_matrix():
    """
    고정된 오메가 행렬 반환 (대각 행렬)

    Returns:
    --------
    np.ndarray : 오메가 대각 행렬 (7x7)
    """
    omega_df = pd.read_csv('lstm_omega_fixed.csv', index_col=0)
    omega_values = omega_df.iloc[:, 0]  # 첫 번째 컬럼을 Series로
    omega_matrix = np.diag(omega_values.values)
    return omega_matrix


def get_omega_values():
    """
    오메가 값 Series 반환

    Returns:
    --------
    pd.Series : 각 자산의 오메가
    """
    omega_df = pd.read_csv('lstm_omega_fixed.csv', index_col=0)
    omega_values = omega_df.iloc[:, 0]  # 첫 번째 컬럼을 Series로
    return omega_values


if __name__ == "__main__":
    print("=== 고정된 오메가 로드 테스트 ===\n")

    # Series 형태
    omega_values = get_omega_values()
    print("오메가 값 (Series):")
    print(omega_values)

    # Matrix 형태
    omega_matrix = get_omega_matrix()
    print("\n오메가 행렬 (대각 행렬):")
    print(omega_matrix)
