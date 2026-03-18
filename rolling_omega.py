"""
Rolling Omega 계산 모듈

실전 운용을 위한 동적 Omega 추정:
- 과거 예측 오차의 롤링 분산을 사용
- Look-ahead bias 제거 (미래 정보 사용 안 함)
"""

import pandas as pd
import numpy as np
from datetime import timedelta


class RollingOmegaCalculator:
    """
    Rolling Omega 계산기

    과거 N개의 예측 오차를 기반으로 현재 시점의 Omega (예측 불확실성) 추정
    """

    def __init__(self,
                 prediction_file='predicted_returns_2025_onward.csv',
                 actual_returns_file='gmp_returns.csv',
                 forward_days=21,
                 lookback_periods=10,
                 min_periods=5,
                 adjustment_factor=0.1,
                 fallback_omega_file='lstm_omega_fixed.csv'):
        """
        Parameters:
        -----------
        prediction_file : str
            LSTM 예측값 파일
        actual_returns_file : str
            실제 수익률 데이터 파일
        forward_days : int
            예측 기간 (영업일, 기본 21일 = 1개월)
        lookback_periods : int
            과거 몇 개의 예측을 볼 것인가 (기본 10개)
        min_periods : int
            최소 필요한 오차 샘플 수 (기본 5개)
        adjustment_factor : float
            Omega 조정 계수 (기본 0.1)
        fallback_omega_file : str
            데이터 부족 시 사용할 고정 Omega 파일
        """
        self.forward_days = forward_days
        self.lookback_periods = lookback_periods
        self.min_periods = min_periods
        self.adjustment_factor = adjustment_factor

        # 데이터 로드
        self.predictions = pd.read_csv(prediction_file, index_col=0, parse_dates=True)
        self.actual_returns = pd.read_csv(actual_returns_file, index_col=0, parse_dates=True)

        # Fallback omega
        self.fallback_omega = pd.read_csv(fallback_omega_file, index_col=0).iloc[:, 0]

        # 자산 목록 (순서 유지)
        self.asset_names = self.predictions.columns.tolist()

        # 예측 오차 캐시 (성능 향상)
        self._error_cache = {}

    def _calculate_realized_return(self, start_date, forward_days=None):
        """
        특정 시점부터 forward_days 동안의 실제 수익률 계산

        Parameters:
        -----------
        start_date : pd.Timestamp
            시작일
        forward_days : int
            예측 기간 (영업일)

        Returns:
        --------
        pd.Series : 각 자산의 실제 수익률 (로그 수익률 합산)
                   데이터 부족 시 None
        """
        if forward_days is None:
            forward_days = self.forward_days

        # 시작일 이후 데이터 필터링
        future_data = self.actual_returns[self.actual_returns.index > start_date]

        # forward_days 만큼 데이터가 있는지 확인
        if len(future_data) < forward_days:
            return None  # 데이터 부족

        # 정확히 forward_days만큼의 수익률 합산
        future_returns = future_data.iloc[:forward_days]
        realized_return = future_returns[self.asset_names].sum()

        # 월간 수익률로 정규화 (21영업일 기준)
        realized_monthly = realized_return / forward_days * 21

        return realized_monthly

    def _calculate_prediction_error(self, pred_date):
        """
        특정 예측일의 오차 계산

        Parameters:
        -----------
        pred_date : pd.Timestamp
            예측 시점

        Returns:
        --------
        pd.Series : 예측 오차 (예측값 - 실제값)
                   계산 불가 시 None
        """
        # 캐시 확인
        if pred_date in self._error_cache:
            return self._error_cache[pred_date]

        # 예측값 존재 확인
        if pred_date not in self.predictions.index:
            return None

        # 예측값
        prediction = self.predictions.loc[pred_date, self.asset_names]

        # 실제값 계산
        realized = self._calculate_realized_return(pred_date, self.forward_days)

        if realized is None:
            return None  # 데이터 부족

        # 오차 = 예측 - 실제
        error = prediction - realized

        # 캐시 저장
        self._error_cache[pred_date] = error

        return error

    def calculate_rolling_omega(self, current_date, return_diagnostics=False):
        """
        현재 시점의 Rolling Omega 계산

        Parameters:
        -----------
        current_date : str or pd.Timestamp
            현재 리밸런싱 날짜
        return_diagnostics : bool
            진단 정보 반환 여부

        Returns:
        --------
        np.ndarray : Omega 대각 행렬 (n_assets x n_assets)
        dict (선택) : 진단 정보
        """
        current_date = pd.Timestamp(current_date)

        # 과거 예측일들 수집 (current_date 이전만)
        past_predictions = self.predictions[self.predictions.index < current_date]

        if len(past_predictions) == 0:
            # 과거 데이터 없음 → fallback
            omega_diag = self.fallback_omega.values
            omega_matrix = np.diag(omega_diag)

            if return_diagnostics:
                return omega_matrix, {
                    'method': 'fallback',
                    'reason': 'no_past_predictions',
                    'n_errors': 0
                }
            return omega_matrix

        # 최근 lookback_periods개의 예측 선택
        recent_predictions = past_predictions.tail(self.lookback_periods)

        # 각 예측일의 오차 계산
        errors_list = []
        valid_dates = []

        for pred_date in recent_predictions.index:
            error = self._calculate_prediction_error(pred_date)
            if error is not None:
                errors_list.append(error)
                valid_dates.append(pred_date)

        # 최소 샘플 수 확인
        if len(errors_list) < self.min_periods:
            # 데이터 부족 → fallback
            omega_diag = self.fallback_omega.values
            omega_matrix = np.diag(omega_diag)

            if return_diagnostics:
                return omega_matrix, {
                    'method': 'fallback',
                    'reason': 'insufficient_data',
                    'n_errors': len(errors_list),
                    'min_required': self.min_periods
                }
            return omega_matrix

        # 오차 DataFrame 생성
        errors_df = pd.DataFrame(errors_list, index=valid_dates, columns=self.asset_names)

        # Rolling 분산 계산
        omega_variance = errors_df.var(axis=0)

        # 0 방지 및 음수 처리
        omega_variance = omega_variance.replace(0, 1e-4)
        omega_variance[omega_variance < 0] = 1e-4

        # 조정 계수 적용
        omega_adjusted = omega_variance * self.adjustment_factor

        # 대각 행렬로 변환
        omega_matrix = np.diag(omega_adjusted.values)

        if return_diagnostics:
            diagnostics = {
                'method': 'rolling',
                'n_errors': len(errors_list),
                'lookback_periods': self.lookback_periods,
                'error_dates': valid_dates,
                'omega_values': omega_adjusted.to_dict(),
                'mean_abs_error': errors_df.abs().mean().to_dict()
            }
            return omega_matrix, diagnostics

        return omega_matrix

    def get_omega_series(self, current_date):
        """
        Omega 값을 Series로 반환 (편의 함수)

        Parameters:
        -----------
        current_date : str or pd.Timestamp
            현재 날짜

        Returns:
        --------
        pd.Series : 각 자산의 Omega 값
        """
        omega_matrix = self.calculate_rolling_omega(current_date)
        omega_diag = np.diag(omega_matrix)
        return pd.Series(omega_diag, index=self.asset_names)


def get_rolling_omega_matrix(current_date,
                              prediction_file='predicted_returns_2025_onward.csv',
                              actual_returns_file='gmp_returns.csv',
                              **kwargs):
    """
    Rolling Omega 행렬 반환 (간편 함수)

    Parameters:
    -----------
    current_date : str or pd.Timestamp
        현재 리밸런싱 날짜
    prediction_file : str
        예측값 파일
    actual_returns_file : str
        실제 수익률 파일
    **kwargs : dict
        RollingOmegaCalculator 추가 파라미터

    Returns:
    --------
    np.ndarray : Omega 대각 행렬
    """
    calculator = RollingOmegaCalculator(
        prediction_file=prediction_file,
        actual_returns_file=actual_returns_file,
        **kwargs
    )
    return calculator.calculate_rolling_omega(current_date)


if __name__ == "__main__":
    print("="*80)
    print("Rolling Omega 계산기 테스트")
    print("="*80)

    # 계산기 생성
    calculator = RollingOmegaCalculator()

    # 테스트 날짜들
    test_dates = [
        '2025-04-01',
        '2025-07-01',
        '2025-10-01',
        '2026-01-01'
    ]

    print("\n테스트 날짜별 Omega 계산:\n")

    for date in test_dates:
        omega_matrix, diagnostics = calculator.calculate_rolling_omega(
            date,
            return_diagnostics=True
        )

        print(f"날짜: {date}")
        print(f"  방법: {diagnostics['method']}")
        print(f"  사용 오차 수: {diagnostics['n_errors']}")

        if diagnostics['method'] == 'rolling':
            print(f"  Omega 값:")
            for asset, value in diagnostics['omega_values'].items():
                print(f"    {asset:20s}: {value:.6f}")
        print()

    print("="*80)
    print("완료!")
