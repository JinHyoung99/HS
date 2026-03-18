"""
LSTM 재학습 스크립트 (개선 버전)

학습 데이터: ~2023-12-31
예측 기간: 2024-01-01 ~ 2026-02-11

개선 사항:
1. Forward window: 21일로 수정 (리밸런싱 주기와 일치)
2. Epoch 증가: 30으로 설정
3. 예측 기간 명확히 분리
4. 오메가 계산 로직 개선
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

# TensorFlow 임포트
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    from tensorflow.keras.optimizers import Adam
    print("TensorFlow 로드 완료")
except ImportError:
    print("TensorFlow가 설치되지 않았습니다. 설치 후 재실행하세요.")
    exit()

# ========================================
# 1. 설정
# ========================================
LOOKBACK_WINDOW = 60        # 과거 60일 패턴 관찰
FORWARD_WINDOW = 21         # 미래 21일 예측 (리밸런싱 주기)
MIN_TRAIN_DAYS = 756        # 최소 학습 데이터 (3년)
TRAINING_WINDOW_SIZE = 1260 # Rolling Window 크기 (5년)
EPOCHS = 30                 # 학습 반복 횟수
BATCH_SIZE = 32             # 배치 크기

TRAIN_END_DATE = '2023-12-31'
PREDICT_START_DATE = '2024-01-01'
PREDICT_END_DATE = '2026-02-11'

# ========================================
# 2. 데이터 로드
# ========================================
print("="*80)
print("LSTM 재학습 시작")
print("="*80)

# 데이터 로드
df = pd.read_csv("../gmp_returns.csv", index_col=0, parse_dates=True)
df = df.sort_index()

print(f"\n전체 데이터 기간: {df.index.min().date()} ~ {df.index.max().date()}")
print(f"자산 수: {len(df.columns)}")
print(f"자산: {list(df.columns)}")

# ========================================
# 3. 데이터 분할
# ========================================
train_end = pd.Timestamp(TRAIN_END_DATE)
predict_start = pd.Timestamp(PREDICT_START_DATE)
predict_end = pd.Timestamp(PREDICT_END_DATE)

# 학습용 데이터 (전체 과거)
train_data = df[df.index <= train_end]
print(f"\n학습 데이터 기간: {train_data.index.min().date()} ~ {train_data.index.max().date()}")
print(f"학습 데이터 개수: {len(train_data)}일")

# 예측 기간 확인
predict_data = df[(df.index >= predict_start) & (df.index <= predict_end)]
print(f"\n예측 기간: {predict_data.index.min().date()} ~ {predict_data.index.max().date()}")
print(f"예측 기간 개수: {len(predict_data)}일")

# ========================================
# 4. 함수 정의
# ========================================
def create_dataset(data, lookback=60, forward_window=21):
    """
    LSTM 학습용 데이터셋 생성
    X: 과거 lookback일의 수익률
    y: 향후 forward_window일의 누적 수익률
    """
    X, y = [], []
    for i in range(lookback, len(data) - forward_window + 1):
        X.append(data[i-lookback:i])
        # 미래 21일간의 수익률 합 (로그수익률의 합)
        future_return = np.sum(data[i : i+forward_window], axis=0)
        y.append(future_return)

    return np.array(X), np.array(y)


def build_lstm_model(input_shape, output_dim):
    """
    LSTM 모델 구조 정의
    """
    model = Sequential()
    model.add(Input(shape=input_shape))

    # LSTM 레이어
    model.add(LSTM(units=64, return_sequences=True))
    model.add(Dropout(0.2))
    model.add(LSTM(units=32, return_sequences=False))
    model.add(Dropout(0.2))

    # 출력층
    model.add(Dense(units=output_dim))

    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    return model


# ========================================
# 5. Rolling Window 예측
# ========================================
n_assets = df.shape[1]
asset_names = df.columns
prediction_results = []
prediction_dates = []

# 전체 데이터 사용 (학습은 train_end까지만)
log_returns = df.copy()

# 예측 시작 인덱스 찾기
predict_start_idx = log_returns.index.get_loc(predict_start)

print(f"\n예측 시작 인덱스: {predict_start_idx} (날짜: {log_returns.index[predict_start_idx].date()})")
print(f"예측 주기: {FORWARD_WINDOW}일")
print(f"Epoch: {EPOCHS}")
print("\n진행 중...", end=" ")

# Rolling Window 예측
step_count = 0
for i in range(predict_start_idx, len(log_returns), FORWARD_WINDOW):
    current_date = log_returns.index[i]

    # 예측 종료 날짜 체크
    if current_date > predict_end:
        break

    # 1. 학습 데이터 구간 설정 (train_end까지만)
    # 현재 시점에서 과거 TRAINING_WINDOW_SIZE만큼 (최대 train_end까지)
    train_end_idx = log_returns.index.get_loc(train_end)
    train_start_idx = max(0, train_end_idx - TRAINING_WINDOW_SIZE)

    train_raw = log_returns.iloc[train_start_idx : train_end_idx + 1].values

    # 최소 학습 데이터 체크
    if len(train_raw) < MIN_TRAIN_DAYS:
        print(f"\n경고: 학습 데이터 부족 ({len(train_raw)}일 < {MIN_TRAIN_DAYS}일)")
        continue

    # 2. X, y 데이터 생성
    scaler_x = MinMaxScaler(feature_range=(-1, 1))
    train_x_scaled = scaler_x.fit_transform(train_raw)

    X_train, y_train_raw = [], []

    for j in range(LOOKBACK_WINDOW, len(train_raw) - FORWARD_WINDOW + 1):
        X_train.append(train_x_scaled[j-LOOKBACK_WINDOW : j])
        y_train_raw.append(np.sum(train_raw[j : j+FORWARD_WINDOW], axis=0))

    X_train = np.array(X_train)
    y_train_raw = np.array(y_train_raw)

    if len(X_train) < 100:
        continue

    # y 스케일링
    scaler_y = MinMaxScaler(feature_range=(-1, 1))
    y_train_scaled = scaler_y.fit_transform(y_train_raw)

    # 3. 모델 학습
    model = build_lstm_model((LOOKBACK_WINDOW, n_assets), n_assets)
    model.fit(X_train, y_train_scaled, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)

    # 4. 예측
    # 현재 시점의 입력 (i-LOOKBACK_WINDOW ~ i)
    current_input_raw = log_returns.iloc[i-LOOKBACK_WINDOW : i].values
    current_input_scaled = scaler_x.transform(current_input_raw)
    current_input = np.expand_dims(current_input_scaled, axis=0)

    predicted_scaled = model.predict(current_input, verbose=0)

    # 5. 역변환
    predicted_real_unit = scaler_y.inverse_transform(predicted_scaled)

    prediction_results.append(predicted_real_unit[0])
    prediction_dates.append(current_date)

    step_count += 1
    if step_count % 5 == 0:
        print(".", end="")

print(f"\n예측 완료! 총 {len(prediction_results)}회 예측")

# ========================================
# 6. 결과 저장
# ========================================
if len(prediction_results) == 0:
    print("경고: 예측 결과가 없습니다.")
    exit()

# DataFrame 생성
predicted_df = pd.DataFrame(prediction_results, index=prediction_dates, columns=asset_names)
predicted_df.index.name = 'Date'

# 월간 수익률로 변환 (21일 → 월)
predicted_monthly = predicted_df / FORWARD_WINDOW * 21

print("\n=== 예측 수익률 (월간) - 상위 5개 ===")
print(predicted_monthly.head())

print("\n=== 예측 수익률 (월간) - 하위 5개 ===")
print(predicted_monthly.tail())

# CSV 저장
output_file = 'lstm_predicted_returns_retrain.csv'
predicted_monthly.to_csv(output_file)
print(f"\n파일 저장 완료: {output_file}")

# ========================================
# 7. 오메가(Omega) 계산
# ========================================
print("\n" + "="*80)
print("오메가(Omega) 계산 시작")
print("="*80)

# 인덱스 통일
pred_df = predicted_monthly.copy()
pred_df.index = pd.to_datetime(pred_df.index).normalize()

real_log_ret = log_returns.copy()
real_log_ret.index = pd.to_datetime(real_log_ret.index).normalize()

# 오차 계산
errors_dict = {}

for asset in pred_df.columns:
    if asset in real_log_ret.columns:
        # 실제 미래 21일 수익률
        real_future_sum = real_log_ret[asset].rolling(window=FORWARD_WINDOW).sum().shift(-FORWARD_WINDOW)
        real_future_monthly = real_future_sum / FORWARD_WINDOW * 21

        # 오차 = 예측 - 실제
        residuals = pred_df[asset] - real_future_monthly
        errors_dict[asset] = residuals

errors_df = pd.DataFrame(errors_dict)
errors_df_clean = errors_df.dropna()

print(f"오차 계산 가능한 예측 횟수: {len(errors_df_clean)}회")

if len(errors_df_clean) == 0:
    print("경고: 오차 계산 불가")
else:
    # Rolling Variance (최근 10번)
    omega_rolling = errors_df_clean.rolling(window=10, min_periods=5).var()

    # 초기값 채우기
    global_var = errors_df_clean.var()
    omega_rolling = omega_rolling.fillna(method='bfill').fillna(global_var)

    # 0 방지
    omega_rolling = omega_rolling.replace(0, 1e-4)
    omega_rolling[omega_rolling < 0] = 1e-4

    # 캘리브레이션 (조정 계수)
    adjustment_factor = 0.1
    omega_rolling = omega_rolling * adjustment_factor

    print(f"\n=== 오메가(Omega) 샘플 ===")
    print(omega_rolling.tail())

    # 저장
    omega_file = 'lstm_omega_retrain.csv'
    omega_rolling.to_csv(omega_file)
    print(f"\n파일 저장 완료: {omega_file}")

# ========================================
# 8. 시각화
# ========================================
print("\n시각화 생성 중...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('LSTM 예측 결과 (재학습)', fontsize=16)

# 첫 4개 자산 시각화
for idx, asset in enumerate(asset_names[:4]):
    row = idx // 2
    col = idx % 2
    ax = axes[row, col]

    ax.plot(predicted_monthly.index, predicted_monthly[asset], label='Predicted', linewidth=2)
    ax.axhline(0, color='black', linestyle='--', alpha=0.5)
    ax.set_title(f'{asset} - Monthly Return Prediction')
    ax.set_ylabel('Monthly Return')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lstm_predictions_retrain.png', dpi=300, bbox_inches='tight')
print("시각화 저장 완료: lstm_predictions_retrain.png")

print("\n" + "="*80)
print("LSTM 재학습 완료!")
print("="*80)
