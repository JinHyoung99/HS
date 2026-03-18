"""
LSTM 예측 수익률 vs 실제 수익률 비교 그래프
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 한글 폰트 설정
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

print("데이터 로드 중...")

# LSTM 예측 수익률 (월간)
predicted_returns_df = pd.read_csv("predicted_returns_2025_onward.csv", index_col=0, parse_dates=True)

# 실제 수익률 (일별 로그수익률)
returns_df = pd.read_csv("gmp_returns.csv", index_col=0, parse_dates=True)

# 리밸런싱 날짜 (21일마다)
history_df = pd.read_csv("rebalancing_history.csv")
history_df['date'] = pd.to_datetime(history_df['date'])
rebal_dates = history_df['date'].tolist()

print(f"분석 기간: {rebal_dates[0].date()} ~ {rebal_dates[-1].date()}")
print(f"리밸런싱 횟수: {len(rebal_dates)}회")

# 자산 목록
asset_cols = predicted_returns_df.columns.tolist()
print(f"자산 수: {len(asset_cols)}")

# 실제 수익률 계산 (리밸런싱 구간별)
actual_monthly_returns = []

for i in range(len(rebal_dates) - 1):
    start_date = rebal_dates[i]
    end_date = rebal_dates[i + 1]

    # 구간 내 일별 수익률 합산 (로그수익률 → 복리 수익률)
    mask = (returns_df.index > start_date) & (returns_df.index <= end_date)
    period_returns = returns_df.loc[mask]

    if len(period_returns) > 0:
        # 일별 로그수익률 합 → 총수익률 변환
        cumulative_log_return = period_returns.sum()
        total_return = np.exp(cumulative_log_return) - 1

        # 월간 수익률로 환산 (21일 ≈ 1개월)
        monthly_return = total_return

        actual_monthly_returns.append({
            'date': start_date,
            **{asset: monthly_return[asset] for asset in asset_cols}
        })

actual_df = pd.DataFrame(actual_monthly_returns)
actual_df = actual_df.set_index('date')

print(f"실제 수익률 계산 완료: {len(actual_df)}개 구간")

# LSTM 예측값 (리밸런싱 시점만 추출)
predicted_df = predicted_returns_df.loc[rebal_dates[:-1]]

print(f"LSTM 예측값 추출 완료: {len(predicted_df)}개")

# 비교 데이터 정렬
comparison_dates = actual_df.index
predicted_aligned = predicted_df.loc[comparison_dates]
actual_aligned = actual_df.loc[comparison_dates]

# 그래프 생성
n_assets = len(asset_cols)
n_cols = 2
n_rows = (n_assets + 1) // 2

fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4*n_rows))
axes = axes.flatten()

for i, asset in enumerate(asset_cols):
    ax = axes[i]

    # LSTM 예측 vs 실제
    ax.plot(comparison_dates, predicted_aligned[asset] * 100,
            'b-o', label='LSTM 예측', linewidth=2, markersize=4)
    ax.plot(comparison_dates, actual_aligned[asset] * 100,
            'r--s', label='실제 수익률', linewidth=2, markersize=4)

    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    ax.set_title(f'{asset}', fontsize=11, fontweight='bold')
    ax.set_ylabel('월간 수익률 (%)', fontsize=10)
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)

    # x축 날짜 포맷
    ax.tick_params(axis='x', rotation=45)

# 빈 subplot 제거
for j in range(i+1, len(axes)):
    fig.delaxes(axes[j])

plt.suptitle('LSTM 예측 수익률 vs 실제 수익률 비교 (월간)', fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('lstm_vs_actual_returns.png', dpi=300, bbox_inches='tight')
print("\n그래프 저장 완료: lstm_vs_actual_returns.png")
plt.close()

# 오차 분석
print("\n" + "="*80)
print("예측 정확도 분석")
print("="*80)

errors = predicted_aligned - actual_aligned
mae = errors.abs().mean()
rmse = np.sqrt((errors ** 2).mean())
mape = (errors.abs() / actual_aligned.abs().replace(0, np.nan)).mean() * 100

print("\n자산별 예측 오차 (MAE, RMSE):")
print(f"{'자산':20s}  {'MAE':>10}  {'RMSE':>10}  {'상관계수':>10}")
print("-" * 55)

summary_data = []
for asset in asset_cols:
    asset_mae = errors[asset].abs().mean()
    asset_rmse = np.sqrt((errors[asset] ** 2).mean())
    correlation = predicted_aligned[asset].corr(actual_aligned[asset])

    print(f"{asset:20s}  {asset_mae*100:>9.2f}%  {asset_rmse*100:>9.2f}%  {correlation:>10.4f}")
    summary_data.append({
        '자산': asset,
        'MAE': f"{asset_mae*100:.2f}%",
        'RMSE': f"{asset_rmse*100:.2f}%",
        '상관계수': f"{correlation:.4f}"
    })

print(f"\n{'평균':20s}  {mae.mean()*100:>9.2f}%  {rmse.mean()*100:>9.2f}%")

# CSV 저장
summary_df = pd.DataFrame(summary_data)
summary_df.to_csv('lstm_prediction_accuracy.csv', index=False)
print("\n예측 정확도 저장 완료: lstm_prediction_accuracy.csv")

# 상세 비교 데이터 저장
comparison_data = []
for date in comparison_dates:
    row = {'date': date}
    for asset in asset_cols:
        row[f'{asset}_predicted'] = predicted_aligned.loc[date, asset]
        row[f'{asset}_actual'] = actual_aligned.loc[date, asset]
        row[f'{asset}_error'] = errors.loc[date, asset]
    comparison_data.append(row)

comparison_df = pd.DataFrame(comparison_data)
comparison_df.to_csv('lstm_vs_actual_comparison.csv', index=False)
print("상세 비교 데이터 저장 완료: lstm_vs_actual_comparison.csv")

print("\n완료!")
