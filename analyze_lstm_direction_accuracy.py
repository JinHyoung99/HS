"""
모든 자산군별 LSTM 방향 예측 정확도 분석
"""

import pandas as pd
import numpy as np

print("데이터 로드 중...")

# 상세 비교 데이터 로드
comparison_df = pd.read_csv('lstm_vs_actual_comparison.csv')
comparison_df['date'] = pd.to_datetime(comparison_df['date'])

# 자산 목록 추출
asset_cols = []
for col in comparison_df.columns:
    if col.endswith('_predicted'):
        asset_name = col.replace('_predicted', '')
        asset_cols.append(asset_name)

print(f"분석 자산 수: {len(asset_cols)}")
print(f"분석 기간: {len(comparison_df)}개월\n")

# 각 자산별 방향 정확도 분석
print("="*100)
print("자산별 LSTM 방향 예측 정확도")
print("="*100)

for asset in asset_cols:
    print(f"\n{'='*100}")
    print(f"{asset}")
    print(f"{'='*100}")

    pred_col = f'{asset}_predicted'
    actual_col = f'{asset}_actual'

    # 테이블 헤더
    print(f"\n12개월 중 몇 개월을 방향 맞춤:")
    print(f"{'날짜':12s} {'예측':>10s} {'실제':>10s} {'방향 맞춤?':>15s}")
    print("-" * 55)

    correct_count = 0
    total_count = len(comparison_df)

    results = []

    for idx, row in comparison_df.iterrows():
        date_str = row['date'].strftime('%Y-%m')
        pred_val = row[pred_col]
        actual_val = row[actual_col]
        error = row[f'{asset}_error']

        # 방향 판단 (0에 가까운 경우 threshold 적용)
        threshold = 0.001  # 0.1% 이하는 중립으로 간주

        pred_direction = 'UP' if pred_val > threshold else ('DOWN' if pred_val < -threshold else 'FLAT')
        actual_direction = 'UP' if actual_val > threshold else ('DOWN' if actual_val < -threshold else 'FLAT')

        # 방향 일치 여부
        if pred_direction == actual_direction:
            if pred_direction == 'UP':
                direction_match = '✅ 상승'
            elif pred_direction == 'DOWN':
                direction_match = '✅ 하락'
            else:
                direction_match = '✅ 보합'
            correct_count += 1
        elif pred_direction == 'FLAT' or actual_direction == 'FLAT':
            direction_match = '◯ 중립'  # 중립은 부분 점수
            correct_count += 0.5
        else:
            direction_match = '❌'

        # 예측/실제 값에 부호 추가
        pred_str = f"+{pred_val*100:.2f}%" if pred_val >= 0 else f"{pred_val*100:.2f}%"
        actual_str = f"+{actual_val*100:.2f}%" if actual_val >= 0 else f"{actual_val*100:.2f}%"

        print(f"{date_str:12s} {pred_str:>10s} {actual_str:>10s} {direction_match:>15s}")

        results.append({
            'date': date_str,
            'predicted': pred_str,
            'actual': actual_str,
            'match': direction_match,
            'error': f"{error*100:.2f}%"
        })

    accuracy = (correct_count / total_count) * 100
    print("-" * 55)
    print(f"방향 정확도: {correct_count:.1f}/{total_count} = {accuracy:.2f}%")

    # 통계 요약
    pred_vals = comparison_df[pred_col].values
    actual_vals = comparison_df[actual_col].values

    print(f"\n통계 요약:")
    print(f"  예측 평균: {pred_vals.mean()*100:>7.2f}% (범위: {pred_vals.min()*100:.2f}% ~ {pred_vals.max()*100:.2f}%)")
    print(f"  실제 평균: {actual_vals.mean()*100:>7.2f}% (범위: {actual_vals.min()*100:.2f}% ~ {actual_vals.max()*100:.2f}%)")
    print(f"  평균 오차: {abs(pred_vals - actual_vals).mean()*100:>7.2f}%")
    print(f"  상관계수: {np.corrcoef(pred_vals, actual_vals)[0,1]:>8.4f}")

# 전체 요약
print(f"\n\n{'='*100}")
print("전체 자산군 방향 정확도 요약")
print(f"{'='*100}")
print(f"{'자산':20s} {'방향 정확도':>15s} {'평균 예측':>12s} {'평균 실제':>12s} {'평균 오차':>12s} {'상관계수':>10s}")
print("-" * 85)

summary_data = []

for asset in asset_cols:
    pred_col = f'{asset}_predicted'
    actual_col = f'{asset}_actual'
    error_col = f'{asset}_error'

    pred_vals = comparison_df[pred_col].values
    actual_vals = comparison_df[actual_col].values
    errors = comparison_df[error_col].values

    # 방향 정확도 계산
    threshold = 0.001
    correct = 0
    for p, a in zip(pred_vals, actual_vals):
        p_dir = 'UP' if p > threshold else ('DOWN' if p < -threshold else 'FLAT')
        a_dir = 'UP' if a > threshold else ('DOWN' if a < -threshold else 'FLAT')
        if p_dir == a_dir:
            correct += 1
        elif p_dir == 'FLAT' or a_dir == 'FLAT':
            correct += 0.5

    accuracy = (correct / len(pred_vals)) * 100
    corr = np.corrcoef(pred_vals, actual_vals)[0,1]

    print(f"{asset:20s} {correct:.1f}/{len(pred_vals)} ({accuracy:.1f}%)  "
          f"{pred_vals.mean()*100:>11.2f}% {actual_vals.mean()*100:>11.2f}% "
          f"{abs(errors).mean()*100:>11.2f}% {corr:>10.4f}")

    summary_data.append({
        '자산': asset,
        '방향정확도': f"{accuracy:.1f}%",
        '평균예측': f"{pred_vals.mean()*100:.2f}%",
        '평균실제': f"{actual_vals.mean()*100:.2f}%",
        '평균오차': f"{abs(errors).mean()*100:.2f}%",
        '상관계수': f"{corr:.4f}"
    })

# CSV 저장
summary_df = pd.DataFrame(summary_data)
summary_df.to_csv('lstm_direction_accuracy_summary.csv', index=False, encoding='utf-8-sig')
print(f"\n요약 데이터 저장: lstm_direction_accuracy_summary.csv")

print("\n완료!")
