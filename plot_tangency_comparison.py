"""
Tangency 포트폴리오 비교 시각화 (현금 포함)
- GMP Tangency (벤치마크)
- BL+SCR Tangency (우리 전략)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# 한글 폰트 설정
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False


def main():
    print("="*80)
    print("Tangency 포트폴리오 비교 시각화 (GMP vs BL+SCR)")
    print("="*80 + "\n")

    # 데이터 로드
    print("데이터 로드 중...")

    # compare_tangency_performance.py에서 계산한 일별 수익률 사용
    daily_returns = pd.read_csv("tangency_daily_returns.csv", index_col=0, parse_dates=True)

    returns_df = pd.read_csv("gmp_returns.csv", index_col=0, parse_dates=True)
    rebal_history = pd.read_csv("rebalancing_history_realistic_costs.csv")
    rebal_history['date'] = pd.to_datetime(rebal_history['date'])

    # 무위험 수익률 로드
    rf_kr_monthly = pd.read_csv("시장금리(월,분기,년)_17204226.csv", header=None, names=['date', 'rate'])
    rf_kr_monthly['date'] = pd.to_datetime(rf_kr_monthly['date'])
    rf_kr_monthly = rf_kr_monthly.set_index('date')
    rf_kr_daily = rf_kr_monthly.reindex(returns_df.index, method='ffill')
    rf_kr_df = pd.DataFrame({
        'Annualized_LogReturn': np.log(1 + rf_kr_daily['rate'] / 100)
    }, index=rf_kr_daily.index)
    rf_kr_daily_rate = rf_kr_df['Annualized_LogReturn'] / 252

    asset_cols = returns_df.columns.tolist()

    print(f"분석 기간: {daily_returns.index[0].date()} ~ {daily_returns.index[-1].date()}")
    print(f"리밸런싱 횟수: {len(rebal_history)}회\n")

    # 초기 포트폴리오 가치
    initial_value = 1.0  # 정규화된 가치 (누적 수익률로 표현)

    # 일별 수익률로부터 누적 가치 계산
    gmp_cumulative_log_returns = daily_returns['GMP_Tangency'].cumsum()
    blscr_cumulative_log_returns = daily_returns['BLSCR_Tangency'].cumsum()

    gmp_values = np.exp(gmp_cumulative_log_returns)
    blscr_values = np.exp(blscr_cumulative_log_returns)

    # DataFrame 생성 (일별 수익률 기반)
    df_dates = pd.DataFrame({
        'date': daily_returns.index,
        'GMP Tangency_value': gmp_values.values,
        'BL+SCR Tangency_value': blscr_values.values
    })

    # 리밸런싱 시점의 현금 비중과 SCR 데이터를 가져와서 일별로 보간
    df_dates = df_dates.set_index('date')

    # 리밸런싱 히스토리에서 현금 비중 추출
    rebal_cash_gmp = {}
    rebal_cash_blscr = {}
    rebal_scr_gmp = {}
    rebal_scr_blscr = {}

    for idx, row in rebal_history.iterrows():
        date = row['date']
        pv = row['portfolio_value_before_cost']

        # 현금 비중
        rebal_cash_gmp[date] = row['gmp_cash_weight']
        rebal_cash_blscr[date] = row['cash_weight']

        # SCR 비중 (포트폴리오 가치 대비 %)
        scr_limit_ratio = (row['scr_limit'] / pv) * 100

        # GMP: scaling 후 최종 SCR
        gmp_scr_original = (row['gmp_scr'] / pv) * 100
        gmp_scr_final = min(gmp_scr_original, scr_limit_ratio)
        rebal_scr_gmp[date] = gmp_scr_final

        # BL+SCR: scaling 후 최종 SCR
        tangency_scr_original = (row['tangency_scr'] / pv) * 100
        tangency_scr_final = min(tangency_scr_original, scr_limit_ratio)
        rebal_scr_blscr[date] = tangency_scr_final

    # 일별 데이터를 forward fill로 채우기
    df_dates['GMP Tangency_cash'] = pd.Series(rebal_cash_gmp).reindex(df_dates.index, method='ffill')
    df_dates['BL+SCR Tangency_cash'] = pd.Series(rebal_cash_blscr).reindex(df_dates.index, method='ffill')
    df_dates['GMP Tangency_scr'] = pd.Series(rebal_scr_gmp).reindex(df_dates.index, method='ffill')
    df_dates['BL+SCR Tangency_scr'] = pd.Series(rebal_scr_blscr).reindex(df_dates.index, method='ffill')

    # 누적 수익률 계산
    print("\n전략별 최종 수익률:")
    gmp_cumulative_return = (gmp_values.iloc[-1] - 1) * 100
    blscr_cumulative_return = (blscr_values.iloc[-1] - 1) * 100
    print(f"  {'GMP Tangency':30s}: {gmp_cumulative_return:>8.2f}%")
    print(f"  {'BL+SCR Tangency':30s}: {blscr_cumulative_return:>8.2f}%")

    # 그래프 생성 (3개 subplot)
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))

    colors = {
        'GMP Tangency': '#1f77b4',
        'BL+SCR Tangency': '#d62728'
    }

    # 상단: 누적 수익률
    ax1 = axes[0]
    gmp_cumulative_returns_pct = (df_dates['GMP Tangency_value'] - 1) * 100
    blscr_cumulative_returns_pct = (df_dates['BL+SCR Tangency_value'] - 1) * 100

    ax1.plot(df_dates.index, gmp_cumulative_returns_pct,
             label='GMP Tangency', linewidth=2, alpha=0.9, color=colors['GMP Tangency'])
    ax1.plot(df_dates.index, blscr_cumulative_returns_pct,
             label='BL+SCR Tangency', linewidth=2, alpha=0.9, color=colors['BL+SCR Tangency'])

    ax1.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax1.set_ylabel('누적 수익률 (%)', fontsize=11, fontweight='bold')
    ax1.set_title('누적 수익률 비교', fontsize=13, fontweight='bold')
    ax1.legend(loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)

    # 중간: 현금 비중
    ax2 = axes[1]
    gmp_cash_pct = df_dates['GMP Tangency_cash'] * 100
    blscr_cash_pct = df_dates['BL+SCR Tangency_cash'] * 100

    ax2.plot(df_dates.index, gmp_cash_pct,
             label='GMP Tangency', linewidth=2, alpha=0.9, color=colors['GMP Tangency'])
    ax2.plot(df_dates.index, blscr_cash_pct,
             label='BL+SCR Tangency', linewidth=2, alpha=0.9, color=colors['BL+SCR Tangency'])

    ax2.set_ylabel('현금 비중 (%)', fontsize=11, fontweight='bold')
    ax2.set_title('현금 비중 변화 (SCR 제약 없음)', fontsize=13, fontweight='bold')
    ax2.legend(loc='best', fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)

    # 하단: 일별 SCR (포트폴리오 가치 대비 비중 %)
    ax3 = axes[2]
    scr_limit_ratio = 25.0  # SCR 상한 25%
    ax3.axhline(y=scr_limit_ratio, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'SCR 상한 ({scr_limit_ratio:.1f}%)')

    ax3.plot(df_dates.index, df_dates['GMP Tangency_scr'],
             label='GMP Tangency', linewidth=1.5, alpha=0.8, color=colors['GMP Tangency'])
    ax3.plot(df_dates.index, df_dates['BL+SCR Tangency_scr'],
             label='BL+SCR Tangency', linewidth=1.5, alpha=0.8, color=colors['BL+SCR Tangency'])

    ax3.set_ylabel('SCR 비중 (%)', fontsize=11, fontweight='bold')
    ax3.set_xlabel('날짜', fontsize=11, fontweight='bold')
    ax3.set_title('일별 SCR 비교 (포트폴리오 가치 대비)', fontsize=13, fontweight='bold')
    ax3.legend(loc='best', fontsize=10)
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    output_file = 'tangency_comparison_gmp_vs_blscr.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\n그래프 저장 완료: {output_file}")
    plt.close()

    print("\n완료!")


if __name__ == "__main__":
    main()
