# Portfolio Rebalancing with Black-Litterman and MCR Constraints

K-ICS 규제 하의 LSTM 예측과 Black-Litterman 모델을 활용한 자산배분 최적화 시스템

## 📋 프로젝트 개요

이 프로젝트는 보험사 자산배분을 위한 포트폴리오 리밸런싱 시스템으로, 다음 기능을 제공합니다:

- **LSTM 기반 수익률 예측**: 7개 자산군에 대한 21일 선행 수익률 예측
- **Black-Litterman 모델**: 시장 균형과 예측 뷰를 결합한 사후 수익률 도출
- **MCR (Minimum Capital Requirement) 제약**: K-ICS 규제 자본요구량을 고려한 최적화
- **리밸런싱 전략**: 캘린더 기반 + 임계값 기반 하이브리드 리밸런싱
- **성과 비교**: GMP Tangency vs BL+SCR Tangency 전략 비교

## 🎯 주요 특징

### 1. 리밸런싱 전략
- **캘린더 기반**: 63영업일(분기) 주기 자동 리밸런싱
- **임계값 기반**: 목표 비중 대비 ±10% 이탈 시 리밸런싱
- **거래비용 고려**: 현실적인 매매 비용 반영

### 2. 자산배분 최적화
- **GMP Tangency Portfolio**: 시장 균형 기반 접선 포트폴리오
- **BL+SCR Tangency Portfolio**: LSTM 예측 + MCR 페널티 반영

### 3. 성과 측정
- 누적 수익률, 연율화 수익률
- Sharpe Ratio, Sortino Ratio, Calmar Ratio
- Information Ratio, Maximum Drawdown
- 거래비용, 회전율(Turnover)

## 📊 백테스팅 결과 (2025-01-02 ~ 2026-02-11)

| 전략 | 누적 수익률 | Sharpe Ratio | MDD | 리밸런싱 횟수 |
|------|------------|--------------|-----|--------------|
| BL+SCR Tangency | **31.58%** | **3.73** | -2.48% | 5회 |
| GMP Tangency | 18.77% | 1.97 | -4.10% | 5회 |
| **초과 성과** | **+12.81%p** | **+1.76** | **+1.62%p** | - |

- **Information Ratio**: 2.17
- **설정**: 10% 임계값, MCR 제약 없음 (999.0)

## 🗂️ 프로젝트 구조

```
.
├── README.md                                    # 프로젝트 설명서
├── requirements.txt                             # Python 패키지 의존성
├── .gitignore                                   # Git 제외 파일 목록
│
├── 📁 Core Modules (핵심 모듈)
│   ├── rebalancing_with_realistic_costs.py     # 메인 리밸런싱 엔진 ⭐
│   ├── compare_tangency_performance.py         # 성과 비교 분석
│   ├── plot_tangency_comparison.py             # 시각화 (그래프 생성)
│   ├── performance_metrics.py                  # 성과 지표 계산
│   ├── black_litterman.py                      # Black-Litterman 모델
│   ├── mvo.py                                  # 평균-분산 최적화
│   ├── reverse_optimization.py                 # 역최적화 (GMP → 내재 수익률)
│   ├── MCR.py                                  # MCR 계산 (총 MCR, 한계 MCR)
│   ├── load_omega.py                           # Omega 행렬 로드
│   ├── calculate_historical_covariance.py      # 공분산 행렬 계산
│   └── calculate_actual_weights.py             # 실제 비중 계산
│
├── 📁 LSTM Training
│   └── LSTM_retrain/
│       └── train_lstm_improved.py              # LSTM 모델 재학습
│
├── 📁 Analysis Tools
│   ├── analyze_lstm_direction_accuracy.py      # LSTM 방향성 정확도 분석
│   ├── plot_lstm_vs_actual.py                  # LSTM 예측 vs 실제 비교 그래프
│   └── rolling_omega.py                        # Rolling Omega 계산 (실시간용)
│
├── 📁 Data Files (입력 데이터)
│   ├── gmp_returns.csv                         # GMP 일별 로그 수익률
│   ├── gmp_weights.csv                         # GMP 일별 비중
│   ├── predicted_returns_2025_onward.csv       # LSTM 예측 수익률
│   ├── lstm_omega_fixed.csv                    # 고정 Omega 행렬
│   ├── risk_free_rate_log_annualized.csv       # 미국 무위험 수익률
│   ├── 시장금리(월,분기,년)_17204226.csv         # 한국 무위험 수익률
│   └── MCR.xlsx                                # MCR 충격 계수
│
└── 📁 Output Files (결과 파일)
    ├── rebalancing_history_realistic_costs.csv # 리밸런싱 이력
    ├── portfolio_tracking_realistic_costs.csv  # 포트폴리오 추적
    ├── performance_summary_realistic_costs.csv # 성과 요약
    ├── tangency_daily_returns.csv              # 일별 수익률
    ├── tangency_performance_comparison.csv     # 성과 비교
    ├── transaction_cost_summary_realistic.csv  # 거래비용 요약
    ├── tangency_comparison_gmp_vs_blscr.png    # 비교 그래프
    ├── blscr_tangency_weights_summary.csv      # BL+SCR 비중 요약
    └── gmp_tangency_weights_summary.csv        # GMP 비중 요약
```

## 🚀 빠른 시작

### 1. 설치

```bash
# 저장소 클론
git clone <repository-url>
cd <repository-name>

# 의존성 설치
pip install -r requirements.txt
```

### 2. 실행

#### 메인 리밸런싱 실행
```bash
python rebalancing_with_realistic_costs.py
```

#### 성과 비교 분석
```bash
python compare_tangency_performance.py
```

#### 그래프 생성
```bash
python plot_tangency_comparison.py
```

### 3. 주요 파라미터 설정

[rebalancing_with_realistic_costs.py](rebalancing_with_realistic_costs.py) 파일에서 다음 파라미터를 조정할 수 있습니다:

```python
# 기간 설정
START_DATE = "2025-01-02"
END_DATE = "2026-02-11"

# 리밸런싱 설정
REBALANCING_CALENDAR_DAYS = 63         # 캘린더 주기 (영업일)
THRESHOLD_PERCENTAGE = 0.10            # 임계값 (±10%)

# 제약 조건
SCR_LIMIT_RATIO = 999.0                # MCR 제약 (999.0 = 제약 없음)

# 최적화 파라미터
RISK_AVERSION = 2.5                    # 위험 회피 계수
TAU = 0.025                            # Black-Litterman τ
```

## 📈 출력 파일 설명

### 성과 요약 파일
- `performance_summary_realistic_costs.csv`: 주요 성과 지표 요약
- `tangency_performance_comparison.csv`: 전략별 성과 비교

### 추적 파일
- `portfolio_tracking_realistic_costs.csv`: 일별 포트폴리오 가치 추적
- `tangency_daily_returns.csv`: 일별 로그 수익률

### 거래 내역
- `rebalancing_history_realistic_costs.csv`: 리밸런싱 이력 및 비중 변화
- `transaction_cost_summary_realistic.csv`: 거래비용 요약

### 시각화
- `tangency_comparison_gmp_vs_blscr.png`: 누적 수익률 및 현금 비중 비교 그래프

## 🔬 고급 기능

### LSTM 모델 재학습

```bash
cd LSTM_retrain
python train_lstm_improved.py
```

**주의사항**:
- 현재 LSTM 예측은 고정 Omega 행렬(`lstm_omega_fixed.csv`)을 사용
- `.shift(-21)` 기법으로 인한 look-ahead bias가 있어 백테스팅 전용
- 실시간 트레이딩 시 `rolling_omega.py` 사용 권장

### Rolling Omega (실시간 트레이딩용)

```python
from rolling_omega import RollingOmegaCalculator

calculator = RollingOmegaCalculator(
    predictions_path="predicted_returns_2025_onward.csv",
    actuals_path="gmp_returns.csv",
    lookback_periods=[21, 63, 126],
    min_samples=21
)

omega = calculator.calculate_rolling_omega(current_date)
```

## 📊 자산군 구성

1. **DM Stocks** - 선진국 주식
2. **EM Stocks** - 신흥국 주식
3. **Korea Stocks** - 한국 주식
4. **Global Corp IG** - 글로벌 투자등급 회사채
5. **Global Corp HY** - 글로벌 고수익 회사채
6. **Global Treasury** - 글로벌 국채
7. **Korea Corp** - 한국 회사채

## 🧮 핵심 알고리즘

### Black-Litterman 모델
```
사후 수익률 = [(τΣ)^(-1) + P'Ω^(-1)P]^(-1) [(τΣ)^(-1)Π + P'Ω^(-1)Q]
```

- **Π**: 시장 균형 내재 수익률 (역최적화)
- **P**: View 행렬 (LSTM 예측, MCR 페널티)
- **Q**: View 수익률 (예측값, 페널티값)
- **Ω**: View 불확실성 (예측 오차)
- **τ**: Prior 불확실성 계수

### MCR 페널티
```
한계 MCR = ∂SCR/∂w_i
페널티 뷰 = -sign(한계MCR) × |한계MCR| × 자본비용
```

### 평균-분산 최적화
```
max w'μ - (λ/2)w'Σw
s.t. Σw_i = 1, w_i ≥ 0
```

## 🛠️ 트러블슈팅

### 로그 수익률 vs 단순 수익률
- 모든 계산은 **로그 수익률** 기반
- 누적 수익률: `exp(Σ log_returns) - 1`
- 잘못된 계산: `Π(1 + returns) - 1` ❌

### 리밸런싱이 발생하지 않는 경우
- 임계값이 너무 크게 설정되었는지 확인 (권장: 5~10%)
- 캘린더 주기가 데이터 기간보다 긴지 확인

### LSTM 예측 오류
- `predicted_returns_2025_onward.csv` 날짜 범위 확인
- Omega 행렬이 제대로 로드되는지 확인

## 📚 참고 문헌

- Black, F., & Litterman, R. (1992). Global Portfolio Optimization. *Financial Analysts Journal*
- K-ICS (Korean Insurance Capital Standard) 규제 자료

## 📝 라이센스

이 프로젝트는 연구 및 교육 목적으로 제공됩니다.

## 👥 기여

이슈 및 풀 리퀘스트를 환영합니다.

---

**마지막 업데이트**: 2026-03-18
**백테스팅 기간**: 2025-01-02 ~ 2026-02-11
**최적 설정**: 10% 임계값, MCR 제약 없음
