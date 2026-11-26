# SCV

반도체 공정 센서 데이터로 공정 품질 지수(y)를 예측하는 회귀 프로젝트.

## 데이터

하이닉스 공정 프로젝트에서 제공된 데이터. 원본 파일은 레포에 포함하지 않음.

| 파일 | 내용 |
| --- | --- |
| train_sensor.csv | 학습용 센서 로그 (module_name, key_val, step_id, param_alias, mean_val, end_time) |
| train_quality.csv | 학습용 품질 측정값 (key_val, msure_val → y) |
| predict_sensor.csv | 평가용 센서 로그 |

- key_val 기준으로 pivot하면 학습 데이터 611건, 센서 변수 665개 (95개 센서 × 7개 스텝: 04, 06, 12, 13, 17, 18, 20) + 스텝별 end_time 7개
- 모듈(module_name) 47종, `EQ{n}_PM{n}` 형식
- 타깃 y는 평균 1263.41, 분산 67.16으로 정규분포에 가까움

## 방법

| 파일 | 내용 |
| --- | --- |
| `1. preprocessing+modeling.ipynb` | EDA → 전처리 → Ridge / RandomForest / CatBoost 학습 → 앙상블 평가 |
| `2. optuna.ipynb` | CatBoost, RandomForest 하이퍼파라미터 Optuna 탐색 (50 trials) |
| `3. automl.ipynb` | PyCaret으로 모델 비교, 튜닝, 블렌딩 |

### 전처리 (노트북 1)

1. 파생 변수 생성
   - `module_name_eq`: 모듈명에서 EQ 식별자만 추출한 범주형 변수
   - `gen_tmdiff_*`: 전체 및 스텝 간 공정 소요시간(초) 21개
   - `gen_{sensor}_std`, `gen_{sensor}_mean`: 센서별 7개 스텝을 집약한 표준편차/평균
   - `gen_std_{param}`: 파라미터 그룹별 표준편차
2. 왜도 상위 100개 변수에 제곱/제곱근 변환
3. 산점도에서 구간성이 보인 변수(efem_para2, epd_para4, gas_para10, gas_para19, hv_para3)를 구간화 후 원-핫 인코딩
4. IQR 기준 clipping, 분산 0인 변수 218개 제거
5. VIF > 10인 센서 변수를 PCA(2) 성분으로 치환
6. SelectKBest(mutual_info_regression, k=100)로 수치형 변수 선택 → 최종 입력 265개
7. 학습 데이터를 8:2로 분할 후, 학습 셋을 y 구간(A/B/C)으로 RandomOverSampler 증강(1,446건), 타깃은 log1p 변환, StandardScaler 적용

### 모델

- Ridge: GridSearchCV(alpha 1e-2 ~ 1e1)
- RandomForest: GridSearchCV(max_features 5/6, n_estimators 120/200)
- CatBoost: iterations=100
- 앙상블: 예측값 단순 평균. 최종 모델은 Ridge를 제외한 RF + CatBoost 평균

평가 지표는 RMSE (원 스케일로 expm1 복원 후 계산).

## 결과

### 노트북 1 (검증 셋, 증강 데이터 분할)

| 모델 | Train RMSE | Valid RMSE |
| --- | --- | --- |
| Ridge | 4.5861 | 6.1884 |
| RandomForest | 1.7833 | 4.1862 |
| CatBoost | 1.0767 | 4.7014 |
| Ensemble (3모델 평균) | 2.1926 | 4.4397 |

홀드아웃 테스트 셋(123건) RMSE, RF + CatBoost 앙상블: **7.1611**

### 노트북 3 (PyCaret, 동일 테스트 셋)

| 모델 | Test RMSE |
| --- | --- |
| 상위 3개 모델 블렌딩 | 7.2167 |
| CatBoost (tune_model, n_iter 20/30) | 7.0444 |
| ExtraTrees (tuned) | 7.2125 |
| RandomForest (tuned) | 7.3723 |
| ExtraTrees + RandomForest 블렌딩 | 7.1670 |

노트북 2 (Optuna)는 실행 출력이 저장되어 있지 않아 결과 수치 기록 없음.

## 실행 방법

노트북 상단의 `path`를 데이터 디렉토리로 바꾼 뒤 `1 → 2 → 3` 순으로 실행. 2, 3번 노트북은 1번에서 만든 `x_train`, `x_test`, `y_test`, `os_df` 변수를 그대로 사용한다.

주요 의존성: pandas, scikit-learn, imbalanced-learn, catboost, optuna, pycaret, statsmodels, seaborn
