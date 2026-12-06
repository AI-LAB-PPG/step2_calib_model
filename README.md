Calibration Quality Model (Step 2)
===================================================
PPG 무호흡 감지 모델의 개인 기준(calibration) 구간 품질 판정 모델 개발
-----------------------------
Step 1 의 무호흡 감지 모델은 착용 직후 **약 90초의 정상 호흡 구간(calibration)** 으로 개인 기준(평균·표준편차)을 잡은 뒤 이후 신호를 판단합니다.
그런데 같은 사람이라도 **어떤 calibration 을 쓰느냐에 따라 정확도가 크게 달라집니다.**
이 저장소는 calibration 90초 신호만 보고 *"이 calibration 으로 무호흡 모델이 잘 동작할지(good / bad)"* 를 미리 판정하는 모델을 만들고, 그 효과를 검증하는 코드입니다.

| 단계 | 저장소 | 내용 |
|---|---|---|
| Step 1 | `step1_apnea_model` | PPG 기반 apnea 감지 모델 학습 / 실시간 추론 / 정확도 평가 |
| **Step 2** | `step2_calib_model` (현재) | calibration 품질 판정 모델 (good / bad) |
| Step 3 | `step3_final_model` | Step 2 모델로 학습 데이터 선별 → 최종 모델 학습 및 비교 |

전체 흐름은 아래 8단계입니다.

| # | 코드 | 하는 일 | 주요 출력 |
|---|---|---|---|
| 1 | __*1_cali_sweep_test.py*__ | base 를 하나씩 calibration 으로 써서 무호흡 정확도 측정 | ```calib_sweep_all.csv``` |
| 2 | __*2_cali_label.py*__ | 정확도로 calibration 에 good / bad 라벨 부여 | ```calib_labels.csv```, ```label_summary.json``` |
| 3 | __*3_calib_feature_screen.py*__ | 90초 feature 중 good / bad 를 가르는 feature 선별 | ```calib_features.csv```, ```stats_*.csv``` |
| 4 | __*4_train_calib_classifier.py*__ | 캘브 모델 학습 (로지스틱 회귀, 사람 단위 검증) | ```calib_classifier.joblib``` |
| 5 | __*5_test_sweep.py*__ | 새 데이터에서 후보 calibration(cali, base1~3) 별 정확도 측정 | ```calib_sweep_all.csv``` |
| 6 | __*6_eval_calib_benefit.py*__ | 캘브 모델로 calibration 을 고르면 정확도가 얼마나 좋아지는지 | ```policy_summary.csv```, ```exclusion.csv``` |
| 7 | __*7_calib_model_confusion.py*__ | 캘브 모델 판정 vs 정답 라벨 (혼동행렬, AUC) | ```report.png```, ```metrics.csv``` |


## 1. Calibration Sweep — 정확도 정답 만들기
__*1_cali_sweep_test.py*__ 는 사람마다 잘라 둔 ```base1```, ```base2```, ... 를 **하나씩 calibration 으로 사용**해 원본 연속 녹화 파일 전체를 실시간 스트리밍 추론하고, 나머지 base / apnea 구간으로 정확도를 계산합니다. 결과 한 줄 = *(사람, calibration 1개)* 입니다.

- 정확도는 Step 1 과 같은 평가 함수를 그대로 import 해서 계산합니다 : **beat** / **chunk** / **SOS** (```--eval_modes```)
- calibration 으로 쓴 구간은 평가에서 제외해 *자기 자신을 맞히는* 순환을 막습니다.
- 원본이 ```part1``` / ```part2``` 로 나뉜 경우 손 위치를 바꾼 ```part2``` 는 제외합니다 (```--part_policy part1_only```).
- beat 추출 결과는 calibration 과 무관하므로 파일당 한 번만 계산해 재사용합니다 (```--verify_cache``` 로 원래 방식과 같은지 확인).

```bash
python 1_cali_sweep_test.py --full_data_root <원본 녹화 폴더> --segments_data_root <조각 파일 폴더> --model_path <step1 모델.pt> --outdir 1_cali_sweep
```


## 2. Good / Bad Labeling
__*2_cali_label.py*__ 는 1번 결과의 정확도(```--metric```, 예: ```chunk_bal_acc```)로 calibration 마다 라벨을 붙입니다.

- **절대 기준** : 정확도 분포에 2-성분 *Gaussian Mixture* 를 맞춰 good / bad 경계를 자동으로 정하고, 경계 근처는 ```ambiguous``` 로 남깁니다 (```--threshold_method gmm```, otsu / quantile / fixed 도 가능).
- **상대 기준** : 같은 사람 안에서 가장 좋은 calibration 과의 차이로 판단합니다. *"이 사람은 뭘 써도 안 됨"* 과 *"이 calibration 이 나쁨"* 을 구분하기 위함입니다.
- 두 기준을 ```--label_rule``` (consensus / absolute / relative / either_bad) 로 합쳐 최종 라벨을 만듭니다.
- 라벨 기준값은 ```label_summary.json``` 에 저장되어 이후 테스트(6, 7번)에서 **학습 때와 같은 기준**으로 정답을 만드는 데 쓰입니다.

```bash
python 2_cali_label.py --sweep_csv 1_cali_sweep/calib_sweep_all.csv --metric chunk_bal_acc --label_rule absolute --outdir 2_cali_label
```


## 3. Calibration Feature Screening
__*calib_features.py*__ 는 calibration 90초 신호 하나에서 아래 feature 를 계산하는 공용 모듈입니다. 학습(4번)과 판정(6, 8번)이 **반드시 같은 코드**로 feature 를 만들도록 한 곳에 모았습니다.

- beat 파형 feature 10개 × ```mean``` / ```sd``` / ```cv``` (90초 평균 수준과 90초 동안의 흔들림)
  - 모델 입력 5개 : ```FO_SP_s```, ```Downstroke_vel```, ```HR_bpm```, ```RR_s```, ```QI```
  - 파형 5개 : ```SP_DN_s```, ```Amp_SP```, ```Upstroke_vel```, ```Amp_DP```, ```DN_DP_s```
- 보조 5개 : ```RR_rmssd_ms```, ```rr_jump_ratio```, ```missing_ratio```, ```beat_count_ratio```, ```dp_missing_ratio```

__*3_calib_feature_screen.py*__ 는 35개 feature 각각이 good 과 bad 에서 다른지 확인합니다.
- 차이 크기 : *Cliff's delta* (```-1 ~ +1```)
- 신뢰구간 : 같은 사람의 calibration 여러 개는 독립이 아니므로 **사람 단위 bootstrap** 95% CI
- 같은 사람 안에서도 같은 방향인지(within-person), 사람 고유값의 비중(person_share)도 함께 계산
- 판정 : CI 가 0 을 포함하지 않고 ```|delta| ≥ 0.33``` 이면 **유효**, 일부만 만족하면 **보류**

```bash
python 3_calib_feature_screen.py --labels_csv 2_cali_label/<tag>/calib_labels.csv --label_cols final_label --segments_data_root <조각 파일 폴더> --test_module beat_accuracy_real_test.py --outdir 3_feature_screen
```
<img width="1096" height="1217" alt="image" src="https://github.com/user-attachments/assets/5656ff0f-f994-4983-9fd7-37677373814a" />


## 4. Calibration Classifier
__*4_train_calib_classifier.py*__ 는 선별된 feature 로 good / bad 분류기를 학습합니다.

| 항목 | 내용                                                                                                                            |
|---|-------------------------------------------------------------------------------------------------------------------------------|
| 최종 feature | ```FO_SP_s__mean``` (상승 시간 평균), ```Amp_SP__mean``` (맥파 진폭 평균),```FO_SP_s__cv``` (상승 시간 흔들림), ```SP_DN_s__cv``` (SP→DN 시간 흔들림) |
| 모델 | 결측 중앙값 대체 → 표준화 → **L2 로지스틱 회귀** (```class_weight=balanced```)                                                                |
| 규제 강도 | 학습 데이터 안에서 사람 단위 GroupKFold 로 AUC 최대인 ```C``` 선택                                                                              |
| 검증 | **Leave-One-Person-Out** — 한 사람의 calibration 전부를 빼고 학습 → 그 사람으로 테스트                                                           |
| 비교 모델 | majority (전부 bad), single (feature 1개), score2 (모양 점수 + 흔들림 점수)                                                               |
| threshold | ```balanced``` (balanced acc 최대, 기본) / ```catch_bad``` / ```trust_good``` / 직접 지정                                             |

최종 모델은 전체 데이터로 다시 학습해 ```calib_classifier.joblib``` 에 저장되며, feature 목록 · threshold · 최소 beat 수 · 학습 데이터 범위 · 학습에 쓴 feature 계산 모듈 경로가 함께 들어 있습니다.

```bash
python 4_train_calib_classifier.py --labels_csv 2_cali_label/<tag>/calib_labels.csv --label_col final_label --features_csv 3_feature_screen/calib_features.csv --features FO_SP_s__mean FO_SP_s__cv SP_DN_s__cv --test_module beat_accuracy_real_test.py --outdir 4_calib_classifier
```
<img width="784" height="728" alt="image" src="https://github.com/user-attachments/assets/bf125fa8-efb6-4bd5-9246-10a4a5d820f7" />


## 5 ~ 7. 새 데이터에서 효과 검증
- __*5_test_sweep.py*__ : 학습에 쓰지 않은 새 데이터에서 후보 calibration ```cali```, ```base1```, ```base2```, ```base3``` 각각으로 무호흡 정확도를 계산합니다. ```cali``` 는 GT 구간이 아니므로 원본 파일 안에서 raw 값 일치로 위치를 직접 찾습니다.
- __*6_eval_calib_benefit.py*__ : 캘브 모델로 calibration 을 고르는 여러 정책을 비교합니다.
  - ```cali_fixed``` (항상 cali, 기존 방식) / ```gate_keep``` (bad 면 다음 base 로 재측정) / ```gate_margin``` / ```model_best``` / ```oracle``` (실제 최고, 가능한 최대치)
  - cali 가 없는 사람은 ```base1``` 을 cali 로 간주합니다 (```--cali_fallback```).
  - bad 판정 세션을 평가에서 **아예 빼면** 정확도가 얼마나 오르는지(exclusion), 같은 수를 무작위 / 자세별 무작위로 뺀 경우와 비교해 판단합니다.
- __*7_calib_model_confusion.py*__ : 학습 때와 같은 라벨 기준(```label_summary.json```)으로 정답을 만들고 캘브 모델 판정과 비교해 혼동행렬, balanced acc, AUC 를 사람 단위 95% CI 와 함께 계산합니다. 자세별 / 후보별로도 나눠 봅니다.

```bash
python 5_test_sweep.py --full_data_root <새 원본 녹화 폴더> --segments_data_root <조각 파일 폴더> --model_path <step1 모델.pt> --outdir 5_test_sweep
python 6_eval_calib_benefit.py --sweep_dir 5_test_sweep --model 4_calib_classifier/calib_classifier.joblib --segments_data_root <조각 파일 폴더> --train_label_summary 2_cali_label/<tag>/label_summary.json --test_module beat_accuracy_real_test.py --outdir 6_eval
python 7_calib_model_confusion.py --test_candidates 6_eval/candidates.csv --label_summary 2_cali_label/<tag>/label_summary.json --train_cv 4_calib_classifier/cv_predictions.csv --model 4_calib_classifier/calib_classifier.joblib --outdir 7_confusion
```
<img width="813" height="352" alt="image" src="https://github.com/user-attachments/assets/43792c93-be9a-456f-a479-cec907abd2ef" />


## 설치
```bash
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux : source .venv/bin/activate
pip install -r requirements.txt
```
- 모든 코드는 같은 폴더의 __*calib_features.py*__, __*beat_accuracy_real_test.py*__, __*chunk_accuracy_real_test.py*__, __*sos_segment_accuracy_real_test.py*__ 를 import 합니다. 폴더 구조를 그대로 두고 실행하세요.
- ```--test_module``` (feature 계산 모듈)에는 Step 1 의 ```test_code.py``` 또는 이 저장소의 ```beat_accuracy_real_test.py``` 를 쓸 수 있습니다. **학습(4번)과 판정(6, 8번)에 같은 모듈**을 써야 합니다.
- ```--model_path``` 에는 Step 1 에서 학습한 무호흡 모델(```.pt```)을 넣습니다.


## File Directory Summarize
### Pipeline
- __*1_cali_sweep_test.py*__ : base 별 calibration sweep → 무호흡 정확도 (beat / chunk / SOS)
- __*2_cali_label.py*__ : 정확도 → good / bad / ambiguous 라벨 (GMM 절대 기준 + 사람 내 상대 기준)
- __*3_calib_feature_screen.py*__ : 90초 feature 35개의 good / bad 차이 (Cliff's delta, 사람 bootstrap CI)
- __*4_train_calib_classifier.py*__ : 로지스틱 회귀 캘브 모델 학습 + LOPO 검증 → ```calib_classifier.joblib```
- __*5_test_sweep.py*__ : 새 데이터에서 후보 calibration(cali, base1~3) 별 정확도
- __*6_eval_calib_benefit.py*__ : 정책 비교 / 판정 보류 / 같은 사람 안 순위 / bad 제외 효과
- __*7_calib_model_confusion.py*__ : 캘브 모델 판정 vs 정답 라벨 리포트

### Modules
- __*calib_features.py*__ : calibration 90초 → feature 계산 (학습 / 판정 공용)
- __*beat_accuracy_real_test.py*__ : 실시간 추론 + beat 단위 평가 (Step 1 과 동일)
- __*chunk_accuracy_real_test.py*__ : chunk(12 s) 단위 평가 (Step 1 과 동일)
- __*sos_segment_accuracy_real_test.py*__ : 구간 단위 SOS 평가 — apnea 청크가 3개 연속이면 SOS, 숨참기 구간마다 SOS 가 울렸는지(TP / FN), 정상 구간에서 오경보가 있었는지(FP / TN)

### Data (입력 폴더 구조)
```
<segments_data_root>/            # 잘라 둔 조각 파일
  <MMDD_이니셜_자세>/             # 자세 : l = 누움, s = 서있음
    raw/
      cali.csv                   # (있는 경우)
      base1.csv  apnea1.csv
      base2.csv  apnea2.csv ...

<full_data_root> / <test_root>/  # 원본 연속 녹화
  <MMDD_이니셜_자세>/
    *_ppg_green.csv              # 또는 *_ppg_green_part1.csv / _part2.csv (part1 만 사용)
```
