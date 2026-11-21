# Qwen 확장 실험: 2026-11-06

## 사전 확정한 설계

목표는 고정된 실제 음악 분석 예측으로부터 근거에 맞는 주장·보류·설명을 생성하는지 평가하는 것이다. 사람의 음악 유사성 판단 정확도와 한국어 설명의 모든 의미적 정확도는 별도 검수가 필요하다. 이번 자료는 전부 자동 생성이며 사람 정답으로 취급하지 않는다.

원본 모델은 Qwen3.5-0.8B, 음악 분석기는 기존 MERT-v1-95M과 네 요소 헤드다. 크기 축소·양자화를 하지 않는다. 음악 모델은 고정한다. SongFormer는 이번 고정 근거 생성에서 다시 실행하지 않으며 구조 정보의 누락을 표시한다. 기존 음악 헤드는 합성 자료로 소규모 학습한 체크포인트이므로 이 실험으로 음악 분석기의 정확도가 검증되지는 않는다.

| 항목 | 사전 설정 |
| --- | --- |
| 새 합성 원곡 | 48개, 기존 학습과 다른 ID `synth_1000`부터 사용 |
| source group | 두 원곡씩 24개, 그룹 사이의 교차 쌍 없음 |
| 분할 | train 12 / validation 4 / test 8 그룹; 원곡 24 / 8 / 16개 |
| 실제 예측 자료 | 240개 원음 쌍 × 근거 개입 7종 = 1,680행 |
| train / validation / test 자료 | 840 / 280 / 560행 |
| 주 평가 | test 각 그룹에서 사전 지정한 종류 하나씩, 8개 원음 쌍 × 7개 view = 56행 |
| test 종류 | 삽입 2, 같은 코드·다른 선율 2, 다른 원곡 1, 템포 1, 악기 1, 조옮김 1 |
| 학습 | LoRA rank 16, seed 42/43/44, 각각 최적화 96 step |
| 샘플링 | seed별 shuffle, epoch 안에서 비복원 추출; 재개 시 같은 순서 |
| validation | 48/96 step에서 고정 seed로 고른 같은 14행의 출력 손실 모니터링 |
| 체크포인트 | 사전 확정한 마지막 96 step; test를 보고 선택·수정하지 않음 |
| 디코딩 | greedy, non-thinking, JSON 제약, 최대 640 출력 token, 주장 4개, 재시도 0 |
| 비교 | A 기존 프로토콜, B 새 근거·고정 Qwen, C B와 같은 입력·디코딩의 LoRA |
| 추가 비교 | 판단 라벨 마스킹 C(seed 42), soft token 16개 D(seed 42) |

주 C는 임시 규칙 판단을 명시적으로 학습하는 자동 정책 실험이다. 마스킹 C는 임시 판단을 감독하지 않고 가용성으로 정의된 보류 판단만 감독한다. 임시 판단을 사람 판단 정답으로 승격하지 않는다. D는 C(seed 42)와 같은 데이터·seed·step을 사용하고 연결층을 추가한다.

자동 train 초안은 `review` 600행, `insufficient_evidence` 240행이다. `high_similarity`와 `low_similarity`의 감독 정답은 없으므로 네 판단 클래스의 분별 성능을 학습·평가하는 실험으로 볼 수 없다. 현재 초안 생성기의 보수적 정책을 얼마나 안정적으로 따르는지가 주 평가 범위다.

96 step은 각 모델이 train 840행 중 96행을 사용하는 사전 계산 예산이다. 전체 자료를 여러 epoch 반복한 수렴 실험은 아니다. seed 42/43은 원곡 24개 모두, seed 44는 23개의 사례를 사용하며 세 seed 모두 train 12개 그룹을 포함한다. 마스킹 비교에서는 **미확정 판단과 해당 불완전 정답의 EOS 손실을 제거**한다. teacher forcing의 판단 값과 초안 설명을 통한 간접 신호까지 제거한 인과 실험은 아니다. 감독 토큰 집합이 달라 두 조건의 validation 손실 값을 그대로 품질 순위로 비교하지 않는다.

7종 view는 원본, A/B 교환, 근거 순서 변경, 단일 핵심 근거, 그 근거 제거, 무관한 근거 추가, 음악 정보 누락이다. 후보를 하나 선택하므로 순서 교환은 자명할 수 있고 단일 핵심 근거가 원본과 같을 수 있다. 56행을 독립된 56곡으로 해석하지 않는다. 필요 근거 제거는 대체 근거를 없앤 조건에서 검사한다.

핵심 지표는 자동 주장 계약 통과율, 인용·지원 범위 오류, 검사 가능한 모순, 개입 반응, 보류, 토큰·시간이다. 자연어의 의미적 충실도와 사람 판단 정확도는 정답 부재로 `null`이다. 그룹 단위 bootstrap은 8개 그룹의 탐색적 불확실성 요약이며 연구적 일반화의 증거로 확대하지 않는다. A와 B는 출력 계약도 달라 직접적인 입력 효과로 해석하지 않는다.

## 재현 명령

2026-11-17부터 음악 체크포인트는 코드 어휘 v2를 쓴다. 이 문서의 `checkpoints/gpu/mert95_smoke.pt`(v1)로 재현할 때는 명령 앞에 `MUSIC_XAI_ALLOW_LEGACY_CHORDS=1`을 붙인다. 이 기록의 `chord_quality` 정수는 v1 번호(4 = N)다. [데이터 전략 7절](DATA_STRATEGY.md) 참고.

저장소 루트에서 기존 README대로 모델과 세 Python 환경을 먼저 준비한다. 같은 경로의 기존 실험은 덮어쓰지 않는다. 스크립트의 GPU lane은 0,1,3,4,5,6,7,8이며 다른 작업이 쓰는 GPU 2와 9는 사용하지 않았다. 다른 서버에서는 `run_qwen_experiment.py`의 장치 배정을 먼저 조정한다.

```bash
.venv/bin/python scripts/prepare_qwen_experiment_audio.py \
  --out data/qwen_experiment_20261106/audio
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/qwen_dataset.py prepare \
  --manifest data/qwen_experiment_20261106/audio/manifest.json \
  --backend ours --checkpoint checkpoints/gpu/mert95_smoke.pt --device cuda \
  --max-per-split 0 --evidence-limit 1 --time-bins 3 --supervise-rule-verdict \
  --out data/qwen_experiment_20261106/predictions
.venv/bin/python scripts/run_qwen_experiment.py init
OMP_NUM_THREADS=2 .venv/bin/python scripts/run_qwen_experiment.py run
.venv/bin/python scripts/run_qwen_experiment.py summarize
.venv/bin/python scripts/export_qwen_experiment_tables.py
```

`configs/qwen/experiment_20261106.json`이 사전 설정이다. `init`은 데이터와 개별 학습 설정, test 사례, SHA를 동결한다. `run`은 단계별 로그·진행 중 응답을 보존한다. 완료된 명령은 같은 기록이 있을 때 건너뛴다. `summarize`는 실제 사례별 prompt·근거·디코딩·구현 hash가 맞는지 확인한 후 조건을 비교한다.

추가 점검은 다음 명령으로 자료를 만든다. 반사실적 입력은 별도 파일에만 저장한다. 모델이나 주 평가 자료에 피드백하지 않는다.

```bash
.venv/bin/python scripts/inspect_qwen_experiment_evidence.py
.venv/bin/python scripts/prepare_qwen_counterfactuals.py
CUDA_VISIBLE_DEVICES=6 .venv/bin/python scripts/evaluate_qwen.py \
  --dataset data/qwen_experiment_20261106/counterfactuals.jsonl \
  --conditions B --config data/qwen_experiment_20261106/inference.json \
  --device cuda --out results/qwen_experiment_20261106/counterfactual_B.json
CUDA_VISIBLE_DEVICES=6 .venv/bin/python scripts/evaluate_qwen.py \
  --dataset data/qwen_experiment_20261106/counterfactuals.jsonl \
  --conditions C --adapter checkpoints/qwen/experiment_20261106/seed_42 \
  --config data/qwen_experiment_20261106/inference.json \
  --device cuda --out results/qwen_experiment_20261106/counterfactual_C.json
```

보조 8행은 요소 하나의 점수 누락 4종, 음정 점수만 낮춤, 모든 원시 점수를 낮춤, 근거 ID 변경, 같은 구조 맥락 주입이다. 점수·구조 개입은 실제 음원 또는 분석기의 재측정이 아니다. 원본 예측과 개입 출처를 보존하며 실제 음악 정답으로 쓰지 않는다. `counterfactual_*.json`은 주 평가와 분리해 읽어야 한다.

추가 seed 재현에는 위 C 명령의 adapter를 `seed_43`, `seed_44`로 바꾸고 출력 파일을 각각 `counterfactual_C43.json`, `counterfactual_C44.json`으로 지정한다. CSV exporter는 네 보조 검사 파일을 모두 읽는다.

산출물은 `data/qwen_experiment_20261106`, `checkpoints/qwen/experiment_20261106`, `results/qwen_experiment_20261106`이며 Git에서 제외한다. `frozen_plan.json`, `stages/*.json`, `logs/*.log`, `*.progress.jsonl`에서 진행 상황과 실패를 확인할 수 있다. 원음·기존 체크포인트는 덮어쓰지 않는다.

## 실행 결과

2026-11-06: 새 원음 생성, 240개 실제 분석 보고서, 1,680행의 자료 준비와 분할 검사를 완료했다. 아래는 실제 실행한 최적화·저장·새 프로세스 추론의 측정값이다. 주 평가에서 사용한 원곡은 test 16개 중 11개이며 source group은 8개다.

| 학습 조건 | step | 첫 / 마지막 학습 손실 | 96 step validation 손실 | 실행 시간 |
| --- | --- | --- | --- | --- |
| C seed 42 | 96 | 0.526788 / 0.000390 | 0.000417 | 1,012.098초 |
| C seed 43 | 96 | 0.506622 / 0.000683 | 0.000414 | 941.940초 |
| C seed 44 | 96 | 0.524777 / 0.000357 | 0.000420 | 1,031.923초 |
| 판단 마스킹 seed 42 | 96 | 0.534069 / 0.000402 | 0.000428 | 1,009.913초 |
| D soft token seed 42 | 96 | 0.520017 / 0.000375 | 0.000399 | 1,007.313초 |

총 **480 step**을 최적화했다. 각각 LoRA 3,588,096개 파라미터, 96개 텐서의 변경을 확인했다. D의 연결층은 추가 166,284개 파라미터다. 음악 특징이 있는 학습 71 step에서 모두 연결층 gradient가 양수였고, 근거 제거·전체 누락 25 step에서는 0이었다. 각 seed의 첫/마지막 학습 사례가 다르므로 개별 손실 한 쌍을 같은 사례의 개선량으로 해석하지 않는다.

| 주 평가 조건 | 응답 계약 통과 / 56 | 근거 제거 후 적절한 보류 / 8 |
| --- | --- | --- |
| A 기존 요약·기존 출력 | 56 | 0 |
| B 새 근거·고정 Qwen | 8 | 0 |
| C LoRA seed 42 | 56 | 8 |
| C LoRA seed 43 | 56 | 8 |
| C LoRA seed 44 | 56 | 8 |
| 판단 마스킹 seed 42 | 56 | 8 |
| D soft token seed 42 | 56 | 8 |

A는 주장 목록이 없는 기존 형식·ID 계약이다. B/C/D의 주장 검사와 같은 난도의 성공률이 아니다. 세 C의 주 평가 통과율 평균은 1.0, seed 간 표본 표준편차는 0이다. 같은 8개 그룹의 반복 실험이며 독립 원곡 168개를 평가한 결과가 아니다. 원본과 같은 단일 핵심 근거 및 자명한 순서 교환도 포함되므로 view 수를 독립 표본 수로 해석하지 않는다.

주요 C 조건은 자동 주장 검사 통과율 1.0, 검사 가능한 모순 응답률 0이었다. 필수 근거 제거에서 8/8 보류했다. 사람 의미 검수와 사람 판단 정답은 0건으로 해당 정확도·macro-F1은 `null`이다. 재시도는 0회, 비교용 규칙 fallback은 실행하지 않았다.

새 마스킹 조건도 56/56을 통과했다. 이전 16 step 실험과는 데이터·학습 예산·하이퍼파라미터가 함께 달라, 이 결과로 과거 보류 편향의 원인을 하나로 특정하지 않는다.

자동 train 정답의 predicate는 `score_high` 1,800개, `uncalibrated_score` 600개, `information_missing` 480개에 집중됐다. test 원음 8쌍 중 4쌍에는 시간순 요약의 불일치가 보이지만 주요 C 모델의 구조화된 출력에서는 그 불일치 주장을 선택하지 않았다. 이는 입력의 시간순 정보를 전혀 읽지 않았다는 증명은 아니며, 출력에서 관찰한 주장 선택의 한계다.

동결된 음악 분석 예측의 별도 검사에서 test 변형 쌍 72개를 집계했다. 같은 코드·다른 선율인 16개 쌍 모두 음정 진행 점수가 미보정 기준 0.8 이상이었다(오탐률 1.0). `upstream_analyzer.json`에 요소별 AUC·오탐을 기록했다. 이 오류는 이번 실험에서 고정한 음악 분석기에서 발생하며, Qwen의 출력 형식 개선으로 해결됐다고 주장할 수 없다.

보조 반사실적 8행은 B **0/8**, C(seed 42) **8/8** 자동 검증을 통과했다. C는 누락 요소의 지지 주장을 제외하고, 낮춘 점수에 대해 `score_low`/`limits`로 바꾸었다. 모든 점수를 낮춘 사례에서는 낮은 점수 주장 세 개와 미보정 제약을 선택했다. 같은 구조 맥락을 주입한 경우에도 그것을 내용 유사성의 지지 주장으로 사용하지 않았다.

주 비교를 마친 뒤 같은 보조 입력을 다른 두 seed로 재현했다. seed 43과 44는 각각 **7/8**이었다. seed 43은 음정 요소를 누락했는데도 음정 요소의 지지/제약을 인용하면서 문장에는 리듬을 썼다. seed 44는 반주·베이스를 누락한 조건에서 불확실성 제약 주장을 빠뜨렸다. 모두 검증 실패로 기록했으며 수정 응답이나 규칙 출력을 성공으로 대신 세지 않았다. 이 추가 검사는 탐색적 재현이며 학습·모델 선택에 사용하지 않았다.

다만 모든 점수가 낮은 사례의 한국어 설명에는 “점수 저하나 보정이 부족해 종합 판단을 보류합니다”라는 모호한 표현이 남았다. 이는 모델 출력의 질적 관찰이며 사람 의미 검수 점수에 포함하지 않는다. 자동 주장 계약 통과를 자연어 품질 개선의 완료로 볼 수 없다는 사례다.

실험 중 `lm-format-enforcer==0.11.3`의 `maxItems: 0` 제약이 첫 배열 요소를 막지 못하는 경우도 재현했다. 정수 배열 schema에서 `[]`와 함께 `[1]`도 허용됐으며 `[1,2]`는 거부됐다. 실제 B의 빈 근거 응답에서도 `unused`라는 가짜 근거를 인용하는 주장이 나왔다. 후단의 독립 주장 검증기가 이를 실패로 처리했으며 성공으로 집계하지 않았다. `decoder_zero_array_reproduction.json`에 재현을 저장했다. 비교 중인 디코더는 바꾸지 않았고, 이 의존성 문제는 별도 수정·실행 검증 대상으로 남긴다.

### Soft token과 시간·산출물

C/D는 같은 base·seed·96 step·공통 학습 입력과 정답·source group을 사용했으며 모든 통제 항목이 일치했다. D의 prefix 제거 8건·A/B 교환 8건 모두 응답이 유효했고 판단·설명이 원본과 같았다. 주 과제에서도 C보다 나은 결과를 보이지 않아 이 자료에서 soft token의 추가 기여를 확인하지 못했다. 이를 잠재 특징이 영원히 불필요하거나 전혀 사용되지 않았다는 증명으로 해석하지 않는다.

같은 B/C text 입력은 평균 5,000.6 token이다. 평균 생성 시간은 B 38.665초, C seed 42/43/44는 21.660/22.835/22.205초, 마스킹 22.799초, D 22.254초였다. C의 평균 출력은 208.6 token이다. D의 prefix 16개는 text token과 별도다. 서로 다른 GPU·동시 작업·출력 길이의 영향을 포함한 측정이며 처리량이나 순수 학습 효과의 정밀 속도 벤치마크가 아니다. 모델 로드·캐시·입력 처리 시간은 원본 JSON에 분리했다.

최종 생성 응답은 주 비교와 prefix 개입 **408개**, 반사실적 보조·추가 재현 **32개**, 합계 **440개**다. `summary.json`, `metrics.csv`, `metrics_by_case_type.csv`, `training_curves.csv`, `validation.csv`, `counterfactuals.csv`, `temporal_information_use.csv`와 원본 응답·미검수 의미 평가 양식을 보존했다. 그룹 bootstrap의 탐색적 구간은 seed 42에서 B 대비 계약 통과율 차이 `[0.857143, 0.857143]`였다. 모든 그룹에서 같은 종류의 실패가 반복되어 좁아진 값이며, 실제 음악·사람 판단의 일반화 불확실성이 작다는 뜻은 아니다.

회귀 검사 **34개 통과, 선택 의존성 9개 건너뜀**, Python 컴파일과 Git 공백 검사를 확인했다. 외부 코드를 새로 복사하지 않았으며 추가한 실험 생성·샘플링·평가 orchestration·CSV 코드는 자체 구현이다. 모델·분석·자료·반사실적 입력·로그·어댑터는 Git 제외이며 기존 원음과 체크포인트는 보존했다.

`final_audit.json`에서 20개 단계의 정상 종료, 384개 주장 응답의 독립 재검증, 280개 B/어댑터 사례의 입력·디코딩 통제, 원본 예측 보고서 240개의 SHA, 학습·분할·구현 SHA를 확인했다. 작업이 끝난 뒤 사용한 GPU의 메모리가 반환된 것도 확인했다.

새 C 어댑터를 기존 두 WAV CLI에 적용하는 설정은 `results/qwen_experiment_20261106/inference_seed_42.json`이다. `evidence_limit=1`, `time_bins=3`, 이번 실험과 같은 디코딩을 포함한다. seed 43/44 설정도 함께 저장했다. 기본 CLI와 기본 고정 Qwen 경로는 그대로다.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m src compare song_a.wav song_b.wav \
  --backend ours --checkpoint checkpoints/gpu/mert95_smoke.pt --judge qwen \
  --qwen-python .venv-qwen/bin/python \
  --qwen-config results/qwen_experiment_20261106/inference_seed_42.json \
  --device cuda --out results/qwen_experiment_20261106/new_pair.json
```

추가로 필요한 것은 네 판단 클래스와 실제 음악의 사람 판단, 시간순 일치·불일치·불확실성에 대한 다양한 주장·한국어 설명의 검수 자료다. 현재 자동 초안을 반복 학습한 결과를 검수 데이터 본 학습·설명 의미 평가·음악 분별 성능 검증의 완료로 보고하지 않는다.
