# 전곡 근거와 종합 판단: 구현 및 실행 기록

2026-11-09 실행, 2026-11-13 저장 응답 재검토. 기존 임계값 문장 출력과 구분하는 선택 경로다.

## 구현

- 비교기의 모든 창 쌍에서 전곡 통계를 먼저 계산한다. 대표 후보를 줄여도 이 통계는 유지된다.
- 중복 구간의 합집합으로 분석 범위·후보 범위를 계산한다. 검색 범위를 실제 음악 유사성의 범위로 간주하지 않는다.
- 긴 대응, 반대 근거, 점수와 위치의 다양성을 함께 고려해 세부 후보를 선택한다. 원래 구간·시각·전체 예측은 보고서에 보존한다.
- 상대 음정의 상승·하강 방향을 별도로 비교한다. 겹치는 창과 같은 패턴의 반복을 독립적인 음악 아이디어로 세지 않는다. 패턴 개수는 예측 프록시의 근사치다.
- train 원곡만 사용하는 참조 패턴 bank를 만들고, 알려진 query 원곡 ID는 빈도에서 제외한다. 이 작은 프록시 bank의 반복 빈도로 일반적인 흔함·독창성을 주장하지 않는다.
- 출력은 claims, reasoning, verdict, explanation이다. reasoning에는 지지·반대·제약 주장의 ID, 결론의 범위, 근거를 비교한 설명이 들어간다. 설명은 두 문장으로 제한하지 않는다.
- 자동 평가는 근거 결합, 반대 근거 회수, 중요 근거의 휴리스틱 누락, 범위 과장과 언어 준수를 측정한다. 논리적 타당성·음악적 중요도·설득력·번역 충실도는 사람 평가 항목으로 분리한다.
- 기존 CLI/체크포인트 경로를 유지하고 whole_song/song_reasoning 설정에서만 새 경로를 사용한다.

## 자료와 학습

기존 합성 manifest의 24개 source group에서 한 사례씩 선택해 실제 WAV를 다시 분석했다. 사용된 원곡은 32개이며 train/validation/test 그룹은 12/4/8개다. 원본과 정보 제거 view에 세 언어 조건을 적용해 144행(train 72 / validation 24 / test 48)을 만들었다. SongFormer는 삽입 사례의 양쪽 전체 음원 8건에서 실제 실행했고, 나머지 40개 곡 view에서는 구조 정보의 누락을 표시했다. 참조 bank는 train 원곡 24개로 구성했다.

학습 초안은 관측한 사실과 반대 근거를 연결하는 자동 제안이다. 사람 검수는 0건이며, 원본 사례의 음악적 판단 라벨은 직접 감독하지 않는다. 정보가 제거된 사례의 보류만 가용성 정의에 따라 감독한다. 사람이 검수한 본 학습은 별도 human_approved 필터를 사용한다.

Qwen3.5-0.8B와 Qwen3.5-4B를 같은 자료·seed·32 step으로 실제 LoRA 학습·저장하고 새 프로세스에서 읽었다. 음악 분석기는 고정 MERT-v1-95M 및 기존 소규모 학습 헤드다. 모델을 축소하지 않았으며 4B는 공식 리비전 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a다. 판단 근거가 된 음악 예측 자체의 정확도는 여전히 미검증이다.

## 언어와 결과 해석

세 조건은 한국어 지시·논거/한국어 설명(ko_ko), 영어 지시·논거/한국어 설명(en_ko), 영어 입력·출력(en_en)이다. JSON 필드와 음악 사실은 같고 자연어 표현만 달라진다. 모델의 숨겨진 사고 언어를 통제했다는 의미는 아니다.

원래 실행에서는 두 모델 모두 엄격한 자동 기준을 통과하지 못했다. 따라서 원래 실행기는 새 모델을 채택하지 않고 기존 0.8B로 test를 실행했다. 이후 검증기에 의미 오류가 발견됐다. 부분적인 지지 근거가 있어도 전곡 판단은 자료·분석 품질의 한계로 보류할 수 있는데, 기존 검증기는 이를 무조건 모순으로 거부했다.

2026-11-13 이 규칙을 수정했다. 보류를 정당화하는 제약 근거를 명시적으로 인용하고 전곡 결론의 범위를 미확정으로 둔 경우 허용한다. 지지 근거를 무시하고 이유 없이 보류하는 응답은 계속 거부한다. 원래 로그와 응답은 덮어쓰지 않았으며 새 추론 없이 재검증만 했다.

| 저장된 validation 응답 | ko_ko | en_ko | en_en | 반대 근거 회수 |
| --- | --- | --- | --- | --- |
| 0.8B, 수정 후 자동 계약 | 2/3 | 1/3 | 2/3 | 각 조건 0.5 |
| 4B, 수정 후 자동 계약 | 2/3 | 3/3 | 3/3 | 각 조건 1.0 |

0.8B의 저장된 test 응답은 수정 후 각각 7/9, 5/9, 7/9였다. 4B의 held-out test는 이 실행에서 생성하지 않았다. 이 사후 재검증으로 test를 다시 모델 선택에 사용하거나 이전 선택 결과를 새 결과로 바꾸지 않는다. 작은 자동 자료에서의 계약 검사이며 영어 우위의 통계적 유의성이나 사람의 음악적 판단 정확도를 입증하지 않는다.

4B는 더 많은 반대 근거를 정확하게 인용했지만 자연어에는 일반적인 제약 문장의 반복과 현재 근거에 맞지 않는 일반론이 남는다. 자동 계약 통과가 사람이 납득할 논증 품질을 보증하지 않는다. 실제 사람 검수 항목은 모두 미측정이다.

## 실행 명령

2026-11-17부터 음악 체크포인트는 코드 어휘 v2를 쓴다. 이 문서의 `checkpoints/gpu/mert95_smoke.pt`(v1)로 재현할 때는 명령 앞에 `MUSIC_XAI_ALLOW_LEGACY_CHORDS=1`을 붙인다. 이 기록의 `chord_quality` 정수는 v1 번호(4 = N)다. [데이터 전략 7절](DATA_STRATEGY.md) 참고.

저장소 루트에서 기존 세 환경과 공개 모델을 준비한 뒤 사용한다.

    python scripts/prepare_models.py qwen qwen4b
    .venv/bin/python scripts/prepare_song_reasoning.py --manifest data/qwen_experiment_20261106/audio/manifest.json --checkpoint checkpoints/gpu/mert95_smoke.pt --out data/song_reasoning_new --device cuda --songformer-python .venv-songformer/bin/python
    .venv-qwen/bin/python scripts/train_qwen.py --dataset data/song_reasoning_new/dataset.jsonl --config configs/qwen/song_lora_pilot.json --out checkpoints/qwen/song_reasoning_new --device cuda
    .venv/bin/python scripts/evaluate_song_reasoning.py --dataset data/song_reasoning_new/dataset.jsonl --config configs/qwen/song_reasoning.json --adapter checkpoints/qwen/song_reasoning_new --language en_en --out results/song_reasoning_new/en_en.json --device cuda

같은 근거의 다른 언어 조건은 --language ko_ko / en_ko 로 실행한다.

기존 두 WAV 경로는 다음처럼 새 설정을 명시한다. 어댑터 사용 시 설정 파일의 adapter에 해당 체크포인트 경로를 넣는다. 현재 출력 계약에 맞게 학습한 어댑터를 사용해야 한다.

    .venv/bin/python -m src compare song_a.wav song_b.wav --backend ours --checkpoint checkpoints/gpu/mert95_smoke.pt --qwen-config configs/qwen/song_reasoning.json --judge qwen --qwen-python .venv-qwen/bin/python --device cuda --out results/whole_song.json

새 코퍼스의 학습 초안과 실제 생성 응답을 구분해 검수할 수 있다.

    .venv/bin/python scripts/song_reasoning_review.py export --dataset data/song_reasoning_new/dataset.jsonl --out data/song_reasoning_new/review.jsonl
    .venv/bin/python scripts/song_reasoning_review.py apply --dataset data/song_reasoning_new/dataset.jsonl --patches data/song_reasoning_new/review.jsonl --out data/song_reasoning_new/reviewed.jsonl
    .venv-qwen/bin/python scripts/train_qwen.py --dataset data/song_reasoning_new/reviewed.jsonl --config configs/qwen/song_lora_reviewed.json --out checkpoints/qwen/song_reviewed --device cuda

실제 생성 응답은 각 보고서의 .human_review.jsonl을 편집하고 검수 스크립트의 score action으로 재집계한다. 1~5점의 사람 평가와 overclaiming 여부를 확인한 항목에만 기록한다.

재검증은 scripts/rescore_song_reasoning.py로 기존 입력·응답 hash를 확인하며 실행한다. 출력은 results/song_reasoning_20261109/semantic_recheck에 저장하고 원래 실험은 보존한다.

## 追加確認

회귀 검사는 2026-11-13 기준 42개 통과, 선택 의존성 9개 건너뜀이다. WAV에서 새 전곡 근거·논거 JSON 보고서까지 명시적 자동 제안인 rule 경로도 실행했다. 학습과 추론, 캐시 설정, JSON 제약 유무를 구분해 확인했다.

Strata를 사용할 때는 추론 backend와 그 위의 모델 선택을 구분한다. 현재 [공식 자료](https://github.com/Niko1221/Strata)에서 Strata는 Qwen3.8-Flash-Next 등을 실행하는 추론 엔진이며, 기존 PEFT 학습 경로 자체의 대체는 아니다. [JSON API](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)에서도 후단 근거 검증을 유지해야 한다. 이 프로젝트에서는 아직 설치하거나 실측하지 않았다.
