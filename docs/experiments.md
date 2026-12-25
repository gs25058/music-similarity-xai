# 실험 기록

모든 수치는 학습 시드 하나의 결과입니다. 설계 선택은 POP909와 FMA의 validation에서 하고, test와 SMP는 설정을 정한 뒤에 쟀습니다. 단계마다 남긴 원본 기록은 정리 전 커밋 [`6961167`](https://github.com/gs25058/music-similarity-xai/tree/6961167928b662a902abe0d4117518a2b200c7ec/docs)에 있습니다.

| 보고서의 수치 | 절 | 명령 | 원본 출력 |
| --- | --- | --- | --- |
| 가락 AUC 0.65, 예측 손실 제외 0.59, MERIT 0.34 | [1](#1-요소별-분석기) | `scripts/train_full.sh`, `python -m src evaluate` | 서버 |
| 12가지 이동 비교 0.83 | [2](#2-조옮김에-불변인-가락-비교) | `scripts.melody.stage_check`, `evaluate --melody-comparison pitch_class_shift` | 서버 |
| MERT 2~6층 0.82, 등변 인코더 0.92 | [2](#2-조옮김에-불변인-가락-비교) | `train --layer-mix`, `scripts.melody.equivariant` | 서버 |
| FMA 0.59 → 0.95 | [3](#3-실제-녹음) | `scripts.melody.window_eval`, `window_eval_gated` | 서버 |
| SMP 곡 쌍 0.54 → 0.76 | [4](#4-실제-사례-smp) | `scripts.songpair.evaluate` | `existing_20261223` |
| 위치 찾기 18% → 47% | [4](#4-실제-사례-smp) | `scripts.songpair.analysis` | 서버 |
| Qwen v1, v2, 통제 실험 96건 | [5](#5-qwen-설명) | `scripts/final_run.sh` | `final_20261223` |
| Qwen v3와 규칙 비교 | [5](#5-qwen-설명) | `scripts/synthesis_run.sh` | `synthesis_20261224c` |
| 효과가 없었던 실험 | [6](#6-효과가-없었던-실험) | 절 안에 표기 | 일부 `existing_20261223` |

원본 출력 묶음의 내용은 [`results/README.md`](../results/README.md)에 있습니다. “서버”로 적은 것은 용량이나 라이선스 때문에 저장소에 넣지 않았습니다.

## 1. 요소별 분석기

MERT-v1-95M을 고정하고 요소별 헤드만 POP909 300곡에서 30에폭 학습했습니다(lr 1e-3, 배치 8, 시드 42, validation 손실 최저 시점). 손실은 음악 정보 예측 손실과 쌍 손실의 합입니다.

POP909 test AUC (쌍 종류마다 100쌍씩 뽑은 809쌍):

| 요소 | DSP | MERIT | 예측 손실 제외 | **전체 손실** |
| --- | --- | --- | --- | --- |
| 가락 | 0.29 | 0.34 | 0.59 | **0.65** |
| 리듬 | 0.56 | 0.27 | 0.82 | **0.85** |
| 화성 | 0.37 | - | 0.91 | **0.97** |
| 반주·베이스 | 0.50 | - | 0.79 | **0.86** |

조옮김한 같은 가락(평균 0.79)과 반주만 같은 다른 가락(0.78)을 구별하지 못한 것이 가장 큰 약점이었습니다.

```bash
bash scripts/train_full.sh data/pop909_v2_subset300_20261121/manifest.json
python -m scripts.melody.layer_probe extract && python -m scripts.melody.layer_probe probe
```

[원본 기록](https://github.com/gs25058/music-similarity-xai/blob/6961167928b662a902abe0d4117518a2b200c7ec/docs/ANALYZER_TRAINING_20261124.md)

## 2. 조옮김에 불변인 가락 비교

| 방법 | POP909 test 가락 AUC |
| --- | --- |
| 학습된 임베딩 | 0.65 |
| 예측한 피치클래스 분포, 12가지 이동의 최댓값 (추가 학습 없음) | 0.83 |
| 위와 같되 가락 헤드가 MERT 2~6층의 가중합을 사용 | 0.82 |
| **등변 인코더 + 대조학습** | **0.92** |

등변 인코더는 피치 축에 순환 패딩을 쓰는 합성곱 신경망입니다. 입력을 k반음 옮기면 출력도 k칸 돌아가므로 12가지 이동의 최댓값이 조옮김에 불변입니다. 같은 원곡의 `hard_negative`를 배치에 넣은 InfoNCE로 40에폭 학습했고, 반주만 같은 쌍의 평균 점수가 0.78에서 0.33으로 내려갔습니다. 정답 음표로 비교하면 validation AUC가 0.99~1.00이므로 남은 오차는 대부분 전사에서 옵니다.

```bash
python -m scripts.melody.stage_check --cache $CACHE
python -m scripts.melody.equivariant dump --cache $CACHE
python -m scripts.melody.equivariant train
```

[원본 기록 3~5절](https://github.com/gs25058/music-similarity-xai/blob/6961167928b662a902abe0d4117518a2b200c7ec/docs/MELODY_EMBEDDING_20261202.md)

## 3. 실제 녹음

피아노 렌더링으로 배운 가락 헤드는 실제 노래의 보컬을 잘 전사하지 못했습니다. 보컬을 Demucs로 분리하고 CREPE로 추적한 음높이를 같은 인코더에 넣었습니다.

| 입력 (FMA test, 10초 창) | 가락 AUC |
| --- | --- |
| 혼합음 → 가락 헤드 | 0.59 |
| 분리 보컬 → 가락 헤드 | 0.64 |
| 분리 보컬 → basic-pitch | 0.93 |
| **분리 보컬 → CREPE** | **0.95** |

두 창에 모두 보컬이 충분하면 CREPE를, 아니면 혼합음과 가락 헤드를 씁니다. 무관한 곡 쌍의 95분위로 정한 임계값에서 탐지율은 0.78, 오탐률은 0.045입니다. 이 평가의 양성은 같은 녹음을 변형한 것이라 다시 연주한 표절보다 쉽습니다.

```bash
python -m scripts.melody.window_eval extract && python -m scripts.melody.window_eval score
python -m scripts.melody.window_eval_gated
```

[원본 기록 9~10절](https://github.com/gs25058/music-similarity-xai/blob/6961167928b662a902abe0d4117518a2b200c7ec/docs/MELODY_EMBEDDING_20261202.md)

## 4. 실제 사례 (SMP)

음원을 구할 수 있었던 63쌍(표절 45, 리메이크 18)과, 곡을 다시 짝지은 음성 315쌍을 썼습니다. SMP의 “표절”은 데이터셋의 분류이며 법원의 판단이 아닙니다.

| 곡 쌍 점수 | 전체 AUC | 표절 | 리메이크 |
| --- | --- | --- | --- |
| 가장 비슷한 10초 창 | 0.54 | 0.51 | 0.63 |
| **정규화한 여러 길이의 창 + Smith-Waterman** | **0.76** | 0.70 | 0.93 |

원곡 구간에 대응하는 위치를 비교 곡 전체에서 찾는 문제(1순위, ±5초)는 다음과 같습니다. 우연 수준은 약 5%입니다.

| 방법 | 전체 | 표절 | 리메이크 |
| --- | --- | --- | --- |
| 가장 비슷한 창 | 18% | 13% | 24% |
| **칸을 지나는 최선의 정렬 경로** | **47%** | 31% | 66% |

```bash
python -m scripts.melody.smp_eval           # 주석된 구간 단위
python -m scripts.songpair.evaluate         # 곡 쌍 단위
python -m scripts.songpair.key_elements     # 반복, 희소성
python -m scripts.songpair.analysis         # 위치 찾기, 놓친 표절
python -m scripts.songpair.rarity_corpus    # 음정 희소성 말뭉치
```

[원본 기록 11~13절](https://github.com/gs25058/music-similarity-xai/blob/6961167928b662a902abe0d4117518a2b200c7ec/docs/MELODY_EMBEDDING_20261202.md)

## 5. Qwen 설명

Qwen3.5-4B를 추가 학습 없이 썼고, 곡 제목은 “곡 A”, “곡 B”로 가렸습니다. 사실 ID만 인용하도록 JSON 형식을 제한하고, 입력에 없는 숫자와 잘못된 인용을 자동으로 검사합니다.

| 판 | 입력과 출력 |
| --- | --- |
| v1 | 측정값 목록을 주고 주장, 추론, 판정을 자유롭게 작성 |
| v2 | 사실마다 지지·제한 역할을 정하고, 사실 ID를 골라 주장을 작성 |
| v3 | 역할 표시 없이 사실과 구간 사이의 관계를 주고, 사실 둘 이상을 묶어 해석 |

### v1과 v2 (SMP 63쌍, 다시 짝지은 63쌍)

“추가 검토” 이상으로 답한 쌍의 수입니다. 규칙은 같은 근거에 정해진 기준만 적용한 값입니다.

| | v1 Qwen | v1 규칙 | v2 Qwen | v2 규칙 |
| --- | --- | --- | --- | --- |
| 주석된 쌍 (검출) | 25 | 38 | 38 | 28 |
| 다시 짝지은 쌍 (오경보) | 13 | 15 | 22 | 1 |

### 통제 실험 (가상 근거표 96건)

근거 다섯 가지를 하나씩 켜고 꺼서 판정과 인용이 따라 바뀌는지 쟀습니다. 가락과 화성 근거를 올바른 쪽에 인용한 사례는 94/96이지만, 판정이 규칙과 일치한 사례는 43/96으로 가장 흔한 등급만 답할 때(50%)보다 낮았습니다. 그래서 등급은 규칙이 정하고 Qwen은 설명을 맡게 했습니다.

### v3 (프롬프트를 고칠 때 쓴 4쌍을 뺀 122쌍)

| 조건 | 검출 (61쌍) | 오경보 (61쌍) |
| --- | --- | --- |
| v2 | 36 | 21 |
| **v3, 사고 모드 (주 조건)** | **43** | **20** |
| v3, 비사고 모드 | 32 | 13 |
| v3, 비사고 모드, 구간 관계 없음 | 23 | 13 |
| 규칙: v2 규칙 또는 세 구간의 조옮김이 같음 | 41 | **6** |

- v2에서 v3로의 검출 증가는 통계적으로 뚜렷하지 않습니다(McNemar 정확 검정 p = 0.17).
- 구간의 조옮김 관계만 뒤집으면 등급이 뒤집은 방향으로 움직입니다(39쌍 중 19쌍, 83쌍 중 32쌍. 반대 방향은 2쌍, 6쌍). Qwen은 이 관계를 실제로 사용합니다.
- 같은 정보를 쓰는 규칙이 검출은 비슷하면서 오경보가 훨씬 적습니다. 다만 이 규칙은 같은 자료에서 찾은 것입니다.
- 시드만 바꾼 세 번의 실행에서 등급이 모두 같은 쌍은 64/122입니다.

```bash
GPUS=0,1 bash scripts/final_run.sh all
GPUS=0,1 bash scripts/synthesis_run.sh all
```

원본 기록: [v1·v2와 통제 실험](https://github.com/gs25058/music-similarity-xai/blob/6961167928b662a902abe0d4117518a2b200c7ec/docs/FINAL_RUN_20261223.md), [v3](https://github.com/gs25058/music-similarity-xai/blob/6961167928b662a902abe0d4117518a2b200c7ec/docs/SYNTHESIS_QWEN_20261224.md)

## 6. 효과가 없었던 실험

| 실험 | 결과 | 코드 |
| --- | --- | --- |
| 가락만 렌더링한 교사로 자기 증류 | 가락 헤드가 거의 무음만 예측 (음높이 정확도 0.73 → 0.16) | `scripts.data.render_melody_only`, `train --teacher-map` |
| 전사 오류를 흉내 낸 잡음 학습 | POP909 0.92 → 0.91, FMA 음표 입력 0.93 → 0.89 | `equivariant train --noise` |
| 위장 변형을 양성에 추가 | SMP 표절 구간 AUC 0.65 → 0.60 | `equivariant train --disguise-p` |
| 반복 후렴을 양성으로 학습 | SMP 표절 구간 AUC 0.65 → 0.67. 미리 정한 기준 0.70에 못 미침 | `scripts.data.select_fma_train`, `mine_repeats`, `scripts.melody.repeat_eval` |
| 가락, 화성, 반주를 결합한 곡 쌍 판단 | 가락만 0.80, 결합 0.78 | `scripts.songpair.factors` |
| 보컬 음 시작 간격으로 리듬 비교 | 표절 구간 AUC 0.41 | `scripts.songpair.analysis` |
| RAG 지식 카드 (누수 차단 `strict`) | 자동 검증 통과 19/73으로 같고, 다시 짝지은 10쌍이 모두 “추가 검토”로 바뀜 | `scripts.explain.songpair_qwen run --rag strict` |
| Qwen3.5-0.8B LoRA | 자동 검증은 통과했지만 규칙 초안을 외운 것과 구분되지 않음 | [`6961167`](https://github.com/gs25058/music-similarity-xai/blob/6961167928b662a902abe0d4117518a2b200c7ec/docs/QWEN_EXPERIMENT_20261106.md)에만 보관 |
