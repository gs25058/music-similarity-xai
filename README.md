# music-similarity-xai

두 곡의 전체 음원을 비교해 **어느 구간의 어떤 음악 요소가 닮았는지** 찾고, 측정한 근거만으로 판단 이유를 한국어로 설명하는 음악 유사성 분석 시스템입니다. 표절 여부를 법적으로 판정하지 않으며, 사람이 더 들어 볼 만한 유사성을 근거와 함께 제시하는 것이 목표입니다.

```mermaid
flowchart LR
  A[두 곡의 음원] --> B[Demucs 보컬 분리<br>CREPE 음높이 추적]
  A --> C[MERT-95M<br>요소별 헤드]
  B --> D[조옮김 등변<br>가락 인코더]
  C --> D
  D --> E[Smith-Waterman<br>곡 쌍 정렬]
  C --> E
  E --> F[근거 목록<br>대응 구간, 이동 폭, p값]
  F --> G[규칙 판정]
  F --> H[Qwen3.5-4B<br>설명]
```

- **요소별 분석기** (`src/models/factor_model.py`): 고정한 MERT-v1-95M 위에 음정 진행, 리듬, 화성, 반주·베이스 헤드를 두고, 음악 정보 예측과 비교 임베딩을 함께 학습합니다.
- **가락 비교** (`src/models/melody_encoder.py`): 피치클래스 축에 등변인 인코더의 출력을 12가지 이동으로 비교하므로 조옮김에 불변입니다.
- **곡 쌍 정렬** (`src/songpair/`): 창 단위 유사도 행렬에서 이어지는 대응을 찾고, 무관한 곡 쌍의 분포로 p값을 구합니다.
- **설명** (`src/explain/`): 측정값을 ID가 붙은 사실로 바꾸고, Qwen이 그 사실만 인용하도록 출력 형식을 제한한 뒤 검증합니다.

## 결과

| 실험 | 기준 | 개선 |
| --- | --- | --- |
| POP909 가락 AUC (조옮김 등변 인코더) | 0.65 (MERIT 0.34) | **0.92** |
| FMA 실제 녹음 가락 AUC (보컬 분리 + CREPE) | 0.59 | **0.95** |
| SMP 곡 쌍 AUC (곡 쌍 정렬) | 0.54 | **0.76** |
| SMP 대응 위치 1순위 적중률, ±5초 (정렬 경로) | 18% | **47%** |

아래는 SMP의 주석된 쌍과 무작위로 다시 짝지은 쌍 가운데 “추가 검토” 이상으로 답한 비율입니다. 등급은 같은 근거를 쓰는 규칙이 오경보가 더 적어 규칙으로 정하고, Qwen은 설명을 맡습니다.

| 판정 | 검출 (주석된 61쌍) | 오경보 (다시 짝지은 61쌍) |
| --- | --- | --- |
| Qwen v2 (사실별 주장) | 59% | 34% |
| Qwen v3 (사실을 묶은 해석) | **70%** | 33% |
| 규칙 (v2 규칙 또는 세 구간의 조옮김이 같음) | 67% | **10%** |

모든 수치는 학습 시드 하나의 결과입니다. 조옮김 규칙은 같은 SMP 자료를 살피다 찾은 것이라 새 자료로 확인해야 합니다. 효과가 없었던 실험까지 포함한 전체 기록과 재현 명령은 [docs/experiments.md](docs/experiments.md)에 있습니다.

## 설치

Python 3.10 이상이 필요합니다.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124   # CPU: .../whl/cpu
pip install -e '.[encoders,data,dev]'
python -m scripts.data.prepare_models mert95 mert330 merit_heads
pytest
```

보컬 분리, 음높이 추적, Qwen은 의존성이 서로 달라 따로 가상환경을 둡니다. 설치 방법은 [docs/data.md](docs/data.md#가상환경)에 있습니다.

## 빠른 실행

가중치 없이 합성 음원으로 생성, 비교, 학습, 평가를 한 번에 확인합니다.

```bash
bash scripts/run_smoke.sh
```

두 음원을 비교하려면 다음과 같이 실행합니다. 결과 JSON에는 대응 구간의 양쪽 시각과 요소별 점수가 들어 있습니다.

```bash
python -m src compare a.wav b.wav --out results/report.json                      # DSP 기준선
python -m src compare a.wav b.wav --backend merit --device cuda --out results/merit.json
python -m src compare a.wav b.wav --backend ours --device cuda \
  --checkpoint checkpoints/full/heads_mix.pt \
  --melody-encoder checkpoints/full/melody_equivariant.pt --out results/ours.json
```

## 학습과 평가

데이터는 [docs/data.md](docs/data.md)를 따라 준비합니다.

```bash
MANIFEST=data/pop909_v2_subset300_20261121/manifest.json

# 요소별 헤드 (가락 헤드는 MERT 2~6층의 가중합 사용)
python -m src train --manifest $MANIFEST --device cuda --epochs 15 --patience 4 --batch-size 8 \
  --layer-mix '{"pitch_intervals": [2, 3, 4, 5, 6]}' --out checkpoints/full/heads_mix.pt

# 가락 인코더. CACHE는 위 학습이 checkpoints/full/ 아래에 만든 feature_cache_* 폴더
python -m scripts.melody.equivariant dump --cache $CACHE
python -m scripts.melody.equivariant train --checkpoint-out checkpoints/full/melody_equivariant.pt

# 평가
python -m src evaluate --manifest $MANIFEST --backend ours --device cuda --pairs-per-kind 100 \
  --checkpoint checkpoints/full/heads_mix.pt \
  --melody-encoder checkpoints/full/melody_equivariant.pt --out results/full/equivariant_eval.json
python -m scripts.songpair.evaluate

# 설명 (GPU 서버)
GPUS=0,1 bash scripts/final_run.sh all        # v1, v2, 통제 실험
GPUS=0,1 bash scripts/synthesis_run.sh all    # v3
```

## 구조

```text
src/
  data/       말뭉치 생성: 합성, POP909, FMA, 변형 연산자, 악보 기반 정답
  models/     MERT, 요소별 헤드, 가락 인코더, 비교 백엔드
  songpair/   창 유사도, 정렬, 요소별 점수와 p값
  explain/    사실 목록, 프롬프트, 제약 디코딩, 검증, RAG
  cli.py      synth, prepare-pop909, train, evaluate, compare
scripts/
  data/       음원 수집, 분리, 전사, 특징 추출
  melody/     가락 비교 실험
  songpair/   곡 쌍 실험
  explain/    Qwen 실험
rag/          판례·음악학 지식 카드와 평가 누수 목록
results/      보고서에 쓴 원본 출력 묶음
```

스크립트는 저장소 루트에서 `python -m scripts.<폴더>.<이름>`으로 실행하며, `--help`로 인자를 볼 수 있습니다.

## 한계

- 설명의 질에 대한 사람 평가는 아직 하지 않았습니다. 자동 검증은 인용과 숫자가 입력과 맞는지만 확인합니다.
- v3에 쓴 음악 지식 문장과 RAG 카드는 Claude로 작성했으며 전문가 검수를 거치지 않았습니다.
- 화성과 반주·베이스 헤드는 피아노 렌더링으로 학습해 실제 녹음의 곡 쌍을 잘 구별하지 못합니다(AUC 0.61, 0.50).

## 라이선스

코드는 [MIT](LICENSE)입니다. 사전학습 모델과 데이터에는 각각의 조건이 적용되며, 특히 MERT 가중치는 CC-BY-NC-4.0이라 비상업적으로만 쓸 수 있습니다. [docs/data.md](docs/data.md)와 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 정리했습니다.
