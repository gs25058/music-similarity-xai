# 모델과 데이터

음원, 가중치, 체크포인트는 저장소에 넣지 않습니다. 외부 모델의 리비전은 [`configs/model_versions.json`](../configs/model_versions.json)에 고정돼 있습니다.

## 모델

| 모델 | 용도 | 라이선스 |
| --- | --- | --- |
| [MERT-v1-95M](https://huggingface.co/m-a-p/MERT-v1-95M) | 요소별 헤드의 고정 백본 | CC-BY-NC-4.0 |
| [MERT-v1-330M](https://huggingface.co/m-a-p/MERT-v1-330M) | MERIT 기준선의 백본 | CC-BY-NC-4.0 |
| [MERIT 헤드](https://huggingface.co/amaai-lab/merit) | 공개 기준선 (가락, 리듬, 음색) | MIT |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 설명 생성. 추가 학습과 양자화 없음 | Apache-2.0 |
| Demucs 4.0.1 `htdemucs` | 보컬 분리 | MIT |
| [torchcrepe](https://github.com/maxrmorrison/torchcrepe) 0.0.24 | 보컬 음높이 추적 | MIT |
| [PESTO](https://github.com/SonyCSLParis/pesto) 2.0.1 | 음높이 추적 비교 | LGPL-3.0 |
| basic-pitch 0.4.0 | 음표 전사 비교 | Apache-2.0 |

```bash
python -m scripts.data.prepare_models mert95 mert330 merit_heads qwen4b
```

## 데이터

| 데이터 | 용도 | 출처와 조건 |
| --- | --- | --- |
| 합성 | 동작 확인, 요소별 통제 평가 | `src/data/synthetic.py`가 생성 |
| POP909 300곡 | 학습, 검증, 시험 | [커밋 `d83e6ed`](https://github.com/music-x-lab/POP909-Dataset/tree/d83e6edba6872a704f5d3b8b32f5cb540088dae6), MIT. MIDI를 직접 렌더링 |
| FMA 173곡 | 실제 녹음 평가 전용 | [FMA](https://github.com/mdeff/fma)에서 변형을 허용하는 CC 곡만 선택. 곡마다 라이선스를 매니페스트에 기록 |
| FMA 800곡 | 반복 구간 학습 실험 | 평가 세트와 아티스트가 겹치지 않음. 대부분 BY-NC-SA |
| SMP | 실제 표절·리메이크 사례 평가 전용 | [주석](https://huggingface.co/datasets/mippia/SMP_dataset) 리비전 `465c30b`, MIT. 음원은 배포되지 않아 데이터셋의 유튜브 링크에서 받음 |

분할은 원곡 또는 아티스트 단위로 변형 전에 정합니다. FMA 평가 세트와 SMP는 학습이나 모델 선택에 쓰지 않습니다.

### 학습 쌍

원곡 구간마다 정답을 아는 변형을 만들고, 요소별 라벨은 악보를 비교해 정합니다. 판단할 수 없는 요소는 마스킹합니다.

| 쌍 | 내용 |
| --- | --- |
| `instrument`, `tempo`, `transpose` | 악기, 빠르기, 조만 바꾼 같은 음악 |
| `disguise` | 음 바꾸기, 리듬 바꾸기 등 위장 연산을 세기별로 섞은 변형 |
| `hard_negative` | 반주는 같고 가락이 다른 쌍 |
| `rhythm_negative`, `harmony_negative`, `accompaniment_bass_negative` | 해당 요소 하나만 다른 쌍 |
| `shared_progression_negative` | 코드 진행을 공유하는 서로 다른 곡 |

## 준비 순서

**POP909.** `$POP909`는 저장소를 받은 뒤의 `POP909/` 폴더입니다. FluidSynth와 GM 사운드폰트가 필요합니다.

```bash
python -m src prepare-pop909 --pop909 $POP909 --out data/pop909_v2_subset300_20261121 \
  --max-originals 300 --mined-negatives 1000 --disguise-levels .3 .8 \
  --renderer fluidsynth --audio-format flac --workers 12
```

**FMA.** `candidates.json`은 `src.data.fma`의 `eligible_tracks`와 `select_pilot`으로 고른 곡 목록입니다.

```bash
python -m scripts.data.fma_fetch --help
.venv-demucs/bin/python -m scripts.data.separate --inputs <mp3 폴더> --out data/fma_stems_20261121
python -m scripts.data.prepare_fma_eval --candidates candidates.json --fetch-manifest <받은 목록> \
  --stems data/fma_stems_20261121 --out data/fma_eval_20261121
.venv-pitch/bin/python -m scripts.data.pitch_track --inputs data/fma_stems_20261121/*_vocals.flac \
  --out results/full/window_eval/pitch_tracks
```

**SMP.** 주석 CSV를 `data/external/smp_dataset/smp_dataset.csv`에 둡니다.

```bash
python -m scripts.data.fetch_smp --ytdlp .venv-ytdlp/bin/yt-dlp
.venv-demucs/bin/python -m scripts.data.separate --inputs data/smp_audio_20261202/audio --pattern '*.flac' \
  --out data/smp_stems_20261202
.venv-pitch/bin/python -m scripts.data.pitch_track --trackers crepe \
  --inputs data/smp_stems_20261202/*_vocals.flac --out results/full/smp/pitch_tracks
```

**곡 단위 특징.** `songs.json`은 `{id, mix, vocal, accompaniment, track, artist}`의 목록이며, `id`는 `smp_<영상 ID>` 또는 `fma_<트랙 ID>`입니다.

```bash
python -m scripts.data.song_features --songs results/full/songpair/songs.json --out results/full/songpair/features
```

## 가상환경

| 환경 | 설치 | 쓰는 곳 |
| --- | --- | --- |
| `.venv` | README 참고 | 분석, 학습, 평가 |
| `.venv-demucs` | `demucs==4.0.1` | `scripts.data.separate` |
| `.venv-pitch` | `pesto-pitch==2.0.1 torchcrepe==0.0.24` | `scripts.data.pitch_track` |
| `.venv-transcribe` | `basic-pitch[onnx]==0.4.0 librosa==0.11.0` | `scripts.data.transcribe` |
| `.venv-ytdlp` | `yt-dlp` | `scripts.data.fetch_smp` |
| `.venv-qwen` | `torch==2.6.0 torchvision==0.21.0`, `-r requirements/qwen.txt` | Qwen v1, v2, 통제 실험 |
| `.venv-vllm` | Python 3.12, `vllm==0.35.0` | Qwen v3 |
