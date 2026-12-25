# 외부 코드 고지

이 저장소에 코드를 옮겨 쓰거나 고친 부분, 또는 라이브러리 API에 맞춰 어댑터를 쓴 부분의 출처입니다. 모델과 데이터의 이용 조건은 [docs/data.md](docs/data.md)에 있습니다.

| 출처 | 반영한 곳 | 내용 | 라이선스 |
| --- | --- | --- | --- |
| [AMAAI-Lab/MERIT](https://github.com/AMAAI-Lab/MERIT/tree/aa0039b4ead7d451b5af9a9f3b4b7c206feaed51) | `src/models/backends.py`, `src/audio.py` | 공개 헤드 구조, 체크포인트 형식, MERT 층 연결 방식을 고쳐 사용. 창 분할과 오디오 입출력은 새로 작성 | [MIT](third_party/licenses/MERIT-MIT.txt), Copyright (c) 2026 AMAAI Lab |
| [MERT 모델 카드](https://huggingface.co/m-a-p/MERT-v1-95M/tree/12af15fef9d0ac838c3f475bfbbf26d2060dd4f5) | `src/models/mert.py` | 모델과 특징 추출기를 불러오는 예제를 바탕으로 작성 | [Apache-2.0](third_party/licenses/MERT-code-Apache-2.0.txt) (가중치는 CC-BY-NC-4.0) |
| [Qwen3.5 모델 카드](https://huggingface.co/Qwen/Qwen3.5-4B) | `src/explain/runtime.py` | 모델과 채팅 템플릿을 불러오는 예제를 바탕으로 작성 | Apache-2.0 |
| [lm-format-enforcer 0.11.3](https://github.com/noamgat/lm-format-enforcer/tree/05c7dc3a46305e39c1a67c8622c433d8deda48a2) | `src/explain/decoding.py` | 패키지 API 위에 한글 문장용 어댑터를 새로 작성 | [MIT](third_party/licenses/lm-format-enforcer-MIT.txt) |
| [POP909-Dataset](https://github.com/music-x-lab/POP909-Dataset/tree/d83e6edba6872a704f5d3b8b32f5cb540088dae6) | `src/data/midi.py` | 주석 형식을 읽는 로더를 새로 작성 | [MIT](third_party/licenses/POP909-repository-MIT.txt) |
| [pretty-midi 0.2.10](https://github.com/craffel/pretty-midi/tree/286326f165c19e694533263db38033c71c1c1a2b) | 의존성 | 소스 복사 없음 | [MIT](third_party/licenses/pretty-midi-MIT.txt) |
