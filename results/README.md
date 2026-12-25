# 원본 출력

보고서의 Qwen 결과와 SMP 곡 쌍 결과를 만든 실행의 입력, 모델 출력, 집계입니다. 음원과 가중치는 들어 있지 않습니다.

> **사람 평가를 맡은 분은 묶음을 열지 마세요.** 평가 정답표가 들어 있습니다.

| 파일 | 내용 | 만든 명령 |
| --- | --- | --- |
| `existing_20261223.tar.gz` | 12월 21일의 Qwen v1·v2와 RAG 비교, SMP 곡 쌍·구간 평가 | `scripts/final_run.sh collect` |
| `final_20261223.tar.gz` | 제목을 가린 v1·v2 126쌍, 통제 실험 96건, 설명 평가지와 정답표 | `scripts/final_run.sh all` |
| `synthesis_20261224c.tar.gz` | v3 여섯 조건 126쌍씩, 설명 비교 평가지와 정답표 | `scripts/synthesis_run.sh all` |

저장소 루트에서 풀면 `results/` 아래 원래 위치에 놓이고, 모델 없이 집계를 다시 만들 수 있습니다.

```bash
for f in results/*.tar.gz; do tar xzf "$f"; done
python -m scripts.explain.songpair_qwen report --cases results/final_20261223/cases_v2.json --out-dir results/final_20261223/v2
python -m scripts.explain.controlled_qwen report --out results/final_20261223/controlled
python -m scripts.explain.synthesis_qwen report --out results/synthesis_20261224c
```
