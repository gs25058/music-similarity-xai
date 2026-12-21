# RAG 지식 카드

Qwen 판단 모델이 근거를 인용하며 판단할 때 함께 검색해 붙이는 지식 문서다. 지식을 가중치에 넣는 대신 문서로 주고, 모델은 카드의 인용 ID를 근거로 쓴다.

- 작성일: 2026-12-21
- 작성: Claude(claude-opus-5-5). **모든 카드가 사람 검수 전이다.** 검수 전 카드는 실험용으로만 쓰고, 논문·발표에서 판례 내용을 인용할 때는 원문을 직접 확인한다.

## 구성

```text
rag/
  cards/case_law/   판례 카드 13개. 공개 판결문(또는 판례 데이터베이스)에서 원문 문장을 뽑아 구조화했다.
  cards/doctrine/   실무 지침 카드 1개(미국 저작권청 Compendium 제800장).
  cards/concept/    음악학·판단 규칙 개념 카드 18개. Claude가 생성했다.
  eval_registry/    평가 세트의 곡 쌍 목록(제목만). 누수 검사에 쓴다.
src/rag_corpus.py   카드 로드, 검증, 누수 필터, BM25 검색, JSONL 내보내기
scripts/rag_corpus.py  validate / status / build / search 명령
tests/test_rag_corpus.py
```

## 출처 원칙

| 카드 종류 | 작성 방식 | 사실 문장의 근거 |
|---|---|---|
| `case_law` | `claude_structured_from_source` | 본문의 사실 문장마다 `[Q1]`처럼 인용 ID를 붙이고, 앞머리 `quotes`에 원문 문장·출처·위치(쪽, 문단, 항)를 저장한다. |
| `doctrine` | `claude_structured_from_source` | 위와 같다. |
| `concept` | `claude_generated` | 원문 인용이 없다. 법리 문장은 검색 가능한 판례 카드 ID로만 연결한다. |

- 판례 카드의 “표절 판단 시스템에 주는 시사점” 절은 Claude의 해석이며 “(해석: Claude 작성, 검수 필요)”로 표시했다.
- 인용문은 웹 도구가 원문에서 뽑은 것이라 `verification: tool_extracted_unverified`로 둔다. 원문을 열지 못해 2차 자료로 대신한 인용은 `secondary_source_unverified`다. 사람이 원문과 대조하면 `human_verified`로 바꾼다.
- 원문에서 확인하지 못한 내용(사건 날짜의 월일, 일부 곡명)은 카드 안에 “원문 대조 필요”로 적었다. 지어낸 사건 세부는 넣지 않았다.

## 카드 형식

카드 하나가 Markdown 파일 하나다. 앞머리(YAML)와 본문(`## ` 절)으로 나뉜다. 검색은 절 단위로 하며, 각 절에는 그 절이 인용한 원문 문장이 함께 붙는다. 인용 ID는 `<카드 ID>#<절 번호>`다(예: `CASE-US-2020-SKIDMORE#2`).

| 필드 | 뜻 |
|---|---|
| `id` | 파일 이름과 같아야 한다. `CASE-<관할>-<연도>-<이름>`, `DOC-…`, `CONCEPT-…` |
| `doc_type` | `case_law`, `doctrine`, `concept` |
| `short_name`, `citation`, `jurisdiction`, `decision_date`, `outcome` | 판례 카드 필수 |
| `works` | 다툰 곡(`role`, `title`, `artist`). 누수 검사의 기준이다. 개념 카드에는 쓰지 않는다. |
| `factors` | `melody`, `rhythm`, `harmony`, `bass_accompaniment`, `structure`, `access`, `originality`, `selection_arrangement` 등. 검색 필터로 쓸 수 있다. |
| `sources` | `id`, `kind`(primary_opinion, official_guidance, case_database, secondary_commentary), `url`, `accessed` |
| `quotes` | `id`, `source`, `locator`, `text`(원문 그대로), `verification` |
| `provenance` | `authoring`, `model`, `created`, `method` |
| `review` | `status`(needs_human_review, human_reviewed, rejected), `reviewer`, `checklist` |
| `leakage` | `pair_links`, `song_links`. 검증기가 제목으로 다시 계산해 일치하지 않으면 오류를 낸다. |
| `related_cards` | 연결 카드. 개념 카드는 평가 쌍과 같은 사건의 카드를 연결할 수 없다. |

## 누수 차단

평가 세트에 들어 있는 사건의 판결 요지가 검색되면 정답이 새어 들어간다. 그래서 다음 두 평가 세트의 곡 쌍을 `eval_registry/`에 제목만 저장했다(관계 라벨, 링크, 판결 결과는 넣지 않았다).

| 파일 | 출처 | 규모 |
|---|---|---|
| `smp_pairs.csv` | [Mippia/smp_dataset](https://github.com/Mippia/smp_dataset) `Final_dataset_pairs.csv`, 커밋 `7a7dd43` | 70쌍 |
| `yuan2023_40.csv` | [comp-music-lab/music-copyright-expanded](https://github.com/comp-music-lab/music-copyright-expanded), 커밋 `701239a` (Yuan 외 2023, TISMIR) | 40건 |

- **쌍 연결(pair_links)**: 카드의 다툰 두 곡이 평가 쌍 하나와 같다. 그 쌍의 정답을 담고 있다.
- **곡 연결(song_links)**: 곡 하나만 겹친다(예: 같은 곡을 두고 다른 상대와 다툰 사건).
- 제목 비교는 대소문자·기호를 지운 뒤 포함 여부로 한다. 4글자 미만 제목은 완전히 같을 때만 맞는 것으로 본다.

검색 정책:

| 정책 | 빠지는 카드 | 남는 카드 수 | 쓰는 곳 |
|---|---|---|---|
| `strict`(기본) | 쌍 연결 + 곡 연결 | 24 | SMP·판례 40건 평가, 평가용 학습 데이터 생성 |
| `pair` | 쌍 연결만 | 25 | 평가 세트가 아닌 사건으로 실험할 때 |
| `none` | 없음 | 32 | 실제 사용(평가 아님) |

- `--eval-ids`로 특정 평가 ID만 막을 수 있다(예: SMP 일부만 평가할 때).
- 어느 정책에서든 `--work-a`, `--work-b`로 지금 판단하는 두 곡을 넘기면 그 쌍에 대한 카드는 빠진다.
- 개념 카드 본문이 평가 쌍 사건 이름이나 평가 곡 제목(8글자 이상)을 언급하면 검증 오류다.

현재 평가 쌍과 연결된 카드:

| 카드 | 연결 |
|---|---|
| CASE-US-2022-GRAY | smp:37 |
| CASE-US-2024-SHEERAN-SAS | smp:65 |
| CASE-US-2000-THREE-BOYS | smp:9, yuan2023:21 |
| CASE-US-2018-WILLIAMS-GAYE | yuan2023:00 |
| CASE-US-1976-BRIGHT-TUNES | yuan2023:32 |
| CASE-US-1984-SELLE | yuan2023:30 |
| CASE-US-2004-SWIRSKY | yuan2023:17 |
| CASE-UK-2022-SHEERAN-CHOKRI | smp:64(곡 하나만 겹침) |

이 카드들도 지우지 않았다. 평가와 겹치지 않는 실험이나 실제 사용에서는 쓸 수 있다.

## 사용법

```bash
python scripts/rag_corpus.py validate
python scripts/rag_corpus.py status
python scripts/rag_corpus.py search "코드 진행은 같고 가락은 다르다" --policy strict
python scripts/rag_corpus.py search "짧은 훅 일치" --work-a "곡 A" --work-b "곡 B" --policy none
python scripts/rag_corpus.py build --out results/rag/cards.jsonl --policy strict
```

```python
from src.rag_corpus import load_cards, retrievable, chunks, BM25
pool = retrievable(load_cards(), policy="strict", query_works=[title_a, title_b])
hits = BM25(chunks(pool)).search(query, k=3, factors=["harmony"])
# hits[i]["chunk_id"]를 근거 ID(E001…)·사건 정보 ID(F001…)와 구분되는 지식 인용 ID로 프롬프트에 넣는다.
```

검색은 의존성 없는 BM25(한국어는 글자 2-gram)다. 카드 수가 수백 개를 넘거나 의미 검색이 필요해지면 임베딩 검색으로 바꾸되, 누수 필터(`retrievable`)는 검색 전에 그대로 적용한다.

## 곡 쌍 판단(songpair_reasoning_v1)에 연결

```bash
python scripts/songpair_qwen.py run --rag off    --out-dir results/songpair_qwen/rag_off     # 기준선
python scripts/songpair_qwen.py run --rag strict --out-dir results/songpair_qwen/rag_strict  # SMP 평가는 strict만
python scripts/songpair_qwen.py report  --out-dir results/songpair_qwen/rag_strict
python scripts/songpair_qwen.py compare --out-dir results/songpair_qwen/rag_off --compare-dir results/songpair_qwen/rag_strict
```

- `src/rag_context.py`가 검색한다. 순서는 누수 필터(`retrievable`, 판단 중인 두 곡을 `query_works`로) → 제외된 카드의 ID나 사건 이름을 언급한 chunk 제거 → BM25다.
- 누수 등록부는 `rag/eval_registry`에 우리 평가용 SMP(`data/external/smp_dataset/smp_dataset.csv`, Hugging Face 판)를 코드에서 합친다. GitHub 판 등록부만으로는 Taurus / Stairway to Heaven 쌍이 잡히지 않는다. 카드 검증은 `rag/eval_registry`만 쓴다.
- 질의는 고정된 음악 사실(`fact_catalog`)에서만 만든다. 곡 제목, 정답, 모델 출력은 쓰지 않는다. 요소마다 질의 하나로 서로 다른 카드에서 chunk 하나씩, 최대 `--rag-k`개를 가져온다.
- 검색 결과는 프롬프트의 `knowledge` 구역에 들어가고, 모델은 `reasoning.knowledge_ids`로만 인용한다(입력에 들어간 chunk_id만 고를 수 있게 디코딩을 제약한다). 주장의 `evidence_ids`에는 넣을 수 없다. 검증기는 입력에 없는 chunk나 카드 ID를 인용하면 실패로 센다.
- 실행 기록 `metadata.rag`에 카드·등록부 해시, 정책, 질의, 검색된 chunk_id, `uses_unreviewed_knowledge`를 남긴다. `--rag-reviewed-only`는 검수된 카드만 쓴다(지금은 0장).
- `--rag off`의 프롬프트와 응답 형식은 연결 전과 바이트 단위로 같다.

## 사람이 검수할 것

1. **판례 인용문 대조(우선순위 높음).** 86개 인용문 모두 `tool_extracted_unverified` 또는 `secondary_source_unverified`다. 카드마다 `review.checklist`에 확인할 항목을 적었다. 특히:
   - `CASE-UK-2022-SHEERAN-CHOKRI`: 결론 문단을 판결문에서 찾아 2차 자료 인용(Q10)을 바꾼다.
   - `CASE-KR-2015-2013DA14828`: 국가법령정보센터 원문으로 판결요지 전문과 Q3(2차 자료)를 바꾼다. 곡명(“내 남자에게”, “Someday”, “호산나”)은 2차 자료 기준이다.
   - `CASE-US-2018-WILLIAMS-GAYE`: 2018년 7월 수정 판결과 문구가 같은지 확인한다.
   - `CASE-US-1946-ARNSTEIN`: 다툰 곡명을 채운다(지금은 누수 검사를 할 수 없어 경고가 난다).
2. **개념 카드 검토.** 18개 모두 Claude가 원문 없이 썼다. 음악 이론 설명은 작곡·화성학을 아는 사람이, 법리 요약(`CONCEPT-INFRINGEMENT-FRAMEWORK`, `CONCEPT-COMPOSITION-VS-RECORDING`)은 법학을 아는 사람이 보는 것이 좋다. `CONCEPT-EVIDENCE-WEIGHING-RULES`는 `src/claims.py`, `src/song_reasoning.py`의 판단 정책과 충돌하지 않는지 확인한다.
3. **검수 기록.** 확인한 인용문은 `verification: human_verified`, 카드 전체를 확인했으면 `review.status: human_reviewed`와 `review.reviewer`를 채운다. 검증기는 확인되지 않은 인용이 남은 카드를 `human_reviewed`로 둘 수 없게 막는다. `--reviewed-only`로 검수된 카드만 검색할 수 있다.

## 더 넣으면 좋은 자료

- 한국 하급심 음악 사건(SMP의 한국 곡 쌍과 겹치지 않는 사건)과 한국저작권위원회 감정 사례집. 판결문·감정서 원문이 있는 것만 넣는다.
- 참조 말뭉치 기반 흔함 통계 카드(예: POP909 코드 n-gram 상위 목록). 이것은 생성이 아니라 계산으로 만든다.
- Fantasy v. Fogerty(판례 40건과 SMP에 모두 있음)처럼 평가 쌍과 같은 사건은 넣어도 자동으로 검색에서 빠진다.

## 논문·보고서 고지 예시

> 판단 모델에 검색해 붙이는 지식 문서는 Claude(claude-opus-5-5)로 작성했다. 판례 문서는 공개 판결문에서 원문 문장을 뽑아 요약했고, 모든 인용문을 원문과 대조해 검수했다. 음악학 개념 문서는 Claude가 생성한 뒤 사람이 검수했다. 평가 세트(SMP, 판례 40건)와 같은 사건의 문서는 평가 중 검색 대상에서 제외했다.

(검수를 마친 뒤의 문구다. 검수 전에는 “검수 예정”으로 고쳐 쓴다.)
