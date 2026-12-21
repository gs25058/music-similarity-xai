---
id: CONCEPT-EVIDENCE-WEIGHING-RULES
doc_type: concept
title: 근거 저울질 규칙표
factors: [evidence_weighing, melody, rhythm, harmony, bass_accompaniment, structure]
summary_ko: 요소별 근거 조합을 판단(높은 유사성, 추가 검토 필요, 낮은 유사성, 근거 부족)으로 옮길 때 쓰는 규칙표. 다른 개념 카드의 규칙을 한곳에 모은 요약.
provenance:
  authoring: claude_generated
  model: claude-opus-5-5
  created: 2026-12-21
  method: 원문 출처 없이 Claude가 일반 음악학·저작권 개념 지식으로 작성했다. 법리 문장은 관련 판례 카드에서 확인한 내용만 연결했다.
review:
  status: needs_human_review
  reviewer: null
  checklist:
    - 음악 이론 설명과 예시가 정확한지(작곡·화성학 전공자 검토 권장)
    - 시스템 규칙이 현재 파이프라인 정책과 맞는지
    - 규칙표가 src/claims.py·song_reasoning.py의 판단 정책과 충돌하지 않는지
leakage:
  pair_links: []
  song_links: []
related_cards: [CONCEPT-MELODY-CENTERED-JUDGMENT, CONCEPT-HARMONY-AS-WEAK-EVIDENCE, CONCEPT-COMMONNESS-AND-PRIOR-ART, CONCEPT-SELECTION-AND-ARRANGEMENT, CONCEPT-STRUCTURE-AS-CONTEXT]
---

## 규칙표
| 관찰된 근거 | 해석 | 판단 상한 |
|---|---|---|
| 가락 높음 + 흔함 낮음(말뭉치 확인) + 같은 구간에 리듬도 일치 | 강한 지지 | high_similarity 가능 |
| 가락 높음, 흔함 미확인 | 지지 + 해석 제한 | review |
| 가락 높음, 흔한 음형(음계·아르페지오·4음 이하) | 약한 지지 | review |
| 화성만 높음, 가락 낮음 또는 분석 불가 | 흔한 진행 가능성 | review 또는 low_similarity |
| 화성 + 리듬만 높음 | 장르 공통 가능성, 독립 근거 두 개로 세지 않음 | review 또는 low_similarity |
| 리프·베이스 고유 음형 일치(근음 밖 음 포함) | 편곡 단위 지지 | review, 가락과 함께면 상향 가능 |
| 구조 라벨만 같음(둘 다 후렴) | 맥락, 점수 아님 | 판단에 영향 없음 |
| 요소 분석 불가(누락) | 낮은 유사성 아님 | insufficient_evidence 쪽 |
| 모든 요소가 구간 전체에서 매우 높음 | 리메이크·커버·샘플 가능성 | 관계 유형을 먼저 언급 |

## 세는 규칙
- 같은 패턴의 반복 출현과 겹치는 창은 독립 근거로 세지 않는다.
- 같은 구간에서 함께 일치한 요소 묶음은 결합 근거 하나로 센다.
- 반대 근거(같은 구간의 차이점, 선행곡 존재, 흔함)는 지지 근거와 같은 무게로 설명에 넣는다.

## 맥락과의 분리
- 음악 근거로 판단 A를 먼저 확정한다. 사건 맥락(접근, 창작 시점, 공통 출처, 이용허락)은 판단 B에서만 더하고 음악 근거의 해석을 바꾸지 않는다.

## 쓰지 않는 표현
- “표절이다”, “베꼈다”, “의도적으로”는 쓰지 않는다. “추가 검토가 필요한 유사성”으로 쓴다.
- 확인하지 않은 흔함·독창성 주장, 입력에 없는 음표·코드 이름.
