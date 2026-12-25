---
id: CONCEPT-SELECTION-AND-ARRANGEMENT
doc_type: concept
title: 흔한 요소의 선택과 배열(조합)
factors: [selection_arrangement, melody, rhythm, harmony, evidence_weighing]
summary_ko: 개별적으로 흔한 요소도 그 선택과 배열이 독창적이면 근거가 될 수 있지만, 요소 개수를 세는 것만으로는 조합의 독창성을 보여 주지 못한다는 카드.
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
    - 결합 근거 판정 기준이 지나치게 관대하거나 엄격하지 않은지
leakage:
  pair_links: []
  song_links: []
related_cards: [CASE-US-2020-SKIDMORE, CONCEPT-HARMONY-AS-WEAK-EVIDENCE]
---

## 개념
보호받지 못하는 요소라도 여러 개를 독창적으로 고르고 엮은 방식은 별도의 표현이 될 수 있다. 반대로 흔한 요소 몇 개가 함께 있다는 사실만으로는 조합의 독창성이 생기지 않는다. 미국 판례는 요소들이 서로 어떻게 연결돼 전체 설계를 이루는지 보여야 한다고 보았다(CASE-US-2020-SKIDMORE).

## 결합 근거로 인정할 조건
- **같은 자리에서 결합**: 여러 요소가 같은 구간, 같은 순서로 함께 일치한다(예: 같은 가락이 같은 박 위치와 같은 코드 위에 놓임).
- **관계의 일치**: 요소 사이의 관계(가락과 베이스의 대위, 훅과 화성 리듬의 맞물림)가 같다.
- **조합의 희소성**: 그 조합이 참조 말뭉치에서 드물다.

## 판단에 쓰는 법
- 근거 ID마다 요소별로 따로 세지 말고, 같은 구간에서 함께 일치한 요소 묶음을 하나의 결합 근거로 기록한다.
- 화성 + 리듬처럼 흔한 요소 둘의 동시 일치는 결합 근거로 세지 않는다(CONCEPT-HARMONY-AS-WEAK-EVIDENCE).
- 결합의 희소성을 확인할 수 없으면 “조합 흔함 미확인”으로 해석 제한을 붙인다.

## 흔한 오판
- “다섯 요소 중 네 요소가 높다”를 그대로 판단 근거로 쓰는 것. 요소 가중치는 대칭이 아니다.
