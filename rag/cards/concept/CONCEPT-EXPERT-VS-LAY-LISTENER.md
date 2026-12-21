---
id: CONCEPT-EXPERT-VS-LAY-LISTENER
doc_type: concept
title: 전문가 분석과 일반 청중의 인상
factors: [expert_analysis, lay_listener, evidence_weighing]
summary_ko: 요소별 분석(전문가 관점)과 전체적으로 비슷하게 들리는가(일반 청중 관점)는 다른 질문이며, 이 시스템의 출력은 앞의 것을 돕는다는 카드.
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
    - 두 관점의 법적 역할 설명이 과도하게 일반화되지 않았는지
leakage:
  pair_links: []
  song_links: []
related_cards: [CASE-US-1946-ARNSTEIN, CASE-US-2020-SKIDMORE]
---

## 두 관점
- **전문가 분석**: 악보·음원을 요소별로 나눠 일치와 차이를 확인한다. 미국 판례에서는 복제 여부나 객관적 요소 비교에 전문가 분석이 쓰인다(CASE-US-1946-ARNSTEIN, CASE-US-2020-SKIDMORE).
- **일반 청중의 인상**: 음악 훈련이 없는 사람이 전체적으로 비슷하다고 느끼는지. 같은 판례들은 이 인상을 별도의 기준으로 둔다.

## 판단에 쓰는 법
- 이 시스템의 요소별 근거는 전문가 분석을 보조한다. 일반 청중의 인상을 대신한다고 쓰지 않는다.
- 두 관점이 갈릴 수 있음을 명시한다. 요소 분석상 일치가 짧아도 청중에게 두드러질 수 있고, 반대로 분위기가 비슷해 청중은 닮았다고 느껴도 요소 일치는 약할 수 있다.
- 사람 평가(요소별 삼중항 선택 등)는 두 관점을 따로 묻도록 설계한다.

## 흔한 오판
- 임베딩 유사도를 “사람이 들으면 비슷하다고 느낄 확률”로 설명하는 것. 그런 보정은 하지 않았다.
