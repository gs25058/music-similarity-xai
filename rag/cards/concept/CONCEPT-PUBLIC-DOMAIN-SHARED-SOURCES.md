---
id: CONCEPT-PUBLIC-DOMAIN-SHARED-SOURCES
doc_type: concept
title: 공공 재료와 공통 출처
factors: [originality, independent_creation, evidence_weighing]
summary_ko: 민요, 구전가요, 찬송가, 클래식, 동요처럼 누구나 빌려 쓸 수 있는 재료에서 두 곡이 각각 가져온 부분은 유사성 근거에서 빼야 한다는 카드.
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
    - 공공 재료 목록과 저작권 보호기간 설명이 정확한지
leakage:
  pair_links: []
  song_links: []
related_cards: [CASE-KR-2004-2004DA18736, CASE-KR-2015-2013DA14828, CONCEPT-COMMONNESS-AND-PRIOR-ART]
---

## 개념
보호기간이 끝났거나 처음부터 공공 영역인 음악(민요, 구전가요, 오래된 찬송가와 클래식 선율, 전래 동요)은 누구나 쓸 수 있다. 두 곡이 같은 공공 재료를 각각 빌려 왔다면 그 부분의 일치는 서로를 베낀 근거가 아니다.

## 판단에 쓰는 법
- 공공 재료를 바탕으로 한 곡은 새로 더한 창작 부분만 비교 대상으로 삼는다. 한국 대법원도 2차적 저작물은 새로 덧붙인 창작적 표현만 가지고 대비해야 한다고 보았다(CASE-KR-2004-2004DA18736).
- 원곡으로 지목된 곡의 문제 부분이 더 오래된 곡에 이미 있으면 원곡 쪽 창작성부터 문제가 된다(CASE-KR-2015-2013DA14828).
- 참조 말뭉치에 공공 재료 선율을 넣어 두면 “공통 출처 가능성”을 자동으로 표시할 수 있다.
- 공통 출처가 의심되지만 확인할 수 없으면 해석 제한으로 적고 판단을 유보한다.

## 흔한 오판
- 오래된 곡이라 무조건 공공 영역이라고 보는 것. 편곡과 녹음에는 별도 권리가 있을 수 있다.
