---
id: CONCEPT-SHORT-PHRASES-AND-HOOKS
doc_type: concept
title: 짧은 구절과 훅
factors: [melody, structure, originality, evidence_weighing]
summary_ko: 훅은 곡의 가장 기억에 남는 짧은 부분이라 차용의 주된 대상이지만, 짧을수록 흔할 가능성도 커서 길이·현출성·희소성을 함께 봐야 한다는 카드.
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
    - 훅 길이 기준(2~4마디)이 장르별로 타당한지
leakage:
  pair_links: []
  song_links: []
related_cards: [DOC-US-COPYRIGHT-OFFICE-MUSICAL-WORKS, CONCEPT-COMMONNESS-AND-PRIOR-ART]
---

## 개념
- **훅**: 곡에서 가장 두드러지고 기억에 남는 짧은 선율, 리프, 구절. 주로 후렴 첫머리나 제목이 나오는 자리에 있고 2~4마디(대략 4~8초) 길이가 많다.
- **짧은 구절의 역설**: 훅은 성공 요소라 빌려 가기 쉬운 대상이지만, 짧은 구절은 우연히 같을 확률도 높다. 미국 저작권청은 짧은 음악 구절을 등록 대상으로 보지 않는다(DOC-US-COPYRIGHT-OFFICE-MUSICAL-WORKS).

## 판단에 쓰는 법
- 훅 일치는 세 가지를 함께 기록한다. 길이(음 수, 마디 수), 현출성(곡 안의 위치, 반복 횟수, 후렴 여부), 희소성(말뭉치 빈도).
- 길이가 짧아도 현출성과 희소성이 모두 높으면 무게를 둔다. 길이가 짧고 흔하면 해석 제한이다.
- 10초 분석 창은 짧은 훅을 희석할 수 있다. 창 점수가 낮다고 훅 일치가 없다고 단정하지 않는다.

## 흔한 오판
- 같은 가사 구절(예: 흔한 감탄사, 짧은 영어 문구)을 가락 일치로 착각하는 것.
- 반복되는 훅을 반복 횟수만큼 독립 근거로 세는 것.
