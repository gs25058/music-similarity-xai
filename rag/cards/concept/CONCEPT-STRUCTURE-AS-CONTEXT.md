---
id: CONCEPT-STRUCTURE-AS-CONTEXT
doc_type: concept
title: 곡 구조는 맥락이다
factors: [structure, evidence_weighing]
summary_ko: 벌스·후렴 같은 구조 라벨이 같다는 사실은 유사성 점수가 아니라 대응 구간의 위치 맥락으로만 쓴다는 규칙.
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
    - 구조 분석기(SongFormer) 정확도 한계 서술이 프로젝트 문서와 맞는지
leakage:
  pair_links: []
  song_links: []
related_cards: [CONCEPT-EVIDENCE-WEIGHING-RULES]
---

## 규칙
두 곡의 대응 구간이 모두 후렴이라는 사실은 “어디에서” 대응하는지 알려 줄 뿐, “얼마나” 비슷한지에 더하지 않는다.

## 이유
- 대중음악은 대부분 전주–벌스–프리코러스–후렴–브리지 같은 공통 형식을 쓴다. 형식 일치는 장르 관습이다.
- 구조 라벨은 자동 분석기의 예측이라 틀릴 수 있다. 이 프로젝트에서 라벨 정확도는 따로 평가하지 않았다.

## 판단에 쓰는 법
- 구조 정보는 현출성 판단에 쓴다. 후렴 첫머리처럼 두드러진 자리의 가락 일치는 훅 차용 가능성을 높이는 맥락이다(CONCEPT-SHORT-PHRASES-AND-HOOKS 참고).
- 설명에는 “양쪽 모두 후렴 구간으로 예측됨”처럼 예측임을 밝혀 적는다.
- 구조가 다르다는 이유로 유사성을 낮추지 않는다. 다른 위치로 옮겨 쓰는 것도 흔한 위장이다.
