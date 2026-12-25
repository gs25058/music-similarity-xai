---
id: CONCEPT-STYLE-GENRE-GROOVE
doc_type: concept
title: 스타일·장르·그루브는 근거가 아니다
factors: [rhythm, sound_recording, evidence_weighing]
summary_ko: 장르, 분위기, 그루브, 템포, 악기 편성, 음색처럼 스타일 수준의 유사성은 구체적 표현의 유사성과 구분해야 한다는 카드.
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
    - 스타일과 표현의 경계 예시가 적절한지
leakage:
  pair_links: []
  song_links: []
related_cards: [CONCEPT-COMMON-RHYTHM-PATTERNS]
---

## 개념
같은 장르의 곡은 비슷한 템포, 드럼 패턴, 악기 편성, 음색, 믹싱 질감을 공유한다. 이것들은 작곡의 구체적 표현이라기보다 장르 문법이다. “느낌이 비슷하다”는 인상은 대부분 여기서 나온다.

## 판단에 쓰는 법
- 음색·목소리·창법은 작곡이 아니라 연주·녹음의 영역이라 이 시스템의 다섯 요소에서 뺀다.
- 리듬 근거는 장르 리듬 틀(CONCEPT-COMMON-RHYTHM-PATTERNS)과 곡 고유의 리듬 음형을 구분해 적는다.
- 설명에서 “분위기”, “느낌”, “스타일”을 유사성 근거로 쓰지 않는다. 쓴다면 구체적 요소(어느 구간의 어떤 음형)로 바꿔 적는다.

## 흔한 오판
- 같은 장르라 높게 나온 임베딩 유사도를 표절 근거로 읽는 것. 같은 음색으로 렌더링한 무관한 곡 쌍도 점수가 높을 수 있다.
- 일반 청중의 “비슷하게 들린다”는 반응을 요소 분석 근거와 섞는 것.
