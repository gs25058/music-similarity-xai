---
id: CONCEPT-DISGUISING-TRANSFORMATIONS
doc_type: concept
title: 위장 변형과 비교 전 정규화
factors: [melody, rhythm, harmony, bass_accompaniment, expert_analysis]
summary_ko: 조옮김, 템포 변경, 리듬 이동, 장식음 추가·삭제, 옥타브 이동, 재화성 같은 변형이 유사성을 감추는 방식과 비교 전에 맞춰야 할 것.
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
    - 변형 목록이 저장소 표절 시뮬레이터 연산자 11개와 맞는지
leakage:
  pair_links: []
  song_links: []
related_cards: [CONCEPT-MELODY-CENTERED-JUDGMENT, CONCEPT-HARMONY-AS-WEAK-EVIDENCE]
---

## 대표 변형
- **조옮김**: 모든 음을 같은 반음 수만큼 옮긴다. 음정 간격열은 그대로다.
- **템포 변경**: 빠르기만 바꾼다. 박 기준 위치는 그대로다.
- **리듬 이동**: 음 순서는 두고 길이나 박 위치를 바꾼다(당김을 넣거나 빼기).
- **장식음 추가·삭제**: 경과음, 꾸밈음을 넣거나 뺀다. 골격 음은 그대로다.
- **옥타브 이동, 약박 음 바꾸기**: 강박 골격은 두고 일부 음만 바꾼다.
- **재화성**: 같은 가락에 다른 코드를 붙인다.
- **재편곡**: 반주를 아르페지오화하거나 베이스를 빼는 등 배경을 바꾼다.

## 판단에 쓰는 법
- 비교 전에 조와 템포를 맞추고, 그 보정값(조옮김 k반음, 템포 비율 r)을 근거에 적는다. 보정은 숨길 일이 아니라 근거의 일부다.
- 장식음을 뺀 골격 음(강박 음)끼리 다시 비교하면 장식 위장을 걸러 낼 수 있다.
- 재화성이 의심되면 화성 점수가 낮아도 가락 근거를 우선한다.
- 변형이 여럿 겹쳐 있어도 가락 골격이 남아 있으면 유사성 근거다. 다만 변형 자체가 많다는 사실은 의도의 근거가 아니다.

## 흔한 오판
- 키나 템포가 다르다는 이유로 “다른 곡”이라고 결론 내리는 것.
- 반대로 보정을 과하게 해서(여러 조옮김·템포를 시도해 가장 높은 값만 보고) 우연한 일치를 키우는 것. 시도한 보정의 수를 함께 적는다.
