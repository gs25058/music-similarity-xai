---
id: CONCEPT-HARMONY-AS-WEAK-EVIDENCE
doc_type: concept
title: 화성 근거는 단독으로 약하다
factors: [harmony, rhythm, evidence_weighing]
summary_ko: 코드 진행과 화성 리듬의 일치는 흔하므로 단독으로는 약한 근거이며, 가락과 결합될 때만 보조 근거가 된다는 판단 규칙.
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
    - 무관한 곡 쌍 화성 오탐률 수치가 저장소 기록과 맞는지
leakage:
  pair_links: []
  song_links: []
related_cards: [DOC-US-COPYRIGHT-OFFICE-MUSICAL-WORKS, CASE-KR-2015-2013DA14828, CONCEPT-COMMON-CHORD-PROGRESSIONS]
---

## 규칙
화성 점수가 높다는 근거는 혼자서 높은 유사성 판단을 뒷받침하지 못한다. 가락 근거가 함께 있을 때 결합의 일부로만 쓴다.

## 이유
- 대중음악의 코드 진행은 소수의 공식에 몰려 있다(CONCEPT-COMMON-CHORD-PROGRESSIONS).
- 이 저장소의 POP909 측정에서도 고정 기준을 쓰면 무관한 곡 쌍의 화성 오탐이 가장 많았다(프로젝트 기록상 25.6%, 말뭉치 기준으로 바꾸면 0.4%).
- 미국 저작권청은 표준 코드 진행을 공유 재료로 본다(DOC-US-COPYRIGHT-OFFICE-MUSICAL-WORKS).

## 판단에 쓰는 법
- 화성만 높고 가락이 낮거나 분석 불가이면 판단은 최대 “추가 검토 필요”, 설명에는 “흔한 진행일 수 있음”을 적는다.
- 화성과 4/4 팝 리듬이 함께 높은 것도 무관한 팝 두 곡에서 흔하다. 두 요소가 높다고 독립 근거 두 개로 세지 않는다.
- 화성 점수가 절대 크로마 기반이면 조옮김 쌍에서 낮게 나온다. 이 경우 “낮은 유사성”이 아니라 “비교 조건 불일치”로 해석한다.

## 예외적으로 무게가 커지는 경우
흔하지 않은 진행(차용화음, 반음 이동 전조, 특이한 화성 리듬)이 같은 위치의 가락 일치와 함께 나타나면 결합 근거로 무게를 올릴 수 있다. 이때도 흔함을 말뭉치로 확인한다.
