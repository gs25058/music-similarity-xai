---
id: CONCEPT-COMMON-CHORD-PROGRESSIONS
doc_type: concept
title: 흔한 코드 진행
factors: [harmony, originality, evidence_weighing]
summary_ko: 대중음악에서 수많은 곡이 공유하는 코드 진행 목록과, 이 진행이 일치할 때 근거를 어떻게 해석할지에 대한 카드.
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
    - 목록의 진행이 실제로 흔한지 말뭉치 빈도로 확인(POP909 코드 n-gram 통계로 교차 검증)
leakage:
  pair_links: []
  song_links: []
related_cards: [DOC-US-COPYRIGHT-OFFICE-MUSICAL-WORKS, CASE-KR-2015-2013DA14828]
---

## 정의
코드 진행은 화음이 바뀌는 순서다. 조와 무관하게 비교하려고 로마 숫자(조의 몇 번째 음 위의 화음인지)로 적는다. 대문자는 장3화음, 소문자는 단3화음이다.

## 대표적인 흔한 진행
- **I–V–vi–IV**와 그 회전형 **vi–IV–I–V**, **IV–I–V–vi**: 2000년대 이후 팝, 발라드, K-pop에서 매우 흔하다.
- **I–vi–IV–V**(1950년대 두왑 진행)와 **I–vi–ii–V**: 올드 팝과 재즈 스탠더드의 기본 순환.
- **ii–V–I**: 재즈와 발라드의 종지 공식.
- **IV–V–iii–vi**(일본·한국 팝에서 흔히 “왕도 진행”이라 부름)와 그 변형.
- **I–V–vi–iii–IV–I–IV–V**: 바로크 캐논에서 온 하행 베이스 진행. 웨딩·발라드 곡에 자주 쓰인다.
- **i–VII–VI–V**(단조 하행 진행)와 **i–VI–III–VII**: 단조 팝과 록의 반복 진행.
- **12마디 블루스**(I–I–I–I–IV–IV–I–I–V–IV–I–V 계열): 블루스, 로큰롤, 펑크의 기본 형식.

## 판단에 쓰는 법
- 위 진행과 같은 코드열이 일치하면 화성 점수가 높아도 “흔한 재료 가능성”으로 해석 제한을 붙인다.
- 진행이 흔해도 그 위의 가락, 화성 리듬(코드가 바뀌는 박 위치), 베이스 음형까지 함께 일치하면 결합 근거로 다시 본다. 다만 결합 자체도 흔할 수 있으므로 말뭉치 빈도를 확인한다.
- 조옮김해도 로마 숫자 진행은 같다. 절대 음높이(크로마)로 비교한 화성 점수는 조가 다르면 낮게 나올 수 있으니 조 기준 비교 결과를 함께 본다.

## 흔한 오판
- “같은 코드 진행이니 표절”이라는 설명. 같은 진행을 쓰는 곡은 수천 곡이다.
- 반대로 “코드가 다르니 표절 아님”도 성급하다. 재화성(같은 가락에 다른 코드)은 위장 변형으로 쓰인다.

## 관련 근거
미국 저작권청은 표준 코드 진행에 기반한 코드 기호를 공유 재료로 본다(DOC-US-COPYRIGHT-OFFICE-MUSICAL-WORKS). 한국 대법원은 화성을 가락 중심 판단의 보조 요소로 본다(CASE-KR-2015-2013DA14828).
