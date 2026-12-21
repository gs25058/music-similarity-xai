---
id: CASE-US-2018-WILLIAMS-GAYE
doc_type: case_law
title: Williams v. Gaye (미국 제9연방항소법원, 2018)
short_name: Williams v. Gaye
citation: No. 15-56880 (9th Cir. Mar. 21, 2018); amended opinion 895 F.3d 1106 (9th Cir. 2018)
jurisdiction: US-9th-Cir
decision_date: 2018-03-21
works:
  - {role: plaintiff_work, title: Got to Give It Up, artist: Marvin Gaye}
  - {role: defendant_work, title: Blurred Lines, artist: Robin Thicke, Pharrell Williams}
outcome:
  label: infringement_verdict_largely_affirmed
  summary_ko: 배심의 침해 평결을 대부분 유지하고, 일부 피고(Harris, Interscope 측)에 대한 판결만 뒤집었다.
factors: [melody, rhythm, harmony, bass_accompaniment, selection_arrangement, procedure, lay_listener]
summary_ko: 배심 평결을 존중해 침해를 유지했으나, 반대의견이 “음악 스타일을 저작권으로 보호하게 됐다”고 비판한 판결.
sources:
  - id: S1
    kind: primary_opinion
    title: Williams v. Gaye, No. 15-56880, opinion filed March 21, 2018 (M. Smith, J.; Nguyen, J., dissenting) — PDF hosted by NYU Law
    url: https://www.law.nyu.edu/sites/default/files/15-56880.pdf
    accessed: 2026-12-21
quotes:
  - id: Q1
    source: S1
    locator: Part I.B, slip op. 19
    text: Musical compositions are not confined to a narrow range of expression.
    verification: tool_extracted_unverified
  - id: Q2
    source: S1
    locator: Part III.C, slip op. 34
    text: only when there is an absolute absence of evidence to support the jury's verdict.
    verification: tool_extracted_unverified
  - id: Q3
    source: S1
    locator: Nguyen, J., dissenting, slip op. 57
    text: "The majority allows the Gayes to accomplish what no one has before: copyright a musical style."
    verification: tool_extracted_unverified
  - id: Q4
    source: S1
    locator: Conclusion, slip op. 56
    text: we reverse the district court's entry of judgment against Harris and the Interscope Parties, and affirm the remainder
    verification: tool_extracted_unverified
provenance:
  authoring: claude_structured_from_source
  model: claude-opus-5-5
  created: 2026-12-21
  method: 2018년 3월 판결문 PDF를 웹 도구로 읽고 원문 문장을 뽑아 요약. 같은 해 7월 수정 판결(895 F.3d 1106)과 문구가 다를 수 있다.
review:
  status: needs_human_review
  reviewer: null
  checklist:
    - 2018년 7월 수정 판결에서 Q1 문구가 유지·삭제됐는지 확인
    - Skidmore 전원합의체가 이 판결의 어느 부분을 받아들이지 않았는지 1차 출처로 확인(현재 요약의 해당 문장은 기억 기반)
leakage:
  pair_links: [yuan2023:00]
  song_links: []
related_cards: [CASE-US-2020-SKIDMORE]
---

## 사건 개요
“Blurred Lines”가 “Got to Give It Up”을 침해했다는 배심 평결에 대한 항소 사건이다. 항소법원은 일부 피고에 대한 판결만 뒤집고 나머지를 유지했다 [Q4].

## 쟁점과 법원 판단
- **보호 범위.** 다수의견은 음악 작품이 좁은 범위의 표현에 갇혀 있지 않다고 보았다 [Q1].
- **배심 평결 존중.** 평결을 뒷받침하는 증거가 전혀 없을 때에만 평결을 뒤집을 수 있다는 기준을 적용했다 [Q2].
- **반대의견.** 반대의견은 다수의견이 사실상 음악 스타일에 저작권을 인정했다고 비판했다 [Q3].

## 표절 판단 시스템에 주는 시사점
(해석: Claude 작성, 검수 필요)
- 분위기, 그루브, 장르 느낌처럼 스타일 수준의 유사성은 구체적 가락·리듬 대응과 구분해 보고해야 한다. 이 사건은 그 구분이 논쟁이 된 대표 사례다.
- 이 판결은 절차(배심 평결 존중)에 크게 의존했다. 음악 유사성의 일반 기준으로 인용하면 안 된다.

## 주의
판례 40건 평가 세트에 포함된 사건이다. 그 세트를 평가할 때는 검색 대상에서 빠진다. 이후 Skidmore 전원합의체가 이 판결의 “넓은 보호” 문구를 받아들이지 않았다고 알려져 있으나, 이 카드에서는 아직 1차 출처로 확인하지 않았다.
