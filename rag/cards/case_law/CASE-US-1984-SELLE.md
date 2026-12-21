---
id: CASE-US-1984-SELLE
doc_type: case_law
title: Selle v. Gibb (미국 제7연방항소법원, 1984)
short_name: Selle v. Gibb
citation: 741 F.2d 896 (7th Cir. 1984)
jurisdiction: US-7th-Cir
decision_date: "1984"  # 월일은 원문 대조 필요
works:
  - {role: plaintiff_work, title: Let It End, artist: Ronald Selle}
  - {role: defendant_work, title: How Deep Is Your Love, artist: Bee Gees}
outcome:
  label: jnov_for_defendants_affirmed
  summary_ko: 배심의 침해 평결을 뒤집은 평결 불구 판결(JNOV)을 항소법원이 유지했다.
factors: [access, independent_creation, expert_analysis]
summary_ko: 접근 증거가 거의 없을 때 유사성만으로 접근을 추정하려면 복제 외의 설명을 모두 배제할 만큼의 현저한 유사성이 필요하다고 본 판결.
sources:
  - id: S1
    kind: primary_opinion
    title: Selle v. Gibb, 741 F.2d 896 (7th Cir. 1984) (Cudahy, J.) — MIT OpenCourseWare reading copy
    url: https://ocw.mit.edu/courses/15-628j-patents-copyrights-and-the-law-of-intellectual-property-spring-2013/6dfabf6202f33b1b215a83a1e5e09011_MIT15_628JS13_read08.pdf
    accessed: 2026-12-21
quotes:
  - id: Q1
    source: S1
    locator: Part III
    text: it is not their similarity per se which establishes access.
    verification: tool_extracted_unverified
  - id: Q2
    source: S1
    locator: Part III
    text: the plaintiff must always present sufficient evidence to support a reasonable possibility of access.
    verification: tool_extracted_unverified
  - id: Q3
    source: S1
    locator: Part IV
    text: the plaintiff must show that the similarity is of a type which will preclude any explanation other than that of copying.
    verification: tool_extracted_unverified
  - id: Q4
    source: S1
    locator: Part III
    text: the availability of Selle's song, as shown by the evidence, was virtually de minimis.
    verification: tool_extracted_unverified
  - id: Q5
    source: S1
    locator: Part I
    text: Barry Gibb's testimony included a detailed explanation of a work tape.
    verification: tool_extracted_unverified
  - id: Q6
    source: S1
    locator: Part I
    text: We affirm the grant of the motion for judgment notwithstanding the verdict.
    verification: tool_extracted_unverified
provenance:
  authoring: claude_structured_from_source
  model: claude-opus-5-5
  created: 2026-12-21
  method: 강의 자료로 배포된 판결문 사본을 웹 도구로 읽고 원문 문장을 뽑아 요약.
review:
  status: needs_human_review
  reviewer: null
  checklist:
    - 인용 문장과 위치 대조(사본이 판결 전문인지 확인)
leakage:
  pair_links: [yuan2023:30]
  song_links: []
related_cards: []
---

## 사건 개요
지역에서 몇 차례 연주된 원고 곡을 Bee Gees가 베꼈다는 배심 평결이 있었으나, 법원은 평결을 뒤집었고 항소법원이 이를 유지했다 [Q6].

## 쟁점과 법원 판단
- **유사성과 접근은 별개.** 유사성 자체가 접근을 입증하지는 않는다 [Q1]. 원고는 언제나 접근의 합리적 가능성을 뒷받침할 증거를 내야 한다 [Q2].
- **현저한 유사성의 기준.** 접근을 유사성으로 대신하려면 복제 외의 다른 설명을 모두 배제할 수 있는 종류의 유사성이어야 한다 [Q3].
- **이 사건의 증거.** 원고 곡이 피고에게 닿을 수 있었던 정도는 사실상 무시할 만했고 [Q4], 피고 측은 작업 테이프로 창작 과정을 자세히 설명했다 [Q5].

## 표절 판단 시스템에 주는 시사점
(해석: Claude 작성, 검수 필요)
- 음악 근거가 강해도 접근 정보가 없으면 판단 B(맥락 포함)에서 “의거 미확인”을 명시해야 한다. 유사성 점수만으로 베꼈다고 말하지 않는다.
- 창작 과정 기록(작업 테이프, DAW 이력)은 사건 맥락의 “창작 과정” 범주로, 독립 창작을 뒷받침하는 반대 근거가 될 수 있다.

## 주의
판례 40건 평가 세트에 포함된 사건이다. 그 세트를 평가할 때는 검색 대상에서 빠진다.
