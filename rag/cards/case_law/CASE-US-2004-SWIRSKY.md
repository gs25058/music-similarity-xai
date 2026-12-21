---
id: CASE-US-2004-SWIRSKY
doc_type: case_law
title: Swirsky v. Carey (미국 제9연방항소법원, 2004)
short_name: Swirsky v. Carey
citation: 376 F.3d 841 (9th Cir. 2004)
jurisdiction: US-9th-Cir
decision_date: "2004"  # 월일은 원문 대조 필요
works:
  - {role: plaintiff_work, title: One of Those Love Songs, artist: Seth Swirsky (작곡)}
  - {role: defendant_work, title: Thank God I Found You, artist: Mariah Carey}
outcome:
  label: summary_judgment_reversed_and_remanded
  summary_ko: 피고 승소 약식판결을 파기하고 환송했다.
factors: [melody, rhythm, selection_arrangement, expert_analysis, originality]
summary_ko: 마디별 음 비교만으로 유사성을 부정한 원심을 비판하고, 보호받지 못하는 요소의 조합에서도 실질적 유사성을 찾을 수 있으며 일곱 음이 법률상 너무 짧다고 할 수 없다고 본 판결.
sources:
  - id: S1
    kind: primary_opinion
    title: Swirsky v. Carey, 376 F.3d 841 (9th Cir. 2004) (Canby, J.) — Harvard Berkman Klein course copy
    url: https://cyber.harvard.edu/people/tfisher/IP/2004_Swirsky.pdf
    accessed: 2026-12-21
quotes:
  - id: Q1
    source: S1
    locator: Part B, 376 F.3d at 847
    text: basing its comparison of the two choruses almost entirely on a measure-by-measure comparison of melodic note sequences
    verification: tool_extracted_unverified
  - id: Q2
    source: S1
    locator: Part B, 376 F.3d at 848
    text: a substantial similarity can be found in a combination of elements, even if those elements are individually unprotected.
    verification: tool_extracted_unverified
  - id: Q3
    source: S1
    locator: Part C, 376 F.3d at 850
    text: when certain commonplace expressions are indispensable and naturally associated with the treatment of a given idea
    verification: tool_extracted_unverified
  - id: Q4
    source: S1
    locator: Other Claims of Lack of Copyright Protection, 376 F.3d at 852
    text: It cannot be said as a matter of law that seven notes is too short a length to garner copyright protection.
    verification: tool_extracted_unverified
  - id: Q5
    source: S1
    locator: Conclusion, 376 F.3d at 852
    text: We therefore reverse the summary judgment and remand this case to the district court
    verification: tool_extracted_unverified
provenance:
  authoring: claude_structured_from_source
  model: claude-opus-5-5
  created: 2026-12-21
  method: 강의 자료로 배포된 판결문 사본을 웹 도구로 읽고 원문 문장을 뽑아 요약. 쪽 번호는 사본의 별표 쪽 표시 기준이라 근사값이다.
review:
  status: needs_human_review
  reviewer: null
  checklist:
    - 인용 문장과 쪽 번호 대조
leakage:
  pair_links: [yuan2023:17]
  song_links: []
related_cards: []
---

## 사건 개요
원고는 “One of Those Love Songs”의 후렴을 “Thank God I Found You”가 베꼈다고 주장했다. 지방법원은 피고 승소 약식판결을 내렸으나 항소법원이 파기하고 환송했다 [Q5].

## 쟁점과 법원 판단
- **마디별 비교의 한계.** 원심은 두 후렴을 거의 전적으로 마디별 선율 음열 비교에 기대어 판단했는데 [Q1], 항소법원은 이를 받아들이지 않았다.
- **조합의 유사성.** 개별 요소가 보호받지 못해도 그 조합에서 실질적 유사성이 인정될 수 있다 [Q2].
- **흔한 표현(scènes à faire).** 어떤 아이디어를 다룰 때 빠질 수 없고 자연스럽게 따라오는 흔한 표현은 보호에서 빠질 수 있다 [Q3].
- **짧은 음열.** 일곱 음이 법률상 보호받기에 너무 짧다고 단정할 수 없다고 보았다 [Q4].

## 표절 판단 시스템에 주는 시사점
(해석: Claude 작성, 검수 필요)
- 음 하나하나를 같은 박에서 비교하는 방식은 위장 변형(리듬 이동, 장식음)에 약하다. 정렬 기반 비교와 함께 요소 사이의 결합을 보는 이유가 된다.
- 패턴이 짧다는 이유만으로 근거를 버리지 않는다. 길이는 흔함과 함께 판단한다.

## 주의
판례 40건 평가 세트에 포함된 사건이다. 그 세트를 평가할 때는 검색 대상에서 빠진다.
