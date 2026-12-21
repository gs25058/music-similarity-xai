---
id: CASE-US-1946-ARNSTEIN
doc_type: case_law
title: Arnstein v. Porter (미국 제2연방항소법원, 1946)
short_name: Arnstein v. Porter
citation: 154 F.2d 464 (2d Cir. 1946)
jurisdiction: US-2d-Cir
decision_date: "1946"  # 월일은 원문 대조 필요
works:
  - {role: plaintiff_work, title: null, artist: Ira B. Arnstein, note: 원고의 여러 곡. 원문에서 곡명을 확인하지 않았다.}
  - {role: defendant_work, title: null, artist: Cole Porter, note: 피고의 여러 곡. 원문에서 곡명을 확인하지 않았다.}
outcome:
  label: summary_judgment_reversed_for_trial
  summary_ko: 약식판결로 끝낼 수 없고 사실심리가 필요하다고 보았다(최종 주문 문장은 원문 대조 필요).
factors: [access, independent_creation, expert_analysis, lay_listener, procedure]
summary_ko: 저작권 침해를 “복제(copying)”와 “부당한 차용(improper appropriation)” 두 요소로 나누고, 앞의 것은 분석과 전문가 증언으로, 뒤의 것은 일반 청취자의 반응으로 판단한다는 고전적 틀.
sources:
  - id: S1
    kind: case_database
    title: Arnstein v. Porter, 154 F.2d 464 (2d Cir. 1946) — vLex case page
    url: https://case-law.vlex.com/vid/154-f-2d-464-594696610
    accessed: 2026-12-21
quotes:
  - id: Q1
    source: S1
    locator: Part 2, 154 F.2d at 468
    text: "two separate elements essential to a plaintiff's case in such a suit:"
    verification: tool_extracted_unverified
  - id: Q2
    source: S1
    locator: Part 2, 154 F.2d at 468
    text: (b) that the copying (assuming it to be proved) went to far as to constitute improper appropriation.
    verification: tool_extracted_unverified
  - id: Q3
    source: S1
    locator: Part 2, 154 F.2d at 468
    text: the evidence may consist (a) of defendant's admission that he copied or (b) of circumstantial evidence
    verification: tool_extracted_unverified
  - id: Q4
    source: S1
    locator: Part 2, 154 F.2d at 468
    text: the similarities must be so striking as to preclude the possibility that plaintiff and defendant independently arrived
    verification: tool_extracted_unverified
  - id: Q5
    source: S1
    locator: Part 2, 154 F.2d at 468
    text: analysis ('dissection') is relevant, and the testimony of experts may be received
    verification: tool_extracted_unverified
  - id: Q6
    source: S1
    locator: Part 2, 154 F.2d at 468
    text: the test is the response of the ordinary lay hearer; accordingly, on that issue,
    verification: tool_extracted_unverified
  - id: Q7
    source: S1
    locator: Part 2, 154 F.2d at 468
    text: "'dissection' and expert testimony are irrelevant."
    verification: tool_extracted_unverified
provenance:
  authoring: claude_structured_from_source
  model: claude-opus-5-5
  created: 2026-12-21
  method: 판례 데이터베이스 페이지를 웹 도구로 읽고 원문 구절을 뽑아 한국어로 요약. 도구 출력이 구절 단위로 잘려 있어 전체 문장 대조가 필요하다. Q2의 “went to far”는 원문 표기(오탈자 여부)를 확인해야 한다.
review:
  status: needs_human_review
  reviewer: null
  checklist:
    - 인용 구절이 원문과 글자 그대로 같은지
    - 결론(약식판결 파기·환송)을 판결 주문에서 확인
    - 다툰 곡명을 원문에서 확인해 works에 채우기(누수 검사에 필요)
leakage:
  pair_links: []
  song_links: []
related_cards: []
---

## 사건 개요
작곡가 Arnstein이 Cole Porter의 여러 곡이 자기 곡을 베꼈다고 주장한 사건이다. 제2순회구는 이 판결에서 침해 판단의 두 단계 틀을 제시했다.

## 쟁점과 법원 판단
- **두 요소.** 원고는 서로 다른 두 요소를 입증해야 한다 [Q1]. 하나는 복제 사실이고, 다른 하나는 그 복제가 부당한 차용에 이를 만큼 나아갔다는 점이다 [Q2].
- **복제의 입증.** 피고의 자백이나 정황 증거(접근 가능성과 유사성)로 입증할 수 있다 [Q3]. 접근 증거가 없으면 유사성이 독립 창작의 가능성을 배제할 만큼 현저해야 한다 [Q4].
- **분석의 역할.** 복제 여부에는 분석(“해부”)과 전문가 증언이 쓰일 수 있다 [Q5]. 부당한 차용 여부는 일반 청취자의 반응으로 판단하며 [Q6], 그 단계에서 해부와 전문가 증언은 관련이 없다고 했다 [Q7].

## 표절 판단 시스템에 주는 시사점
(해석: Claude 작성, 검수 필요)
- 우리 시스템의 요소별 분석은 “복제 여부” 쪽의 근거에 가깝다. 일반 청취자가 전체적으로 비슷하다고 느끼는지는 다른 질문이므로, 설명에서 둘을 섞지 않는다.
- “현저한 유사성”만으로 복제를 추정하려면 독립 창작으로는 설명되지 않을 정도여야 한다. 그 판단에는 흔함(우연히 같을 확률) 정보가 필요하다.

## 주의
1946년 판결이고 이후 미국 각 순회구가 기준을 다듬었다(예: 제9순회구의 외재적·내재적 기준). 오늘날의 기준으로 그대로 쓰면 안 되고 판단 틀의 역사적 출발점으로 쓴다.
