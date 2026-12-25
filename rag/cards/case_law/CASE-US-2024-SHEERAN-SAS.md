---
id: CASE-US-2024-SHEERAN-SAS
doc_type: case_law
title: Structured Asset Sales v. Sheeran (미국 제2연방항소법원, 2024)
short_name: Structured Asset Sales v. Sheeran
citation: No. 23-905 (2d Cir. Nov. 1, 2024)
jurisdiction: US-2d-Cir
decision_date: 2024-11-01
works:
  - {role: plaintiff_work, title: Let's Get It On, artist: Marvin Gaye (Ed Townsend 공동 작곡)}
  - {role: defendant_work, title: Thinking Out Loud, artist: Ed Sheeran}
outcome:
  label: summary_judgment_for_defendant_affirmed
  summary_ko: 피고(Sheeran) 승소 약식판결을 항소법원이 유지했다.
factors: [harmony, rhythm, selection_arrangement, originality, procedure]
summary_ko: 네 화음 진행과 당김음 화성 리듬은 흔한 기본 재료이며, 이 둘의 조합도 선행곡에 이미 있어 보호받지 못한다고 본 판결.
sources:
  - id: S1
    kind: primary_opinion
    title: Structured Asset Sales, LLC v. Sheeran, No. 23-905 (2d Cir. Nov. 1, 2024) (Park, J.) — Second Circuit PDF
    url: https://ww3.ca2.uscourts.gov/decisions/isysquery/90db62ac-ba87-4088-a432-d46ab3098d6e/1/doc/23-905_opn_.pdf
    accessed: 2026-12-21
quotes:
  - id: Q1
    source: S1
    locator: Opening, slip op. 2
    text: a four-chord progression and a syncopated harmonic rhythm
    verification: tool_extracted_unverified
  - id: Q2
    source: S1
    locator: Part II.B.2.a, slip op. 23
    text: commonplace harmonic rhythms, like basic chord progressions, are unprotectable musical building blocks.
    verification: tool_extracted_unverified
  - id: Q3
    source: S1
    locator: Part I.A, slip op. 3
    text: Plaintiff failed to rebut evidence that this same combination appears in well-known songs predating Let's Get It On
    verification: tool_extracted_unverified
  - id: Q4
    source: S1
    locator: Part II.B.2.b, slip op. 25
    text: risks granting a monopoly over a combination of two fundamental musical building blocks.
    verification: tool_extracted_unverified
  - id: Q5
    source: S1
    locator: Part II.A.2, slip op. 15
    text: the scope of copyright protection for Let's Get It On under the 1909 Act is limited to the four corners of the Deposit Copy.
    verification: tool_extracted_unverified
  - id: Q6
    source: S1
    locator: Part II.B.2.c, slip op. 27
    text: We affirm the district court's entry of summary judgment in Sheeran's favor.
    verification: tool_extracted_unverified
provenance:
  authoring: claude_structured_from_source
  model: claude-opus-5-5
  created: 2026-12-21
  method: 제2순회구 판결문 PDF를 웹 도구로 읽고 원문 문장을 뽑아 요약.
review:
  status: needs_human_review
  reviewer: null
  checklist:
    - 인용 문장과 쪽 번호 대조(특히 Q3의 위치가 Part I.A가 맞는지)
leakage:
  pair_links: [smp:65]
  song_links: []
related_cards: []
---

## 사건 개요
원고는 “Let's Get It On”의 네 화음 진행과 당김음 화성 리듬의 조합 [Q1]을 “Thinking Out Loud”가 베꼈다고 주장했다. 1909년 법이 적용돼 보호 범위는 등록 악보로 한정됐다 [Q5]. 항소법원은 피고 승소 약식판결을 유지했다 [Q6].

## 쟁점과 법원 판단
- **개별 요소.** 흔한 화성 리듬은 기본 코드 진행처럼 보호받지 못하는 음악의 기본 재료다 [Q2].
- **조합.** 원고는 같은 조합이 원고 곡보다 앞선 유명 곡들에 이미 있다는 증거를 반박하지 못했다 [Q3]. 이런 조합을 보호하면 두 가지 기본 재료의 결합을 독점하게 할 위험이 있다고 보았다 [Q4].

## 표절 판단 시스템에 주는 시사점
(해석: Claude 작성, 검수 필요)
- 화성 근거와 리듬 근거가 함께 높아도 그 조합이 선행곡에 흔하면 지지 근거가 되지 않는다. “두 요소가 높다”를 “독립 근거 두 개”로 세면 안 된다.
- 반대 근거로 “같은 조합이 선행곡에 있다”를 제시하려면 참조 말뭉치 검색이 필요하다.

## 주의
이 카드는 SMP 평가 쌍과 같은 사건이다. SMP를 평가할 때는 검색 대상에서 빠진다.
