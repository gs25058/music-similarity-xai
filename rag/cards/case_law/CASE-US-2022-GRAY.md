---
id: CASE-US-2022-GRAY
doc_type: case_law
title: Gray v. Hudson (미국 제9연방항소법원, 2022)
short_name: Gray v. Hudson
citation: 28 F.4th 87 (9th Cir. 2022), No. 20-55401
jurisdiction: US-9th-Cir
decision_date: 2022-03-10
works:
  - {role: plaintiff_work, title: Joyful Noise, artist: Flame (Marcus Gray) feat. Lecrae}
  - {role: defendant_work, title: Dark Horse, artist: Katy Perry}
outcome:
  label: jmol_for_defendants_affirmed
  summary_ko: 배심의 침해 평결과 손해배상(약 280만 달러)을 뒤집은 지방법원의 법률문제 판결(JMOL)을 항소법원이 유지했다.
factors: [melody, rhythm, originality, selection_arrangement]
summary_ko: 8음 오스티나토의 공통 요소(단음계, 반복, 리듬 등)는 흔한 재료이고, 그 조합도 보호받을 만큼 독창적인 선택·배열이 아니라고 본 판결.
sources:
  - id: S1
    kind: primary_opinion
    title: Gray v. Hudson, No. 20-55401, opinion filed March 10, 2022 (M. Smith, J.) — Ninth Circuit PDF
    url: https://cdn.ca9.uscourts.gov/datastore/opinions/2022/03/10/20-55401.pdf
    accessed: 2026-12-21
quotes:
  - id: Q1
    source: S1
    locator: Part II (Factual Background), slip op. 8
    text: The Dark Horse ostinato is made up of eight notes
    verification: tool_extracted_unverified
  - id: Q2
    source: S1
    locator: Part II (Protected Elements), slip op. 15
    text: Nor does copyright extend to common or trite musical elements
    verification: tool_extracted_unverified
  - id: Q3
    source: S1
    locator: Part II (Protected Elements), slip op. 17
    text: Plainly, no person may copyright the minor scale, as such scales are common musical building blocks
    verification: tool_extracted_unverified
  - id: Q4
    source: S1
    locator: Part III, slip op. 22
    text: That is the case only if the 'selection and arrangement' of those elements is original in some way.
    verification: tool_extracted_unverified
  - id: Q5
    source: S1
    locator: Part III, slip op. 23
    text: This combination is unoriginal because it is really nothing more than a two-note snippet
    verification: tool_extracted_unverified
provenance:
  authoring: claude_structured_from_source
  model: claude-opus-5-5
  created: 2026-12-21
  method: 제9순회구 판결문 PDF를 웹 도구로 읽고 원문 문장을 뽑아 요약.
review:
  status: needs_human_review
  reviewer: null
  checklist:
    - 인용 문장과 쪽 번호 대조
    - 결론 문장(“AFFIRMED”)을 원문에서 찾아 인용 추가
leakage:
  pair_links: [smp:37]
  song_links: []
related_cards: []
---

## 사건 개요
원고는 “Joyful Noise”의 반복 음형(오스티나토)을 “Dark Horse”가 베꼈다고 주장했다. 문제의 오스티나토는 여덟 음으로 이뤄져 있다 [Q1]. 배심은 침해를 인정했으나 지방법원이 법률문제로 이를 뒤집었고, 항소법원은 그 판단을 유지했다.

## 쟁점과 법원 판단
- **흔한 요소.** 저작권은 흔하거나 진부한 음악 요소에 미치지 않는다 [Q2]. 단음계는 흔한 기본 재료라 누구도 독점할 수 없다 [Q3].
- **조합의 보호 조건.** 보호받지 못하는 요소의 조합은 그 선택과 배열이 어떤 식으로든 독창적일 때만 보호된다 [Q4].
- **이 사건의 조합.** 원고가 내세운 조합은 사실상 두 음 정도의 짧은 조각에 지나지 않아 독창적이지 않다고 보았다 [Q5].

## 표절 판단 시스템에 주는 시사점
(해석: Claude 작성, 검수 필요)
- 반복되는 짧은 음형은 반복 횟수 때문에 점수가 높아 보이기 쉽다. 반복을 독립 근거로 세지 않는 현재 원칙과 같은 방향이다.
- 요소 여럿이 동시에 높다는 사실만으로는 “조합의 독창성”을 보여 주지 못한다. 조합이 흔한지까지 보여야 지지 근거가 된다.

## 주의
이 카드는 SMP 평가 쌍과 같은 사건이다. SMP를 평가할 때는 검색 대상에서 빠진다.
