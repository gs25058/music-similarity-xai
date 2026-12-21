---
id: CASE-US-1976-BRIGHT-TUNES
doc_type: case_law
title: Bright Tunes Music Corp. v. Harrisongs Music (미국 뉴욕남부 연방지방법원, 1976)
short_name: Bright Tunes v. Harrisongs
citation: 420 F. Supp. 177 (S.D.N.Y. 1976)
jurisdiction: US-SDNY
decision_date: "1976"  # 월일은 원문 대조 필요
works:
  - {role: plaintiff_work, title: He's So Fine, artist: The Chiffons}
  - {role: defendant_work, title: My Sweet Lord, artist: George Harrison}
outcome:
  label: infringement_found_subconscious_copying
  summary_ko: 의도적 복제는 아니지만 무의식적 복제로 침해를 인정했다.
factors: [melody, access, independent_creation, selection_arrangement]
summary_ko: 각각은 새롭지 않은 두 동기(A, B)의 반복 배열이 같다는 점과 원곡의 높은 인기(접근)를 근거로, 의도는 없었지만 무의식적으로 베낀 것도 침해라고 본 판결.
sources:
  - id: S1
    kind: primary_opinion
    title: Bright Tunes Music Corp. v. Harrisongs Music, Ltd., 420 F. Supp. 177 (S.D.N.Y. 1976) — Justia
    url: https://law.justia.com/cases/federal/district-courts/FSupp/420/177/1738901/
    accessed: 2026-12-21
quotes:
  - id: Q1
    source: S1
    locator: 420 F. Supp. at 178
    text: While neither motif is novel, the four repetitions of A, followed by four repetitions of B, is a highly unique pattern.
    verification: tool_extracted_unverified
  - id: Q2
    source: S1
    locator: 420 F. Supp. at 180
    text: There is motif A used four times, followed by motif B, four times in one case, and three times in the other.
    verification: tool_extracted_unverified
  - id: Q3
    source: S1
    locator: 420 F. Supp. at 180
    text: with the same grace note in the second repetition of motif B
    verification: tool_extracted_unverified
  - id: Q4
    source: S1
    locator: 420 F. Supp. at 180
    text: I do not believe he did so deliberately.
    verification: tool_extracted_unverified
  - id: Q5
    source: S1
    locator: 420 F. Supp. at 180-81
    text: This is, under the law, infringement of copyright, and is no less so even though subconsciously accomplished.
    verification: tool_extracted_unverified
  - id: Q6
    source: S1
    locator: 420 F. Supp. at 179
    text: For seven weeks in 1963, He's So Fine was one of the top hits in England.
    verification: tool_extracted_unverified
provenance:
  authoring: claude_structured_from_source
  model: claude-opus-5-5
  created: 2026-12-21
  method: 판결문을 웹 도구로 읽고 원문 문장을 뽑아 요약.
review:
  status: needs_human_review
  reviewer: null
  checklist:
    - 인용 문장과 쪽 번호 대조
leakage:
  pair_links: [yuan2023:32]
  song_links: []
related_cards: []
---

## 사건 개요
“My Sweet Lord”가 “He's So Fine”을 침해했는지 다툰 사건이다. 법원은 의도적 복제는 아니라고 보면서도 무의식적 복제로 침해를 인정했다 [Q4] [Q5].

## 쟁점과 법원 판단
- **패턴의 독특함.** 두 동기 각각은 새롭지 않지만, A를 네 번 반복한 뒤 B를 네 번 반복하는 배열은 매우 독특한 패턴이라고 보았다 [Q1].
- **같은 배열.** 피고 곡에도 같은 배열(A 네 번, B는 한 곳에서 네 번, 다른 곳에서 세 번)이 있었고 [Q2], B의 두 번째 반복에 같은 꾸밈음까지 있었다 [Q3].
- **접근과 무의식적 복제.** 원곡은 1963년 영국에서 7주 동안 인기곡이었고 [Q6], 법원은 의도가 없었더라도 무의식적으로 이뤄진 복제 역시 침해라고 보았다 [Q5].

## 표절 판단 시스템에 주는 시사점
(해석: Claude 작성, 검수 필요)
- 흔한 동기라도 반복 횟수와 순서, 꾸밈음 같은 세부까지 같은 배열은 별도의 근거가 될 수 있다. 근거에 “배열의 일치”와 “개별 동기의 일치”를 구분해 기록한다.
- 의도 여부는 음악 분석으로 판단할 수 없다. 설명에서 “의도적으로 베꼈다”는 표현을 쓰지 않는다.

## 주의
판례 40건 평가 세트에 포함된 사건이다. 그 세트를 평가할 때는 검색 대상에서 빠진다.
