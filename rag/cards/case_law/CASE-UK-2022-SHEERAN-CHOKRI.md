---
id: CASE-UK-2022-SHEERAN-CHOKRI
doc_type: case_law
title: Sheeran v Chokri (영국 고등법원 대법관부, 2022)
short_name: Sheeran v Chokri
citation: "[2022] EWHC 827 (Ch)"
jurisdiction: UK-EWHC-Ch
decision_date: 2022-04-06
works:
  - {role: claimant_in_counterclaim_work, title: Oh Why, artist: Sami Switch (Sami Chokri)}
  - {role: defendant_in_counterclaim_work, title: Shape of You, artist: Ed Sheeran}
outcome:
  label: no_infringement_declared
  summary_ko: “Shape of You”가 “Oh Why”를 침해하지 않았다고 판단했다(결론 문단 번호는 원문 대조 필요).
factors: [melody, rhythm, access, independent_creation, originality, evidence_weighing]
summary_ko: 짧고 흔한 단조 5음 음계 선율의 유사성, 리듬·화성·곡 안의 역할 차이, 접근 증거 부족, 다른 출처의 존재를 함께 저울질해 의식적·무의식적 복제를 모두 부정한 영국 판결.
sources:
  - id: S1
    kind: primary_opinion
    title: Sheeran v Chokri [2022] EWHC 827 (Ch), judgment of Zacaroli J, 6 April 2022 (Judiciary UK PDF)
    url: https://www.judiciary.uk/wp-content/uploads/2022/07/Sheeran-v-Chokri-judgment-060422.pdf
    accessed: 2026-12-21
  - id: S2
    kind: secondary_commentary
    title: Kluwer Copyright Blog — Ed Sheeran's song “Shape of You” does not infringe Sami Switch's “Oh Why”
    url: https://legalblogs.wolterskluwer.com/copyright-blog/ed-sheerans-song-shape-of-you-does-not-infringe-sami-switchs-oh-why/
    accessed: 2026-12-21
quotes:
  - id: Q1
    source: S1
    locator: para 4
    text: I will refer to the post-chorus passage in issue, neutrally, as the "OI Phrase".
    verification: tool_extracted_unverified
  - id: Q2
    source: S1
    locator: para 5
    text: This catchy and memorable phrase is clearly central to the song Oh Why, and I will refer to it as the "OW Hook".
    verification: tool_extracted_unverified
  - id: Q3
    source: S1
    locator: para 34(1)
    text: "The tune in each song comprises the first four tones of a rising minor pentatonic scale: A, C, D and E."
    verification: tool_extracted_unverified
  - id: Q4
    source: S1
    locator: para 43
    text: There was nothing original in this, and the claimants do not claim that there was.
    verification: tool_extracted_unverified
  - id: Q5
    source: S1
    locator: para 37
    text: The difference is not a mere musical technicality.
    verification: tool_extracted_unverified
  - id: Q6
    source: S1
    locator: para 107
    text: In light of the totality of the evidence, I find that Oh Why was not shared with Mr Sheeran by Mr Edwards at any time.
    verification: tool_extracted_unverified
  - id: Q7
    source: S1
    locator: para 63
    text: the OI Phrase was indeed an evolution from an idea that sprang from No Diggity.
    verification: tool_extracted_unverified
  - id: Q8
    source: S1
    locator: para 24
    text: the evidential burden shifts to the alleged infringer if there is proof of sufficient similarity and proof of access
    verification: tool_extracted_unverified
  - id: Q9
    source: S1
    locator: para 28
    text: the answer can only be reached by a judgment of fact upon a number of composite elements
    verification: tool_extracted_unverified
  - id: Q10
    source: S2
    locator: Kluwer blog, discussion of conscious copying (judgment paragraph not given)
    text: Accordingly, there was no conscious copying.
    verification: secondary_source_unverified
provenance:
  authoring: claude_structured_from_source
  model: claude-opus-5-5
  created: 2026-12-21
  method: 판결문 PDF 앞부분(약 186문단까지)을 웹 도구로 읽고 원문 문장을 뽑아 요약. 결론 문단은 도구가 읽지 못해 2차 자료(Q10)로 대신했다. 판결문 결론 문단으로 교체해야 한다.
review:
  status: needs_human_review
  reviewer: null
  checklist:
    - 결론 문단(무의식적 복제 부정, 비침해 선언)을 판결문에서 찾아 Q10을 1차 출처 인용으로 교체
    - 문단 번호와 인용 문장 대조
    - para 35의 리듬 차이 설명을 원문에서 확인해 필요하면 인용 추가
leakage:
  pair_links: []
  song_links: [smp:64]
related_cards: []
---

## 사건 개요
Sheeran 측이 “Shape of You”가 침해하지 않았다는 확인을 구했고, Chokri 측은 “Shape of You”의 후렴 뒤 구절(“OI Phrase”) [Q1]이 “Oh Why”의 핵심 훅(“OW Hook”) [Q2]을 베꼈다고 반소했다.

## 쟁점과 법원 판단
- **유사점은 흔한 재료.** 두 선율 모두 상행 단조 5음 음계의 첫 네 음(A, C, D, E)으로 이뤄졌고 [Q3], 법원은 이 부분에 독창적인 것이 없다고 보았다 [Q4].
- **차이점의 무게.** 법원은 두 구절의 차이가 단순한 음악 기술적 세부가 아니라고 보았다 [Q5].
- **접근 가능성.** 증거 전체를 보고 “Oh Why”가 Sheeran에게 공유된 적이 없다고 판단했다 [Q6].
- **다른 출처.** 문제 구절은 다른 곡(“No Diggity”)에서 나온 착상이 발전한 것이라고 보았다 [Q7].
- **판단 틀.** 충분한 유사성과 접근 증거가 있으면 증명의 부담이 피고 쪽으로 옮겨 가고 [Q8], 최종 판단은 여러 요소를 종합한 사실 판단이라고 했다 [Q9]. 2차 자료에 따르면 의식적 복제는 없었다고 결론지었다 [Q10].

## 표절 판단 시스템에 주는 시사점
(해석: Claude 작성, 검수 필요)
- 음계의 처음 몇 음처럼 짧고 흔한 선율 일치는 가락 점수가 높아도 강한 지지 근거가 되기 어렵다. 패턴 길이와 흔함을 함께 보고해야 한다.
- 유사점만 나열하지 말고 같은 구간의 차이점(리듬 위치, 곡 안의 역할)을 반대 근거로 함께 제시해야 한다.
- 다른 선행곡에서 온 공통 출처 가능성은 사건 맥락의 “공통 출처” 범주에 해당한다. 음악 근거와 분리해 다룬다.

## 주의
영국 법원의 사실 판단이다. 이 카드는 “Shape of You”가 들어 있는 평가 쌍과 곡 하나를 공유한다(쌍 자체는 다르다). strict 정책에서는 검색에서 빠진다.
