---
id: CASE-US-2000-THREE-BOYS
doc_type: case_law
title: Three Boys Music Corp. v. Bolton (미국 제9연방항소법원, 2000)
short_name: Three Boys Music v. Bolton
citation: 212 F.3d 477 (9th Cir. 2000)
jurisdiction: US-9th-Cir
decision_date: "2000"  # 월일은 원문 대조 필요
works:
  - {role: plaintiff_work, title: Love Is a Wonderful Thing, artist: The Isley Brothers}
  - {role: defendant_work, title: Love Is a Wonderful Thing, artist: Michael Bolton}
outcome:
  label: infringement_verdict_affirmed
  summary_ko: 배심의 침해 평결을 유지했다.
factors: [access, independent_creation, selection_arrangement, expert_analysis, structure]
summary_ko: 차트 1위가 아닌 곡이라도 정황(피고가 원고 그룹의 팬이자 수집가)으로 접근과 무의식적 복제를 인정할 수 있고, 보호받지 못하는 다섯 요소의 조합으로 실질적 유사성을 인정한 배심 평결을 유지한 판결.
sources:
  - id: S1
    kind: primary_opinion
    title: Three Boys Music Corp. v. Bolton, 212 F.3d 477 (9th Cir. 2000) — Public.Resource.Org reporter copy
    url: https://law.resource.org/pub/us/case/reporter/F3/212/212.F3d.477.97-55154.97-55150.html
    accessed: 2026-12-21
quotes:
  - id: Q1
    source: S1
    locator: Part II.A, para 19
    text: Circumstantial evidence of reasonable access is proven in one of two ways
    verification: tool_extracted_unverified
  - id: Q2
    source: S1
    locator: Part II.A, para 20
    text: Subconscious copying has been accepted since Learned Hand embraced it in a 1924 music infringement case
    verification: tool_extracted_unverified
  - id: Q3
    source: S1
    locator: Part II.A, para 25
    text: Bolton confessed to being a huge fan of the Isley Brothers and a collector of their music.
    verification: tool_extracted_unverified
  - id: Q4
    source: S1
    locator: Part II.A, para 28
    text: That song never topped the Billboard charts or even made the top 100 for a single week.
    verification: tool_extracted_unverified
  - id: Q5
    source: S1
    locator: Part II.A, para 33
    text: we find that the jury's conclusion about access is supported by substantial evidence.
    verification: tool_extracted_unverified
  - id: Q6
    source: S1
    locator: Part II.B.1, para 37
    text: Eskelin testified that the two songs shared a combination of five unprotectible elements
    verification: tool_extracted_unverified
  - id: Q7
    source: S1
    locator: Part II.B, para 34
    text: require a lower standard of proof of substantial similarity when a high degree of access is shown
    verification: tool_extracted_unverified
  - id: Q8
    source: S1
    locator: para 56 (disposition)
    text: AFFIRMED.
    verification: tool_extracted_unverified
provenance:
  authoring: claude_structured_from_source
  model: claude-opus-5-5
  created: 2026-12-21
  method: 판결문 사본을 웹 도구로 읽고 원문 문장을 뽑아 요약. 다섯 요소 목록은 도구 요약(의역)이라 원문 문장으로 바꿔야 한다.
review:
  status: needs_human_review
  reviewer: null
  checklist:
    - para 37의 다섯 요소 목록을 원문 문장으로 인용
    - 문단 번호가 이 사본 기준임을 확인(F.3d 쪽 번호로 바꿀지 결정)
    - 역비례 규칙은 Skidmore(2020)에서 폐기됐음을 주의 절에 유지
leakage:
  pair_links: [smp:9, yuan2023:21]
  song_links: []
related_cards: [CASE-US-2020-SKIDMORE]
---

## 사건 개요
The Isley Brothers의 곡과 같은 제목의 Michael Bolton 곡을 두고 다툰 사건이다. 배심은 침해를 인정했고 항소법원은 평결을 유지했다 [Q8].

## 쟁점과 법원 판단
- **접근 가능성.** 합리적 접근은 정황 증거로 두 가지 방식 중 하나로 입증할 수 있다 [Q1]. 원고 곡은 빌보드 차트 100위 안에 한 주도 들지 못했지만 [Q4], 피고가 원고 그룹의 열성 팬이자 음반 수집가였다는 점 [Q3] 등을 근거로 배심의 접근 인정이 충분한 증거로 뒷받침된다고 보았다 [Q5].
- **무의식적 복제.** 무의식적 복제는 1924년 음악 사건 이래 인정돼 왔다 [Q2].
- **요소의 조합.** 원고 측 전문가는 두 곡이 보호받지 못하는 다섯 요소의 조합을 공유한다고 증언했다 [Q6]. 원문 요약에 따르면 제목 훅 구절, 옮겨진 종지, 기악 음형, 벌스와 후렴의 관계, 페이드 엔딩이다(원문 대조 필요).
- **역비례 규칙.** 당시 제9순회구는 접근이 강하면 유사성 입증 기준을 낮추는 규칙을 적용했다 [Q7].

## 표절 판단 시스템에 주는 시사점
(해석: Claude 작성, 검수 필요)
- 음원 인기와 별개로 개인적 접근 경로(팬, 수집, 공동 작업)가 의거를 뒷받침할 수 있다. 이는 사건 맥락의 “접근 가능성” 항목으로 기록한다.
- 구조 요소(벌스와 후렴의 관계)가 조합의 일부로 다투어졌지만, 우리 시스템에서 구조는 맥락으로만 쓰고 점수에 더하지 않는다.

## 주의
역비례 규칙은 이후 Skidmore 전원합의체(2020)가 폐기했다. 이 카드는 SMP와 판례 40건 두 평가 세트 모두에 들어 있는 사건이라 두 세트 평가 때 검색 대상에서 빠진다.
