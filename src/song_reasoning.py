"""Evidence-linked whole-song arguments, distinct from human similarity gold."""
import copy
import re

from .claims import VERDICTS
from .evidence import FACTOR_NAMES,digest

FACTOR_EN={"pitch_intervals":"melodic interval contour","rhythm":"onset/rhythm pattern","harmony":"chroma/harmonic pattern",
           "accompaniment_bass":"accompaniment/bass contour","melody":"melody","timbre":"timbre"}
GLOBAL_FACTORS=("whole_song","analysis_reliability","reference_corpus","phrase_structure")
LANGUAGES={"ko_ko":("ko","ko"),"en_ko":("en","ko"),"en_en":("en","en")}


def fact_catalog(payload,language="ko"):
    """The same facts/IDs/measurements in both languages; prose is not gold."""
    facts=[]
    def add(eid,factor,role,predicate,ko,en,data,priority=1):
        facts.append(dict(evidence_ids=[eid],factor=factor,role=role,predicate=predicate,
            statement=ko if language=="ko" else en,data=data,review_priority=priority))
    whole=payload["whole_song"];scan=whole["scan"]
    add("G001","whole_song","limits","analysis_scope",
        "전체 곡에서 분석된 범위와 모델에 제시된 대응 구간을 구분해야 합니다.",
        "The analyzed extent of each full song must be distinguished from the displayed matched excerpts.",
        dict(songs={s:{k:v for k,v in whole["songs"][s].items() if k!="structure"} for s in ("a","b")},
             scan_status=scan["status"]),3)
    add("G002","whole_song","limits","retrieved_extent",
        "대응 후보의 중복을 합친 범위는 검색 결과의 범위이며 곡 전체의 음악적 유사성을 입증하지 않습니다.",
        "The union of retrieved match intervals describes retrieval extent, not established musical similarity across the songs.",
        whole["returned_candidate_extent"],3)
    add("G003","whole_song","limits","pattern_inventory",
        "겹치는 창과 반복 출현을 독립적인 음악 패턴 여러 개로 세면 안 됩니다. 패턴 수는 예측 요약의 근사치입니다.",
        "Overlapping windows and repeated occurrences must not be counted as independent musical ideas. Pattern counts are proxy estimates.",
        whole["pattern_inventory"],2)
    add("G004","analysis_reliability","limits","analyzer_uncertainty",
        "음악 분석기의 정확도와 유사도 기준이 검증되지 않아 예측의 일치를 실제 음악의 확정적 일치로 확대할 수 없습니다.",
        "Analyzer accuracy and similarity thresholds are unvalidated; matching predictions cannot establish matching musical content.",
        dict(status="not_validated",calibration="uncalibrated",score_definition=payload["score_definition"]),3)
    densities=[v["candidate_density"] for v in scan.get("factors",{}).values() if v.get("candidate_density") is not None]
    if densities and max(densities)>.8:
        add("G005","analysis_reliability","limits","nonspecific_retrieval",
            "많은 창 쌍에서 높은 점수가 발생해 위치를 구별하는 힘이 약할 수 있습니다. 넓은 후보 범위를 광범위한 곡 유사성으로 단정하기 어렵습니다.",
            "Many window pairs receive high scores, which may indicate weak localization. Broad retrieval alone cannot establish broad song similarity.",
            dict(factors=scan["factors"],density_descriptor_threshold=.8,threshold_role="diagnostic_not_human_verdict"),3)
    elif scan["status"]!="all_pairs_scanned":
        add("G005","analysis_reliability","limits","incomplete_scan",
            "보존된 후보만으로는 전곡의 대응 분포나 다른 구간의 차이를 확인할 수 없습니다.",
            "Saved candidates alone cannot establish the full-song match distribution or differences elsewhere.",
            dict(status=scan["status"]),3)
    common=whole["reference_commonness"]
    if common["status"]=="reference_proxy_only":
        add("G006","reference_corpus","limits","reference_recurrence",
            "참조 원곡에서 이 예측 패턴이 얼마나 반복됐는지는 확인할 수 있지만, 대중음악 전반에서 흔하거나 독창적인지 입증한 것은 아닙니다.",
            "Recurrence of this proxy pattern can be measured in the identified reference originals; it does not establish general commonness or originality.",
            common,2)
    else:
        add("G006","reference_corpus","limits","commonness_unknown",
            "비교 코퍼스 근거가 없어 이 패턴이 흔하거나 독창적이라고 판단할 수 없습니다.",
            "Without reference-corpus evidence, the pattern cannot be called common or distinctive.",
            common,2)
    structures={s:whole["songs"][s]["structure"] for s in ("a","b")}
    add("G007","phrase_structure","limits","structure_context_only",
        "구조 기능 라벨은 곡 안에서의 맥락이며 같은 라벨 자체는 음악 내용의 유사성 근거가 아닙니다.",
        "Section labels supply context within each song; sharing a label does not establish matching musical content.",
        structures,1)
    if whole["retrieved_candidates"]>whole["displayed_candidates"]:
        add("G008","whole_song","limits","details_omitted",
            "세부 입력은 대표 후보 일부이므로 생략된 후보가 없거나 음악적으로 다르다고 추론할 수 없습니다.",
            "Detailed input includes only representative candidates; omitted candidates cannot be assumed absent or dissimilar.",
            dict(retrieved=whole["retrieved_candidates"],displayed=whole["displayed_candidates"]),2)
    for e in payload["evidence"]:
        for factor,obs in e.get("temporal_comparison",{}).items():
            if e["factors"].get(factor,{}).get("status")=="unavailable":continue
            if obs["status"]!="available":continue
            if obs.get("degenerate_flat_contour"):
                add(e["evidence_id"],factor,"limits","degenerate_contour",
                    "예측 음정 흐름이 거의 변하지 않아 이 요약만으로 움직이는 선율·저음 패턴의 대응을 판단하기 어렵습니다.",
                    "The predicted contour is flat, limiting what these summaries can establish about melodic or bass movement.",
                    dict(a=e["a"],b=e["b"],temporal=obs),2)
                continue
            match=obs["derived_agreement"]>=obs["interpretation_threshold"]
            name=FACTOR_NAMES[factor];en=FACTOR_EN[factor]
            add(e["evidence_id"],factor,"supports" if match else "limits",
                "temporal_correspondence" if match else "temporal_counterevidence",
                f"이 구간의 예측된 {name} 시간순 요약에서 대응이 관찰됩니다. 음표 단위의 확정적 일치는 아닙니다." if match else
                f"이 구간의 예측된 {name} 시간순 요약에는 차이가 있습니다. 다른 요소의 높은 점수와 함께 고려해야 합니다.",
                f"The ordered predicted {en} summaries correspond in this excerpt; this is not a verified note-level match." if match else
                f"The ordered predicted {en} summaries differ in this excerpt; this counterevidence must be weighed against high scores in other factors.",
                dict(a=e["a"],b=e["b"],temporal=obs,raw_cosine=e["factors"][factor]["raw_cosine"],
                     provenance=e["factors"][factor]["provenance"]),2 if match else 3)
        missing=[f for f,v in e["factors"].items() if v["status"]=="unavailable" and f!="phrase_structure"]
        if missing:
            add(e["evidence_id"],"analysis_reliability","insufficient","missing_factor_information",
                "이 구간에서 누락된 요소는 낮은 유사도로 취급할 수 없으며 해당 요소의 비교를 보류해야 합니다.",
                "Missing factors in this excerpt are unknown, not low similarity, and their comparison must be withheld.",
                dict(factors=missing),2)
        if e["alignment"]["matched_windows"]>=2:
            add(e["evidence_id"],"whole_song","supports","continuing_alignment",
                "여러 대응 창이 시간 순서대로 이어져 단일 창의 우연한 높은 점수보다 긴 구간의 대응을 검토할 수 있습니다.",
                "Several matched windows continue in temporal order, allowing examination of a longer passage rather than a single high-scoring window.",
                dict(a=e["a"],b=e["b"],windows=e["alignment"]["matched_windows"]),2)
    return facts


def selected_facts(payload,max_claims=10):
    facts=fact_catalog(payload)
    supports=[f for f in facts if f["role"]=="supports"]
    opposing=[f for f in facts if f["predicate"]=="temporal_counterevidence"]
    global_limits=[f for f in facts if f["evidence_ids"][0].startswith("G")]
    # Reserve room for contrast/scope, never fill every slot with high scores.
    continuation=[f for f in supports if f["predicate"]=="continuing_alignment"]
    musical=[f for f in supports if f["predicate"]!="continuing_alignment"]
    chosen=[]
    for f in musical[:2]+continuation[:1]+opposing[:2]+sorted(global_limits,key=lambda f:-f["review_priority"]):
        if f not in chosen:chosen.append(f)
        if len(chosen)>=max_claims:break
    return chosen


def song_response_schema(payload,max_claims=10):
    facts=fact_catalog(payload);ids=list(dict.fromkeys(i for f in facts for i in f["evidence_ids"]))
    factors=list(dict.fromkeys(f["factor"] for f in facts));predicates=list(dict.fromkeys(f["predicate"] for f in facts))
    cids=[f"C{i:03}" for i in range(1,max_claims+1)]
    refs=dict(type="array",items=dict(type="string",enum=cids),maxItems=max_claims)
    return dict(type="object",properties=dict(
        claims=dict(type="array",maxItems=max_claims,items=dict(type="object",properties=dict(
            claim_id=dict(type="string",enum=cids),evidence_ids=dict(type="array",items=dict(type="string",enum=ids),minItems=1,maxItems=1),
            factor=dict(type="string",enum=factors),role=dict(type="string",enum=["supports","limits","insufficient"]),
            predicate=dict(type="string",enum=predicates),statement=dict(type="string",minLength=1,maxLength=240)),
            required=["claim_id","evidence_ids","factor","role","predicate","statement"],additionalProperties=False)),
        reasoning=dict(type="object",properties=dict(
            primary_claim_ids=refs,counter_claim_ids=refs,limitation_claim_ids=refs,
            conclusion_scope=dict(type="string",enum=["local_candidates","distributed_candidates","undetermined"]),
            weighing=dict(type="string",minLength=1,maxLength=650)),
            required=["primary_claim_ids","counter_claim_ids","limitation_claim_ids","conclusion_scope","weighing"],additionalProperties=False),
        verdict=dict(type="string",enum=list(VERDICTS)),
        explanation=dict(type="string",minLength=1,maxLength=1400)),
        required=["claims","reasoning","verdict","explanation"],additionalProperties=False)


def validate_song_response(value,payload):
    errors=[];checked=[]
    def error(code,detail=None):errors.append(dict(code=code,detail=detail))
    if not isinstance(value,dict) or set(value)!={"claims","reasoning","verdict","explanation"}:
        return dict(valid=False,automatic_errors=[dict(code="song_response_fields")],claims=[],human_review_required=True)
    facts=fact_catalog(payload)
    allowed={(tuple(f["evidence_ids"]),f["factor"],f["role"],f["predicate"]):f for f in facts}
    claims=value["claims"];seen={};referenced=set()
    if not isinstance(claims,list):claims=[];error("claims_not_array")
    for c in claims:
        before=len(errors)
        required={"claim_id","evidence_ids","factor","role","predicate","statement"}
        if not isinstance(c,dict) or set(c)!=required:error("claim_fields");continue
        cid=c["claim_id"]
        if not isinstance(cid,str) or not re.fullmatch(r"C\d{3}",cid) or cid in seen:error("claim_id",cid);continue
        seen[cid]=c
        if not isinstance(c["evidence_ids"],list):error("evidence_ids_type",cid);continue
        key=(tuple(c["evidence_ids"]),c["factor"],c["role"],c["predicate"])
        if key not in allowed:error("unsupported_fact_binding",cid)
        if not isinstance(c["statement"],str) or not c["statement"].strip():error("empty_statement",cid)
        checked.append(dict(claim_id=cid,supported=len(errors)==before))
    reasoning=value["reasoning"]
    keys={"primary_claim_ids","counter_claim_ids","limitation_claim_ids","conclusion_scope","weighing"}
    if not isinstance(reasoning,dict) or set(reasoning)!=keys:error("reasoning_fields");reasoning={}
    for field,roles in (("primary_claim_ids",{"supports"}),("counter_claim_ids",{"limits"}),("limitation_claim_ids",{"limits","insufficient"})):
        refs=reasoning.get(field,[])
        if not isinstance(refs,list):error("reasoning_refs_type",field);continue
        if len(set(refs))!=len(refs):error("duplicate_reasoning_ref",field)
        for cid in refs:
            referenced.add(cid)
            if cid not in seen:error("unknown_reasoning_claim",cid)
            elif seen[cid]["role"] not in roles:error("reasoning_role_mismatch",cid)
    support=[c for c in seen.values() if c["role"]=="supports"]
    if support and not reasoning.get("primary_claim_ids"):error("support_not_weighed")
    if any(f["predicate"]=="temporal_counterevidence" for f in facts):
        if not any(c["predicate"]=="temporal_counterevidence" for c in seen.values() if c["claim_id"] in reasoning.get("counter_claim_ids",[])):
            error("important_counterevidence_omitted")
    predicates={c["predicate"] for c in seen.values() if c["claim_id"] in referenced}
    if "analyzer_uncertainty" not in predicates:error("analyzer_limit_not_weighed")
    if not predicates&{"analysis_scope","retrieved_extent"}:error("whole_song_scope_omitted")
    if reasoning.get("conclusion_scope") not in {"local_candidates","distributed_candidates","undetermined"}:error("conclusion_scope")
    if reasoning.get("conclusion_scope")=="distributed_candidates" and payload["whole_song"]["scan"]["status"]!="all_pairs_scanned":
        error("broad_scope_without_full_scan")
    if value["verdict"] not in VERDICTS:error("verdict_label")
    if value["verdict"]=="high_similarity" and (not support or reasoning.get("conclusion_scope")=="undetermined"):
        error("high_verdict_without_supported_scope")
    if value["verdict"]=="insufficient_evidence" and support:
        # A local correspondence can coexist with withholding a WHOLE-SONG
        # judgment. Require an explicit, cited evidence limitation instead of
        # rejecting every qualified abstention merely because supports exist.
        limitation_ids=set(reasoning.get("limitation_claim_ids",[]))
        qualified={cid for cid,c in seen.items() if cid in limitation_ids and c["predicate"] in
            {"analyzer_uncertainty","incomplete_scan","missing_factor_information","nonspecific_retrieval"}}
        written=set(re.findall(r"C\d{3}",str(reasoning.get("weighing",""))))
        if reasoning.get("conclusion_scope")!="undetermined" or not qualified.intersection(written):
            error("unqualified_abstention_with_support")
    if not isinstance(reasoning.get("weighing"),str) or not reasoning.get("weighing","").strip():error("missing_weighing")
    written_refs=set(re.findall(r"C\d{3}",str(reasoning.get("weighing",""))))
    for field in ("primary_claim_ids","counter_claim_ids","limitation_claim_ids"):
        refs=reasoning.get(field,[])
        if isinstance(refs,list) and refs and not written_refs.intersection(refs):error("unlinked_written_argument",field)
    text=value["explanation"]
    if not isinstance(text,str) or not text.strip():error("empty_explanation");text=""
    lang=payload.get("language_mode","ko_ko")
    for content,expected,field in ((text,LANGUAGES[lang][1],"explanation_language"),
            (str(reasoning.get("weighing","")),LANGUAGES[lang][0],"reasoning_language")):
        prose=re.sub(r"[CEG]\d{3}","",content)
        hangul=len(re.findall("[가-힣]",prose));latin=len(re.findall("[A-Za-z]",prose))
        if expected=="ko" and hangul<5:error(field)
        if expected=="en" and (latin<15 or hangul/max(1,hangul+latin)>.05):error(field)
    cited=set(re.findall(r"C\d{3}",text+" "+str(reasoning.get("weighing",""))))
    if not cited<=set(seen):error("unknown_prose_claim")
    # General commonness/originality is NEVER warranted by our small proxy bank.
    if re.search(r"(?:흔한|독창적인|희귀한)\s*(?:패턴|진행)(?:입니다|이다)|(?:a|the)\s+(?:common|unique|rare)\s+(?:pattern|progression)",text,re.I):
        error("unqualified_commonness_claim")
    return dict(valid=not errors,automatic_errors=errors,claims=checked,
        human_review_required=["musical salience","logical adequacy of weighing","omitted important evidence",
                               "unwarranted generalization","natural-language factual accuracy","persuasiveness"],
        semantic_accuracy=None,logical_adequacy=None,explanation_overclaiming=None)


def draft_song_response(payload):
    """Reviewable factual reasoning proposal, NOT a human judgment label."""
    analysis_lang,output_lang=LANGUAGES[payload.get("language_mode","ko_ko")]
    chosen=selected_facts(payload)
    translated={(tuple(f["evidence_ids"]),f["factor"],f["predicate"]):f for f in fact_catalog(payload,analysis_lang)}
    claims=[]
    for i,f in enumerate(chosen):
        local=translated[(tuple(f["evidence_ids"]),f["factor"],f["predicate"])]
        claims.append(dict(claim_id=f"C{i+1:03}",**{k:local[k] for k in ("evidence_ids","factor","role","predicate","statement")}))
    positive=[c["claim_id"] for c in claims if c["role"]=="supports"]
    contrary=[c["claim_id"] for c in claims if c["predicate"]=="temporal_counterevidence"]
    limits=[c["claim_id"] for c in claims if c["role"] in ("limits","insufficient") and c["predicate"]!="temporal_counterevidence"]
    def refs(values):return ", ".join(values)
    matched=list(dict.fromkeys(FACTOR_NAMES.get(c["factor"],"대응의 지속성") for c in claims if c["role"]=="supports"))
    different=list(dict.fromkeys(FACTOR_NAMES.get(c["factor"],c["factor"]) for c in claims if c["predicate"]=="temporal_counterevidence"))
    matched_en=list(dict.fromkeys(FACTOR_EN.get(c["factor"],"continuing alignment") for c in claims if c["role"]=="supports"))
    different_en=list(dict.fromkeys(FACTOR_EN.get(c["factor"],c["factor"]) for c in claims if c["predicate"]=="temporal_counterevidence"))
    support_text=(f"예측된 {', '.join(matched)}의 시간순 흐름이 함께 대응해 해당 구간을 검토할 근거가 있습니다({refs(positive)})." if positive else
                  "지금 제시된 정보에서는 신뢰할 수 있는 음악 패턴의 대응을 확정하기 어렵습니다.")
    counter_text=(f"반면 {', '.join(different)}의 예측 흐름은 달라, 다른 요소의 일치만으로 동일한 음악 전개라고 볼 수 없습니다({refs(contrary)})." if contrary else
                  "반대 근거가 제시되지 않았다는 사실을 다른 구간도 같다는 증거로 삼지는 않습니다.")
    limit_text=f"전곡의 분석 범위와 검색 후보의 범위는 구분해야 하며, 분석 정확도도 검증되지 않았습니다({refs(limits)})."
    conclusion=("따라서 관찰된 대응은 추가 검토할 수 있지만, 곡 전체의 음악적 유사성을 확정하는 결론은 제한합니다." if positive else
                "따라서 자료의 가용성과 분석 품질을 먼저 확인하고 전체 곡에 대한 판단은 보류합니다.")
    support_en=(f"The ordered predicted {', '.join(matched_en)} correspond, giving a reason to examine those passages ({refs(positive)})." if positive else
                "The supplied information does not establish reliable correspondence of musical patterns.")
    counter_en=(f"The predicted {', '.join(different_en)} differ, so correspondence in other factors cannot establish the same musical development ({refs(contrary)})." if contrary else
                "The absence of supplied counterevidence does not establish that other passages also match.")
    limit_en=f"Full-song analysis extent must be distinguished from retrieved candidate extent, and analyzer accuracy is unvalidated ({refs(limits)})."
    conclusion_en=("The observed passages therefore merit review, while a conclusion of overall musical similarity remains unestablished." if positive else
                   "Data availability and analyzer quality should be checked before reaching a whole-song judgment.")
    ko=" ".join((support_text,counter_text,limit_text,conclusion));en=" ".join((support_en,counter_en,limit_en,conclusion_en))
    return dict(claims=claims,reasoning=dict(primary_claim_ids=positive,counter_claim_ids=contrary,limitation_claim_ids=limits,
        conclusion_scope="undetermined",weighing=ko if analysis_lang=="ko" else en),
        verdict="review" if positive else "insufficient_evidence",explanation=ko if output_lang=="ko" else en)


def reasoning_messages(payload):
    analysis_lang,output_lang=LANGUAGES[payload.get("language_mode","ko_ko")]
    ko="""두 곡의 전체 분석 근거를 종합해 추가 검토에 필요한 음악적 유사성을 판단하세요.
점수의 기준 이상/이하를 나열하는 답은 충분하지 않습니다. 어떤 음악 정보가 대응하고 무엇이 다른지,
대응의 범위·지속성·반복과 서로 독립적인 패턴의 수를 검토하세요. 분석 범위와 검색 후보 범위를 혼동하지 마세요.
가장 중요한 지지·반대·제한 주장을 선택하고 reasoning에서 claim_id로 인용해 서로 비교하고 결론을 제한한 이유를 설명하세요.
같은 구조 라벨은 맥락입니다. 없는 정보는 낮은 유사성이 아닙니다. 미검증 예측을 실제 음표/코드 정답으로 말하지 마세요.
참조 코퍼스가 없으면 흔함·독창성을 주장하지 마세요. 참조 프록시 빈도를 음악 전반의 빈도로 확대하지 마세요.
JSON 필드는 claims, reasoning, verdict, explanation입니다. 주장과 종합 논거를 논리적으로 연결하고
explanation에는 중요한 대응, 반대 근거, 전곡으로 확대할 수 있는 범위와 최종 판단을 자연스러운 한국어 문단으로 쓰세요.
음악적 판단은 자동 기준을 넘어선 검토 과제이며 확실하지 않은 결론은 유보하세요. 표절 여부는 판단하지 않습니다."""
    en="""Assess the musical similarity of the TWO FULL SONGS for further review using the supplied analysis.
Listing scores above/below a threshold is insufficient. Compare ordered musical patterns, sustained matches,
repetitions, distinct proxy patterns, factor disagreements, missing information, and reliability.
Distinguish analyzed song extent, retrieved candidate extent, and established musical correspondence.
Select material supporting, counter, and limiting claims. Cite their claim_id values in reasoning and explain
WHY the evidence is weighed that way and WHY the conclusion has the stated scope.
Section labels are context only. Missing is not dissimilar. Predictions are not verified note/chord transcriptions.
Do not invent commonness or originality. Proxy recurrence in a named reference corpus is not general musical prevalence.
Return JSON with claims, reasoning, verdict, explanation. The final paragraph must synthesize the correspondence,
counterevidence, scope across the songs, and conclusion rather than repeating a score rubric.
Do not adjudicate plagiarism. Keep uncertainty explicit."""
    facts=copy.deepcopy([{k:v for k,v in f.items() if k!="review_priority"} for f in fact_catalog(payload,analysis_lang)])
    # Raw ordered frames/events remain in evidence_input and source reports.
    # The prompt gets explicitly counted samples, never an unmarked crop.
    for fact in facts:
        temporal=fact.get("data",{}).get("temporal",{})
        if len(temporal.get("direction_pairs",[]))>8:
            pairs=temporal.pop("direction_pairs")
            temporal["direction_pairs_display_sample"]=pairs[:4]+pairs[-4:]
            temporal["direction_pairs_total"]=len(pairs)
            from collections import Counter
            temporal["direction_pair_counts"]={str(k):v for k,v in Counter(tuple(p) for p in pairs).items()}
    def display_windows(windows):
        count=len(windows)
        chosen=windows if count<=2 else [windows[0],windows[-1]]
        result=[]
        for window in chosen:
            temporal=window["temporal"]
            seq=temporal.get("sequence",[])
            # Each original interval/reference is retained in the display.
            seq=seq if len(seq)<=6 else [seq[int(i)] for i in __import__("numpy").linspace(0,len(seq)-1,6)]
            profile=[]
            for item in seq:
                shown={k:item[k] for k in ("time","pitch_interval","bass_interval","onset_strength",
                                          "beat_strength","chord_root","chord_quality") if k in item}
                if item.get("chroma"):
                    shown["chroma_top3"]=[dict(pitch_class=i,strength=item["chroma"][i]) for i in
                        sorted(range(len(item["chroma"])),key=lambda i:-item["chroma"][i])[:3]]
                profile.append(shown)
            events={}
            for name in ("onsets","melody_onsets","bass_onsets"):
                event=temporal.get(name,{})
                times=event.get("times_seconds",[])
                rel=event.get("relative_inter_onset_durations",[])
                events[name]=dict(status=event.get("status","unavailable"),event_count=len(times),
                    displayed_times=times if len(times)<=8 else times[:4]+times[-4:],
                    displayed_relative_durations=rel if len(rel)<=8 else rel[:4]+rel[-4:],
                    beat_status=event.get("beat_normalized",{}).get("status","unavailable"))
            result.append(dict(interval=window["interval"],sequence_display=profile,
                               interval_reference="relative change against previous ORIGINAL bin, not adjacent displayed sample",
                               events=events,
                               source=window.get("provenance",{})))
        return dict(total_windows=count,displayed_windows=len(result),
                    sampling="first and last aligned windows; full ordered evidence is retained in report",windows=result)
    # Preserve inspectable ordered profiles, with full provenance in evidence_input.
    excerpts=[]
    for e in payload["evidence"]:
        excerpts.append(dict(evidence_id=e["evidence_id"],a=e["a"],b=e["b"],
            raw_scores={f:v["raw_cosine"] for f,v in e["factors"].items()},
            ordered_music={s:display_windows(e["ordered_music"][s]) for s in ("a","b")},
            aligned_windows=e["alignment"]["matched_windows"],structure_context=e["structure_context"]))
    content=dict(scope=dict(scan_status=payload["whole_song"]["scan"]["status"],
        durations={s:payload["whole_song"]["songs"][s]["duration_seconds"] for s in ("a","b")},
        coverage_fact="G002",pattern_inventory_fact="G003",reliability_fact="G004",
        full_details_retained_in_report=True),facts=facts,excerpts=excerpts,
                 analysis_language=analysis_lang,final_explanation_language=output_lang)
    prompt=ko if analysis_lang=="ko" else en
    prompt+="\nClaims and reasoning language: "+analysis_lang+". Final explanation language: "+output_lang+"."
    import json
    return [{"role":"system","content":[{"type":"text","text":prompt}]},
            {"role":"user","content":[{"type":"text","text":json.dumps(content,ensure_ascii=False,separators=(",",":"))}]}]


def project_song_response(value):
    ids=list(dict.fromkeys(i for c in value["claims"] for i in c["evidence_ids"] if i.startswith("E")))
    return dict(judgment=value["verdict"],evidence_ids=ids,explanation=value["explanation"],
                global_evidence_ids=list(dict.fromkeys(i for c in value["claims"] for i in c["evidence_ids"] if i.startswith("G"))))
