"""Whole-song argument coverage, overreach checks and independent human rubric."""
from collections import Counter

from .evidence import digest
from .song_reasoning import fact_catalog,validate_song_response

RATING_FIELDS=("important_evidence_coverage","logical_adequacy","musical_salience","persuasiveness","translation_fidelity")


def auto_priority_facts(payload):
    """Review priorities, not expert gold about musical salience."""
    facts=fact_catalog(payload)
    needed=[f for f in facts if f["predicate"] in ("analysis_scope","analyzer_uncertainty")]
    byfactor={}
    for f in facts:
        if f["predicate"]=="temporal_counterevidence":byfactor.setdefault(f["factor"],f)
    return needed+list(byfactor.values())


def fact_key(f):
    return (tuple(f["evidence_ids"]),f["factor"],f["role"],f["predicate"])


def measure_response(response,payload):
    try:validation=validate_song_response(response,payload)
    except (TypeError,KeyError,ValueError):
        validation=dict(valid=False,automatic_errors=[dict(code="malformed_response_types")],claims=[])
    value=response if isinstance(response,dict) else {}
    chosen={fact_key(c) for c in value.get("claims",[]) if isinstance(c,dict) and
            all(k in c for k in ("evidence_ids","factor","role","predicate"))}
    needed=auto_priority_facts(payload);keys={fact_key(f) for f in needed}
    visible=[f for f in needed if f["predicate"]=="temporal_counterevidence"]
    reasoning=value.get("reasoning",{}) if isinstance(value.get("reasoning"),dict) else {}
    referred=set(sum([v for k,v in reasoning.items() if k.endswith("_claim_ids") and isinstance(v,list)],[]))
    cited=[c for c in value.get("claims",[]) if isinstance(c,dict) and c.get("claim_id") in referred]
    weighed={fact_key(c) for c in cited if all(k in c for k in ("evidence_ids","factor","role","predicate"))}
    return dict(validation=validation,automatic_priority_coverage=len(keys&chosen)/len(keys) if keys else None,
        automatically_prioritized_facts=len(keys),omitted_auto_priority_facts=[dict(evidence_ids=f["evidence_ids"],factor=f["factor"],predicate=f["predicate"]) for f in needed if fact_key(f) not in chosen],
        counterevidence_coverage=sum(fact_key(f) in weighed for f in visible)/len(visible) if visible else None,
        visible_counterevidence_factors=len(visible),
        scope_overreach_detected=any(e["code"] in ("broad_scope_without_full_scan","high_verdict_without_supported_scope","unqualified_commonness_claim") for e in validation["automatic_errors"]),
        human=dict(semantic_accuracy=None,logical_adequacy=None,persuasiveness=None,overclaiming=None),
        interpretation="Automatic coverage/contract checks; not human semantic or judgment accuracy")


def validate_human_review(review,result):
    if review.get("review_status")!="human_approved":return False
    if not review.get("reviewer"):raise ValueError("Human review needs an identified reviewer")
    if review["response_sha256"]!=digest(result["attempts"][-1]["raw_response"]):raise ValueError("Reviewed response changed")
    if review["input_sha256"]!=result["input_sha256"]:raise ValueError("Reviewed evidence changed")
    fields=[review.get(f) for f in RATING_FIELDS]
    for value in fields:
        if value is not None and (isinstance(value,bool) or not isinstance(value,int) or not 1<=value<=5):
            raise ValueError("Human ratings must be integer 1..5 or null")
    if review.get("overclaiming") is not None and not isinstance(review["overclaiming"],bool):raise ValueError("Overclaiming must be boolean/null")
    if all(v is None for v in fields) and review.get("overclaiming") is None:raise ValueError("Empty approval is not an evaluation")
    return True


def aggregate(rows,reviews=None):
    def mean(values):
        values=[v for v in values if v is not None]
        return sum(values)/len(values) if values else None
    human=[]
    if reviews:
        lookup={(r["case_id"],r["model_tag"]):r for r in reviews}
        for row in rows:
            review=lookup.get((row["case_id"],row["model_tag"]))
            if review and validate_human_review(review,row):human.append(review)
    metrics=dict(n=len(rows),valid=sum(r["measurement"]["validation"]["valid"] for r in rows),
        automatic_priority_coverage=mean([r["measurement"]["automatic_priority_coverage"] for r in rows]),
        counterevidence_coverage=mean([r["measurement"]["counterevidence_coverage"] for r in rows]),
        automatic_scope_overreach_rate=mean([r["measurement"]["scope_overreach_detected"] for r in rows]),
        errors=dict(Counter(e["code"] for r in rows for e in r["measurement"]["validation"]["automatic_errors"])),
        mean_input_tokens=mean([r["metadata"]["input_tokens"] for r in rows]),
        mean_output_tokens=mean([r["metadata"]["output_tokens"] for r in rows]),
        mean_generation_seconds=mean([sum(a["generation_seconds"] for a in r["attempts"]) for r in rows]),
        model_load_seconds=rows[0]["metadata"]["model_load_seconds"] if rows else None,
        fallback_used=0,human_reviewed_n=len(human),
        human={f:mean([r.get(f) for r in human]) for f in RATING_FIELDS},
        human_overclaiming_rate=mean([r.get("overclaiming") for r in human]),
        human_judgment_accuracy=None)
    return metrics
