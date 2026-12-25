import copy
import json

from src.explain.rag_context import retrieve
from src.explain.reasoning import (
    draft_response,
    expand_v2,
    fact_catalog,
    facts_v2,
    messages,
    response_schema,
    unsupported_numbers,
    validate_response,
)
from src.songpair.alignment import densest_run


def payload(mel_p=0.01, share=0.8, reps=3, pct=80, protocol="songpair_reasoning_v2"):
    rel = dict(validation=dict(auc=0.8), threshold={}, rarity_corpus={}, rhythm={})
    return dict(
        protocol=protocol,
        songs=dict(a=dict(title="A"), b=dict(title="B")),
        pair=dict(melody=dict(p=mel_p), harmony=dict(p=0.5), accompaniment_bass=dict(p=0.6)),
        passages=[
            dict(
                evidence_id="E001",
                a=[48.0, 78.0],
                b=[84.0, 114.0],
                windows_above_unrelated_q95=share,
                salience=dict(repetitions=reps),
                rarity=dict(status="available", heldout_percentile=pct),
            )
        ],
        reliability=rel,
    )


def ids_by_role(p):
    f = facts_v2(p)
    return (
        [x["fact_id"] for x in f if x["role"] == "supports"],
        [x["fact_id"] for x in f if x["role"] != "supports" and x["evidence_ids"] != ["G005"]],
    )


def codes(value, p):
    return {e["code"] for e in validate_response(value, p)["automatic_errors"]}


def test_schema_offers_supports_only_in_primary_and_limits_only_in_counter():
    p = payload()
    sup, lim = ids_by_role(p)
    props = response_schema(p)["properties"]
    assert props["primary"]["items"]["properties"]["fact_id"]["enum"] == sup
    assert props["counter"]["items"]["properties"]["fact_id"]["enum"] == lim
    assert "knowledge_ids" not in props["reasoning"]["properties"]
    assert all("말뭉치" not in f["statement"] for f in facts_v2(p))
    text = messages(p)[0]["content"][0]["text"]
    assert "review: primary에 가락 지지" in text and "G001~G005" in text


def test_draft_is_valid_and_expands_with_scope_fact():
    p = payload()
    d = draft_response(p)
    assert validate_response(d, p)["valid"], validate_response(d, p)
    e = expand_v2(d, p)
    assert any(c["evidence_ids"] == ["G005"] for c in e["claims"])
    assert e["reasoning"]["primary_claim_ids"] and set(e) == {"claims", "reasoning", "verdict", "explanation"}


def test_role_and_verdict_rules():
    p = payload()
    sup, lim = ids_by_role(p)
    d = draft_response(p)
    bad = copy.deepcopy(d)
    bad["primary"].append(dict(fact_id=lim[0], statement="한계"))
    assert "fact_role_mismatch" in codes(bad, p)
    only_melody = copy.deepcopy(d)
    only_melody["primary"] = [x for x in d["primary"] if facts_v2(p)[int(x["fact_id"][1:]) - 1]["factor"] == "melody"]
    only_melody["verdict"] = "high_similarity"
    assert "high_verdict_needs_melody_and_another_factor" in codes(only_melody, p)
    low = copy.deepcopy(d)
    low["verdict"] = "insufficient_evidence"
    assert "insufficient_evidence_conflicts_with_primary_melody_support" in codes(low, p)
    weak = payload(mel_p=0.6, share=0.1, reps=0, pct=10)
    w = draft_response(weak)
    assert w["verdict"] == "low_similarity" and validate_response(w, weak)["valid"]
    w["verdict"] = "review"
    assert "review_needs_primary_melody_support" in codes(w, weak)


def test_numbers_must_come_from_input():
    p = payload(share=0.53)
    assert unsupported_numbers("48초에서 78초, 창의 53%와 0.53, 세 구간 중 2개", p) == []
    assert unsupported_numbers("정합성 0.92, 1.0 이상", p) == ["0.92"]
    d = draft_response(p)
    d["explanation"] += " 일치도는 0.92입니다."
    assert "number_not_in_input" in codes(d, p)
    d2 = draft_response(p)
    d2["explanation"] += " E001 구간과 M01 사실"  # ids are not numbers
    assert validate_response(d2, p)["valid"]


def test_v2_with_knowledge():
    p = payload()
    p["knowledge"], p["rag_meta"] = retrieve(p, fact_catalog(p), policy="none")
    kids = [k["chunk_id"] for k in p["knowledge"]]
    assert response_schema(p)["properties"]["reasoning"]["properties"]["knowledge_ids"]["items"]["enum"] == kids
    d = draft_response(p)
    d["reasoning"]["knowledge_ids"] = kids[:1]
    assert validate_response(d, p)["valid"]
    d["reasoning"]["knowledge_ids"] = ["CONCEPT-NOT-THERE#1"]
    assert "unknown_knowledge_citation" in codes(d, p)
    assert "knowledge" in json.loads(messages(p)[1]["content"][0]["text"])


def test_v1_payloads_keep_v1_protocol():
    p = payload(protocol="songpair_reasoning_v1")
    assert "claims" in response_schema(p)["properties"]
    assert "claims" in draft_response(p)


def test_densest_run_trims_long_weak_paths():
    above = [False] * 10 + [True, True, False, True, True] + [False] * 20
    assert densest_run(above)[0] == (10, 15)
    assert densest_run([False] * 5) == (None, 0)
