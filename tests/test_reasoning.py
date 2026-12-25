import copy

from src.explain.reasoning import draft_response, fact_catalog, messages, response_schema, validate_response


def payload(mel_p=0.01, share=0.8, reps=3, pct=80):
    rel = dict(validation={}, threshold={}, rarity_corpus={}, rhythm={})
    return dict(
        protocol="songpair_reasoning_v1",
        songs=dict(a=dict(title="A"), b=dict(title="B")),
        pair=dict(melody=dict(p=mel_p), harmony=dict(p=0.5), accompaniment_bass=dict(p=0.6)),
        passages=[
            dict(
                evidence_id="E001",
                a=[10, 30],
                b=[40, 60],
                windows_above_unrelated_q95=share,
                salience=dict(repetitions=reps),
                rarity=dict(status="available", heldout_percentile=pct),
            )
        ],
        reliability=rel,
    )


def test_catalog_roles_follow_measurements():
    roles = {(f["evidence_ids"][0], f["factor"]): f["role"] for f in fact_catalog(payload())}
    assert roles[("P001", "melody")] == "supports" and roles[("P002", "harmony")] == "limits"
    assert roles[("E001", "melody")] == "supports" and roles[("E001", "rarity")] == "supports"
    weak = {
        (f["evidence_ids"][0], f["factor"]): f["role"]
        for f in fact_catalog(payload(mel_p=0.4, share=0.1, reps=0, pct=20))
    }
    assert weak[("P001", "melody")] == "limits" and weak[("E001", "salience")] == "limits"


def test_draft_is_valid_and_schema_lists_ids():
    p = payload()
    assert validate_response(draft_response(p), p)["valid"]
    ids = response_schema(p)["properties"]["claims"]["items"]["properties"]["evidence_ids"]["items"]["enum"]
    assert {"P001", "E001", "G005"} <= set(ids)
    assert messages(p)[1]["content"][0]["text"].startswith("{")


def test_validator_rejects_unbound_and_overreaching_claims():
    p = payload()
    r = draft_response(p)
    bad = copy.deepcopy(r)
    bad["claims"][0]["role"] = "supports" if bad["claims"][0]["role"] != "supports" else "limits"
    assert "unsupported_fact_binding" in [e["code"] for e in validate_response(bad, p)["automatic_errors"]]
    only_melody = copy.deepcopy(r)
    only_melody["claims"] = [c for c in r["claims"] if c["factor"] in ("melody", "scope")]
    keep = {c["claim_id"] for c in only_melody["claims"]}
    for k in ("primary_claim_ids", "counter_claim_ids", "limitation_claim_ids"):
        only_melody["reasoning"][k] = [i for i in r["reasoning"][k] if i in keep]
    only_melody["verdict"] = "high_similarity"
    assert "high_verdict_needs_melody_and_another_factor" in [
        e["code"] for e in validate_response(only_melody, p)["automatic_errors"]
    ]
    no_scope = copy.deepcopy(r)
    no_scope["claims"] = [c for c in r["claims"] if c["evidence_ids"] != ["G005"]]
    for k in ("primary_claim_ids", "counter_claim_ids", "limitation_claim_ids"):
        no_scope["reasoning"][k] = [i for i in r["reasoning"][k] if i in {c["claim_id"] for c in no_scope["claims"]}]
    assert "scope_claim_missing" in [e["code"] for e in validate_response(no_scope, p)["automatic_errors"]]
