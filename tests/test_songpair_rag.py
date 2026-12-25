import copy
import json

import pytest

from scripts.explain.songpair_qwen import attach_knowledge
from src.explain.rag_context import LOCAL_SMP, build_queries, corpus_state, local_smp_registry, retrieve
from src.explain.rag_corpus import load_cards, retrievable
from src.explain.reasoning import (
    CHUNK_ID_RE,
    draft_response,
    fact_catalog,
    messages,
    response_schema,
    validate_response,
)


def payload(title_a="A", title_b="B", mel_p=0.01, share=0.8, reps=3, pct=80, harmony_p=0.5):
    rel = dict(validation={}, threshold={}, rarity_corpus={}, rhythm={})
    return dict(
        protocol="songpair_reasoning_v1",
        songs=dict(a=dict(title=title_a), b=dict(title=title_b)),
        pair=dict(melody=dict(p=mel_p), harmony=dict(p=harmony_p), accompaniment_bass=dict(p=0.6)),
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


def with_knowledge(p, **kw):
    p = copy.deepcopy(p)
    p["knowledge"], p["rag_meta"] = retrieve(p, fact_catalog(p), **kw)
    return p


needs_smp = pytest.mark.skipif(not LOCAL_SMP.exists(), reason="local SMP csv not present")

# Our SMP pairs whose disputes have a case card in rag/cards (HF release titles).
SMP_CASES = {
    32: "CASE-US-2018-WILLIAMS-GAYE",
    33: "CASE-US-2020-SKIDMORE",
    34: "CASE-US-1976-BRIGHT-TUNES",
    40: "CASE-US-2022-GRAY",
    57: "CASE-US-2000-THREE-BOYS",
}


@needs_smp
@pytest.mark.parametrize("pair_number,card_id", sorted(SMP_CASES.items()))
def test_evaluation_pair_never_retrieves_its_own_card(pair_number, card_id):
    a, b = local_smp_registry()[f"smp_hf:{pair_number}"]
    cards = corpus_state()["cards"]
    # Even the deployment policy drops the card about the pair being judged.
    assert card_id not in {c["id"] for c in retrievable(cards, "none", query_works=[a, b])}
    for policy in ("strict", "pair", "none"):
        for p in (payload(a, b), payload(a, b, mel_p=0.6, share=0.1, reps=0, pct=10, harmony_p=0.01)):
            k = with_knowledge(p, policy=policy, k=10)
            assert all(not x["chunk_id"].startswith(card_id + "#") for x in k["knowledge"])
            assert all(card_id not in x["text"] for x in k["knowledge"])  # nor a concept chunk citing it


@needs_smp
def test_strict_pool_drops_cards_for_our_smp_release():
    # The card registry (GitHub SMP) misses Taurus / Stairway to Heaven; the merged registry catches it.
    plain = {c["id"] for c in retrievable(load_cards(), "strict")}
    merged = {c["id"] for c in retrievable(corpus_state()["cards"], "strict")}
    assert "CASE-US-2020-SKIDMORE" in plain and "CASE-US-2020-SKIDMORE" not in merged
    assert not set(SMP_CASES.values()) & merged
    for _ in range(3):
        k = with_knowledge(payload(), k=10)
        assert not any(cid in x["text"] for x in k["knowledge"] for cid in SMP_CASES.values())


def test_query_depends_only_on_music_facts():
    a, b = payload("Song One", "Song Two"), payload("Other", "Titles")
    b["evaluation_only"] = dict(annotations=[[1, 2]])
    ka, kb = with_knowledge(a, policy="none"), with_knowledge(b, policy="none")
    assert ka["rag_meta"]["queries"] == kb["rag_meta"]["queries"]
    assert build_queries(fact_catalog(payload(mel_p=0.6, share=0.1))) != build_queries(fact_catalog(payload()))
    assert "Song One" not in json.dumps(ka["rag_meta"]["queries"], ensure_ascii=False)


def test_off_mode_keeps_baseline_prompt_and_schema():
    p = payload()
    cases = [dict(case_id="x", kind="annotated_pair", payload=p)]
    assert attach_knowledge(cases, "off") is cases
    assert "knowledge_ids" not in response_schema(p)["properties"]["reasoning"]["properties"]
    assert "knowledge" not in messages(p)[1]["content"][0]["text"]


def test_schema_and_prompt_only_offer_retrieved_chunks():
    p = with_knowledge(payload())
    ids = [x["chunk_id"] for x in p["knowledge"]]
    assert ids and all(CHUNK_ID_RE.fullmatch(i) for i in ids)
    schema = response_schema(p)["properties"]["reasoning"]
    assert schema["properties"]["knowledge_ids"]["items"]["enum"] == ids and "knowledge_ids" in schema["required"]
    user = json.loads(messages(p)[1]["content"][0]["text"])
    assert [x["chunk_id"] for x in user["knowledge"]] == ids
    assert all(not e.startswith(("CASE", "DOC", "CONCEPT")) for f in user["facts"] for e in f["evidence_ids"])
    assert "rag_meta" not in messages(p)[1]["content"][0]["text"]


def test_validator_rejects_knowledge_not_in_input():
    p = with_knowledge(payload())
    ids = [x["chunk_id"] for x in p["knowledge"]]
    good = draft_response(p)
    good["reasoning"]["knowledge_ids"] = ids[:1]
    out = validate_response(good, p)
    assert out["valid"] and out["knowledge_cited"] == ids[:1]
    bad = copy.deepcopy(good)
    bad["reasoning"]["knowledge_ids"] = ["CONCEPT-NOT-RETRIEVED#1"]
    assert "unknown_knowledge_citation" in {e["code"] for e in validate_response(bad, p)["automatic_errors"]}
    prose = copy.deepcopy(good)
    prose["explanation"] += " CASE-US-2020-SKIDMORE#2에 따르면"
    assert "unknown_knowledge_citation" in {e["code"] for e in validate_response(prose, p)["automatic_errors"]}
    bare = copy.deepcopy(good)
    bare["reasoning"]["weighing"] += " CASE-US-2020-SKIDMORE 참고"
    assert not validate_response(bare, p)["valid"]
    missing = copy.deepcopy(good)
    del missing["reasoning"]["knowledge_ids"]
    assert "knowledge_ids_missing" in {e["code"] for e in validate_response(missing, p)["automatic_errors"]}


def test_validator_rejects_knowledge_when_retrieval_off():
    p = payload()
    r = draft_response(p)
    assert validate_response(r, p)["valid"]
    r["explanation"] += " CONCEPT-EVIDENCE-WEIGHING-RULES#1"
    assert "knowledge_citation_without_retrieval" in {e["code"] for e in validate_response(r, p)["automatic_errors"]}


def test_reviewed_only_and_unreviewed_flag():
    p = with_knowledge(payload(), reviewed_only=True)
    assert p["knowledge"] == [] and not p["rag_meta"]["uses_unreviewed_knowledge"]
    assert response_schema(p)["properties"]["reasoning"]["properties"]["knowledge_ids"]["maxItems"] == 0
    q = with_knowledge(payload())
    assert q["rag_meta"]["uses_unreviewed_knowledge"] and len(q["rag_meta"]["cards_sha256"]) == 64


def test_nonstrict_policy_is_refused_on_evaluation_cases():
    cases = [dict(case_id="x", kind="annotated_pair", payload=payload())]
    with pytest.raises(SystemExit):
        attach_knowledge(cases, "none")
    assert attach_knowledge(cases, "none", allow_nonstrict_eval=True)[0]["payload"]["rag_meta"]["policy"] == "none"
    assert "knowledge" not in cases[0]["payload"]  # the input cases are not mutated
