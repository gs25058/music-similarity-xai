import copy

from src.explain.controlled import (
    FACTORS,
    SIDED,
    build_cases,
    messages,
    response_schema,
    score_response,
    summarize,
    target_verdict,
    template_response,
    unsupported_numbers,
)

CASES = build_cases()


def case(bits, replicate=0):
    return next(c for c in CASES if c["case_id"] == f"r{replicate}_{bits}")


def test_design_is_complete_and_minimal_pairs_differ_in_one_fact():
    assert len(CASES) == 96 and len({c["case_id"] for c in CASES}) == 96
    assert build_cases() == CASES
    base = case("00000")
    for i, factor in enumerate(FACTORS):
        other = case("".join("1" if j == i else "0" for j in range(5)))
        changed = [a["factor"] for a, b in zip(base["facts"], other["facts"]) if a["statement"] != b["statement"]]
        assert changed == [factor]


def test_rule_ignores_repetition_and_rarity_and_needs_pair_melody():
    levels = dict.fromkeys(FACTORS, True)
    assert target_verdict(levels) == "high_similarity"
    assert target_verdict({**levels, "repetition": False, "rarity": False}) == "high_similarity"
    assert target_verdict({**levels, "melody_pair": False}) == "insufficient_evidence"
    assert target_verdict({**levels, "harmony": False}) == "review"
    assert target_verdict({**levels, "melody_pair": False, "melody_passage": False}) == "low_similarity"


def test_prompt_never_reveals_side_factor_or_target():
    for c in CASES:
        user = messages(c)[1]["content"][0]["text"]
        assert '"side"' not in user and '"factor"' not in user and c["target"] not in user and c["case_id"] not in user
        assert set(response_schema(c)["properties"]["primary_fact_ids"]["items"]["enum"]) == {
            f["id"] for f in c["facts"]
        }


def test_template_passes_every_check_and_wrong_sides_are_caught():
    responses = {c["case_id"]: template_response(c) for c in CASES}
    summary, scores = summarize(CASES, responses)
    assert all(
        s["verdict_matches_rule"]
        and s["key_facts_correct"]
        and not s["side_errors"]
        and not s["unsupported_numbers"]
        and not s["accusation"]
        for s in scores.values()
    )
    for f in FACTORS:
        for v in summary["interventions"][f].values():
            assert v["count"] == v["n"]
    assert summary["interventions"]["rarity"]["verdict_should_change_and_did_correctly"]["n"] == 0
    assert summary["interventions"]["harmony"]["verdict_should_change_and_did_correctly"]["n"] == 12
    c = case("11111")
    bad = copy.deepcopy(template_response(c))
    bad["primary_fact_ids"], bad["counter_fact_ids"] = bad["counter_fact_ids"], bad["primary_fact_ids"]
    assert set(score_response(bad, c)["side_errors"]) == set(SIDED)


def test_constant_answer_scores_no_correct_changes():
    constant = {c["case_id"]: dict(template_response(c), verdict="review") for c in CASES}
    summary, _ = summarize(CASES, constant)
    assert all(v["verdict_should_change_and_did_correctly"]["count"] == 0 for v in summary["interventions"].values())
    assert summary["interventions"]["rarity"]["verdict_should_stay_and_did"]["rate"] == 1


def test_numbers_and_broken_outputs():
    c = case("11000")
    start = next(f for f in c["facts"] if f["factor"] == "melody_passage")["statement"].split("곡 A ")[1].split("~")[0]
    assert unsupported_numbers(f"곡 A {start}초부터입니다. F3 근거와 기준 0.05를 봅니다.", c) == []
    assert unsupported_numbers("유사도는 987.5입니다.", c) == ["987.5"]
    assert not score_response(None, c)["parsed"]
    assert not score_response(dict(template_response(c), primary_fact_ids=["F99"]), c)["parsed"]
