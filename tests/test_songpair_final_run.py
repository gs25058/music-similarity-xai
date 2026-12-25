import json
from types import SimpleNamespace

import numpy as np

from scripts.explain.songpair_qwen import mask_titles, mismatch_draw, read_progress, report
from src.explain.reasoning import draft_response, messages
from tests.test_reasoning_v2 import payload


def make_pairs(n=63):
    return {k: dict(a=f"a{k}", b=f"b{k}") for k in range(1, n + 1)}


def test_first_ten_mismatches_equal_the_earlier_draw():
    pairs = make_pairs()
    rng, keys, old = np.random.default_rng(0), sorted(pairs), []
    for key in rng.choice(keys, size=10, replace=False):
        old.append((int(key), int(rng.choice([k for k in keys if k != key]))))
    new = mismatch_draw(pairs, 63, 0)
    assert new[:10] == old and mismatch_draw(pairs, 10, 0) == old
    assert len(new) == 63 and len({a for a, _ in new}) == 63


def test_added_mismatches_never_join_annotated_partners():
    pairs = make_pairs(20)
    pairs[2] = dict(a="a1", b="b2")  # one original with two annotated counterparts
    related = {(q["a"], q["b"]) for q in pairs.values()}
    assert all((pairs[a]["a"], pairs[b]["b"]) not in related for a, b in mismatch_draw(pairs, 20, 0)[10:])


def test_masked_titles_do_not_reach_the_prompt():
    p = payload()
    p["songs"] = dict(a=dict(title="Stairway", seconds=1), b=dict(title="Taurus", seconds=2))
    text = json.dumps(messages(mask_titles(p)), ensure_ascii=False)
    assert "Stairway" not in text and "Taurus" not in text and "곡 A" in text and p["songs"]["a"]["title"] == "Stairway"


def test_report_reads_a_resumed_run(tmp_path):
    p = payload()
    good = draft_response(p)
    bad = {**good, "explanation": "유사도는 987입니다."}

    def row(cid, resp, ok):
        return json.dumps(
            dict(
                case_id=cid,
                success=ok,
                result=resp if ok else None,
                validation=dict(automatic_errors=[]),
                attempts=[dict(response=resp, validation=dict(valid=ok))],
                metadata=dict(case_seconds=1.0),
            )
        )

    (tmp_path / "progress_0.jsonl").write_text(
        row("x", good, True) + "\n" + row("y", bad, False) + "\n" + '{"case_id": "z", '
    )
    assert {r["case_id"] for r in read_progress(tmp_path)} == {"x", "y"}
    cases = [
        dict(
            case_id="x", kind="annotated_pair", relation="plag", payload=p, evaluation_only=dict(annotations=[[50, 90]])
        ),
        dict(case_id="y", kind="mismatched_pair", relation=None, payload=p, evaluation_only=dict(annotations=[])),
    ]
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    report(SimpleNamespace(cases=tmp_path / "cases.json", out_dir=tmp_path))
    s = json.loads((tmp_path / "report.json").read_text())["summary"]
    assert s["annotated_plag"]["with_number_not_in_input"] == 0 and s["mismatched"]["with_number_not_in_input"] == 1
    assert s["localisation"]["primary_claims_cite_annotated_passage"] == 1
