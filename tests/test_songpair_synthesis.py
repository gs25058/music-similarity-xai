import copy
import json
import re
from pathlib import Path
from types import SimpleNamespace

from scripts.explain import synthesis_qwen as run
from src.explain.synthesis import (
    FEEDBACK,
    build_facts,
    counterparts,
    false_same_shift,
    feedback,
    flip_transposition,
    messages,
    response_schema,
    restating_share,
    scale_like,
    shared_motif,
    transposition_agreement,
    unsupported_numbers,
    validate,
)


def notes(pitches, start=0.0):
    return [dict(start=start + i * 0.5, end=start + i * 0.5 + 0.4, pitch=p) for i, p in enumerate(pitches)]


def passage(n, a, b, shift, motif=True):
    m = (
        shared_motif(notes([60, 64, 62, 67, 65, 60], a[0]), notes([p + shift for p in (60, 64, 62, 67, 65, 60)], b[0]))
        if motif
        else None
    )
    return dict(
        evidence_id=f"E00{n}",
        a=a,
        b=b,
        b_transposition_semitones=shift,
        transposition_consistency=1.0,
        run_net_p=0.17,
        salience=dict(repetitions=2),
        rarity=dict(status="available", heldout_percentile=60),
        harmony=0.5,
        accompaniment=0.1,
        motif=m,
    )


def payload(shifts=(-2, -2, -2)):
    spans = [([49.0, 71.0], [63.0, 87.0]), ([91.0, 107.0], [22.0, 41.0]), ([49.0, 67.0], [130.0, 149.0])]
    passages = [passage(n, a, b, s) for n, ((a, b), s) in enumerate(zip(spans, shifts), 1)]
    null = dict(
        harmony=[0.1, 0.6],
        accompaniment=[0.2, 0.3],
        motif_excess=[0.0] * 30,
        transposition_count=[1] * 18 + [3] * 2,
        counterparts=[0] * 10 + [1] * 10,
    )
    return dict(
        protocol=run.PROTOCOL,
        songs=dict(a=dict(title="곡 A", seconds=244), b=dict(title="곡 B", seconds=246)),
        pair=dict(melody=dict(p=0.01), harmony=dict(p=0.9), accompaniment_bass=dict(p=0.9)),
        passages=passages,
        context=run.context_of(passages, null),
    )


def ids(p, kind):
    return [f["id"] for f in build_facts(p) if f["kind"] == kind]


def response(p):
    t, c, w = ids(p, "transposition")[0], ids(p, "counterparts")[0], ids(p, "whole_melody")[0]
    return dict(
        findings=[
            dict(
                fact_ids=[t, w],
                knowledge_id="K1",
                inference="떨어진 구간들이 같은 폭으로 옮겨져 있어 조를 바꿔 부른 노래처럼 보인다.",
            ),
            dict(
                fact_ids=[c, t],
                knowledge_id="K2",
                inference="한 가락이 상대 곡의 두 곳과 맞아 후렴끼리의 대응일 수 있다.",
            ),
        ],
        same_melody_facts=[t, w],
        chance_facts=ids(p, "whole_harmony"),
        verdict="review",
        listen_first=dict(passage="1", what_to_check="49초와 63초에서 첫 네 음의 오르내림이 같은지 들어 본다."),
        explanation="두 노래는 같은 가락을 조만 바꿔 부른 관계일 가능성이 있다. 떨어진 구간들이 똑같이 2반음 옮겨져 있기 때문이다. "
        "그러나 화성은 서로 달라 짧은 가락이 우연히 겹쳤을 여지도 남는다. 곡 A의 49초부터 함께 들어 보면 좋다.",
    )


def test_shared_motif_is_found_under_transposition_and_octave_folding():
    m = shared_motif(notes([50, 60, 64, 62, 67, 71]), notes([55, 58, 62, 60, 65, 40], 10.0))
    assert (
        m["steps"] == [4, -2, 5]
        and m["shift"] == 10
        and m["names_a"] == ["도", "미", "레", "솔"]
        and m["b_start"] == 10.5
    )
    assert shared_motif(notes([60, 62, 60]), notes([60, 62, 60])) is None  # shorter than four notes
    assert scale_like([2, 2, 1]) and not scale_like([2, -2, 1]) and not scale_like([2, 5, 1])


def test_relations_between_passages():
    p = payload()["passages"]
    assert transposition_agreement(p) == (3, -2) and transposition_agreement([]) == (0, None)
    assert (
        transposition_agreement([dict(b_transposition_semitones=s) for s in (6, -6, 1)])[0] == 2
    )  # the same pitch-class shift
    assert counterparts(p) == ([("E001", "E003")], [])


def test_facts_carry_no_role_and_the_arm_without_context_hides_relations():
    p = payload()
    full, bare = build_facts(p), build_facts(p, relations=False)
    text = json.dumps(messages(p), ensure_ascii=False)
    assert "supports" not in text and "limits" not in text and "구간 2(곡 B가 2반음 낮음)" in text
    assert {"transposition", "counterparts", "shared_notes", "same_place"} <= {f["kind"] for f in full}
    assert not {"transposition", "counterparts", "shared_notes", "same_place"} & {f["kind"] for f in bare}
    assert response_schema(p, False)["properties"]["findings"]["items"]["properties"]["fact_ids"]["items"]["enum"] == [
        f["id"] for f in bare
    ]


def test_facts_survive_missing_tracks_and_few_passages():
    p = payload()
    for row in p["context"]["passages"].values():
        row.pop("motif")
    assert not ids(p, "shared_notes")
    one = {**p, "passages": p["passages"][:1]}
    one["context"] = run.context_of(
        one["passages"], dict(harmony=[], accompaniment=[], motif_excess=[], transposition_count=[1], counterparts=[0])
    )
    none = {
        **p,
        "passages": [],
        "context": run.context_of(
            [], dict(harmony=[], accompaniment=[], motif_excess=[], transposition_count=[1], counterparts=[0])
        ),
    }
    assert not ids(one, "counterparts") and not ids(none, "transposition") and flip_transposition(one) is None
    assert response_schema(none)["properties"]["listen_first"]["properties"]["passage"]["enum"] == ["0"]


def test_reversal_changes_only_transposition_facts_and_stays_consistent():
    for shifts, count in (((-2, -2, -2), 1), ((-5, -3, 0), 3), ((6, 6, 6), 1)):
        p = payload(shifts)
        before = copy.deepcopy(p)
        q = flip_transposition(p)
        assert (
            p == before and transposition_agreement(q["passages"])[0] == count == q["context"]["transposition"]["count"]
        )
        changed = {x["kind"] for x, y in zip(build_facts(p), build_facts(q), strict=True) if x != y}
        assert changed <= {"counterparts", "shared_notes", "transposition"}
        assert all("옮겨진 폭과 같음" in f["statement"] for f in build_facts(q) if f["kind"] == "shared_notes")
        assert all(-6 <= x["b_transposition_semitones"] <= 6 for x in q["passages"])


def test_validation():
    p = payload()
    good = response(p)
    assert validate(good, p) == dict(valid=True, errors=[])

    def codes(**change):
        return {e["code"] for e in validate({**good, **change}, p)["errors"]}

    a_only = ids(p, "song_a_part")
    assert "song_a_property_used_as_similarity" in codes(same_melody_facts=a_only)
    assert "verdict_without_unusual_likeness" in codes(same_melody_facts=a_only) & codes(same_melody_facts=[]) & codes(
        same_melody_facts=ids(p, "whole_harmony"), chance_facts=[]
    )
    assert codes(same_melody_facts=[], verdict="low_similarity") == set()
    assert "fact_on_both_sides" in codes(chance_facts=good["same_melody_facts"])
    assert "finding_joins_one_kind_of_fact" in codes(
        findings=[dict(fact_ids=ids(p, "passage_melody")[:2], knowledge_id="K6", inference="가")] * 2
    )
    assert "number_not_in_input" in codes(explanation=good["explanation"] + " 곡 B의 777초도 듣는다.")
    assert "internal_label_in_prose" in codes(explanation=good["explanation"] + " F03을 참고한다.")
    assert "not_korean" in codes(explanation="The songs share a melody. It moves by two steps. Listen to song A first.")
    assert "not_korean" in codes(explanation=good["explanation"] + " 음정 scale이 닮았다.")
    assert "plagiarism_claim" in codes(explanation=good["explanation"] + " 이 곡은 표절이다.")
    assert "plagiarism_claim" not in codes(explanation=good["explanation"] + " 표절인지는 판단하지 않는다.")
    assert validate(dict(verdict="review"), p)["errors"][0]["code"] == "response_fields"


def test_numbers_and_restating():
    p = payload()
    assert unsupported_numbers("세 구간 가운데 3개, 49초, 1분 3초", p) == [] and unsupported_numbers("88%", p) == ["88"]
    facts = [f["statement"] for f in build_facts(p)]
    assert restating_share(facts[0], facts) == 1.0 and restating_share(response(p)["explanation"], facts) < 0.5


def test_report_and_sheet_on_stub_outputs(tmp_path, capsys):
    from tests.test_reasoning_v2 import payload as v2_payload

    cases, v2_cases = [], []
    for n, (kind, relation) in enumerate(
        [("annotated_pair", "plag"), ("annotated_pair", "remake"), ("mismatched_pair", None)] * 2
        + [("annotated_pair", "plag")]
    ):
        cid = "pair08" if n == 6 else f"{'mismatch' if relation is None else 'pair'}{n + 40}"
        cases.append(
            dict(
                case_id=cid,
                kind=kind,
                relation=relation,
                a="a",
                b="b",
                payload=payload((-5, -3, 0) if n % 2 else (-2, -2, -2)),
            )
        )
        v2_cases.append(dict(cases[-1], payload=v2_payload()))
    args = SimpleNamespace(
        out=tmp_path,
        cases=tmp_path / "cases_v3.json",
        v2_cases=tmp_path / "cases_v2.json",
        v2_dir=tmp_path / "v2",
        rate=6,
    )
    args.cases.write_text(json.dumps(cases))
    args.v2_cases.write_text(json.dumps(v2_cases))

    def write(folder, make):
        folder.mkdir()
        rows = [dict(case_id=c["case_id"], attempts=[dict(response=make(c), seconds=1.0, thought=None)]) for c in cases]
        (folder / "progress_0.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n{cut")

    write(
        args.v2_dir,
        lambda c: dict(verdict="low_similarity", explanation="E001 구간은 review 기준에 못 미친다. 가락 p 값이 크다."),
    )
    for arm in ("think", "think2", "think3", "direct", "nocontext"):
        write(tmp_path / arm, lambda c: response(c["payload"]))
    write(tmp_path / "flip", lambda c: dict(response(flip_transposition(c["payload"])), same_melody_facts=[]))
    run.report(args)
    out = json.loads((tmp_path / "report.json").read_text())
    assert out["arms"]["think"]["answered"] == 6  # the trial case is left out
    assert out["arms"]["think"]["passes_checks"] == 6 and out["arms"]["think"]["flags"]["mismatched"] == dict(
        flagged=2, n=2
    )
    assert out["paired"]["v2 -> think"]["detection"] == dict(n=4, only_first=0, only_second=4, p=0.125)
    assert out["reversed_transposition"]["agreeing_made_different"]["fact_moved_as_expected"] == 3
    assert out["reversed_transposition"]["different_made_agreeing"]["fact_moved_against"] == 3
    assert out["repeated_thinking"]["same_verdict_in_all"] == 6 and out["arms"]["think"]["false_same_shift"] == dict(
        cases=3, of=3
    )
    run.sheet(args)
    text = (tmp_path / "preference_rating.csv").read_text(encoding="utf-8-sig")
    assert (
        "E001" not in text
        and "v2" not in text
        and "구간 1 구간은 추가 검토 필요" in text
        and "설명 다" in text
        and "pair08" not in text
    )
    capsys.readouterr()


def test_null_rates_and_sign_test():
    null = run.null_of([payload()["passages"], [dict(passage(1, [0.0, 10.0], [0.0, 10.0], 0), motif=None)]])
    assert (
        null["transposition_count"] == [3, 1]
        and null["motif_excess"][-1] == -99.0
        and run.upper_tail(3, [1, 1, 3]) == 0.5
    )
    assert run.sign_test(0, 0) == 1.0 and abs(run.sign_test(0, 5) - 0.0625) < 1e-12


def test_retry_message_uses_words_and_covers_every_code():
    source = (Path(__file__).resolve().parents[1] / "src/explain/synthesis.py").read_text()
    codes = set(re.findall(r'error\("(\w+)"', source)) | set(re.findall(r'code="(\w+)"', source))
    assert codes - set(FEEDBACK) <= {"unknown_knowledge", "unknown_verdict"}  # excluded by the grammar
    text = feedback([dict(code="finding_joins_one_kind_of_fact", detail=3), dict(code="plagiarism_claim", detail=None)])
    assert "3번째" in text and "finding_joins" not in text


def test_false_claims_of_one_transposition_are_counted():
    def say(t):
        return dict(findings=[], explanation=t)

    different, equal = payload((-5, -3, 0)), payload()
    assert false_same_shift(say("세 구간이 일정한 반음 폭으로 옮겨져 있다."), different) == 1
    assert false_same_shift(say("세 구간의 옮겨진 폭이 서로 다르다. 가락은 짧다."), different) == 0
    assert false_same_shift(say("세 구간이 일정한 반음 폭으로 옮겨져 있다."), equal) == 0


def test_repeated_arms_differ_only_in_the_seed():
    assert len({run.seed_of("pair08", a) for a in run.REPEATS}) == 3 and run.seed_of("pair08", "direct") == 20261232
