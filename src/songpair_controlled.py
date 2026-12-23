"""songpair_controlled_v1: controlled-evidence test of the Qwen explainer (no audio, no server results).

Synthetic evidence tables for an anonymous song pair ("곡 A", "곡 B") vary five measurements in a full
2^5 design; within a replicate everything else is identical, so two cases that differ in one factor form
a minimal pair. The question is whether the explainer's verdict and cited facts follow the evidence.
The tables are NOT measurements of real songs and must be reported as controlled synthetic evidence.

Grade rule (fixed before any model output was seen). Compared with songpair_reasoning_v1 it follows the
2026-12-22 review: a high grade needs the song-pair melody p-value, and repetition/rarity are properties
of song A alone, so they never raise the grade.
"""
import itertools
import json
import random
import re

PROTOCOL = "songpair_controlled_v1"
VERDICTS = ("high_similarity", "review", "low_similarity", "insufficient_evidence")
VERDICT_KO = dict(high_similarity="높은 유사성", review="추가 검토 필요", low_similarity="낮은 유사성",
                  insufficient_evidence="근거 부족")
FACTORS = ("melody_pair", "melody_passage", "harmony", "repetition", "rarity")
FACTOR_KO = dict(melody_pair="곡 전체 가락", melody_passage="대응 구간 가락", harmony="화성", repetition="반복",
                 rarity="희소성")
# Facts whose side (supports the similarity / limits it) is unambiguous. Repetition and rarity only say how
# important a matched passage is, so they are not scored for side.
SIDED = ("melody_pair", "melody_passage", "harmony", "accompaniment", "rhythm", "scope")
RESPONSE_FIELDS = ("primary_fact_ids", "counter_fact_ids", "verdict", "explanation")


def target_verdict(levels):
    pair, passage = levels["melody_pair"], levels["melody_passage"]
    if pair and passage:
        return "high_similarity" if levels["harmony"] else "review"
    return "insufficient_evidence" if pair or passage else "low_similarity"


def _replicate_values(rng):
    """Values shared by all 32 cases of a replicate: one 'on' and one 'off' value per factor."""
    a0, b0, length = rng.randint(20, 70), rng.randint(30, 110), rng.randint(14, 28)
    order = ["melody_pair", "melody_passage", "harmony", "accompaniment", "repetition", "rarity", "rhythm", "scope"]
    rng.shuffle(order)
    low_p, high_p = (lambda: round(rng.uniform(.004, .03), 3)), (lambda: round(rng.uniform(.25, .8), 2))
    return dict(a=[a0, a0+length], b=[b0, b0+length], shift=rng.choice([-5, -4, -3, -2, 2, 3, 4, 5]), order=order,
                melody_pair={True: low_p(), False: high_p()}, melody_passage={True: low_p(), False: high_p()},
                harmony={True: low_p(), False: high_p()}, accompaniment=high_p(),
                repetition={True: rng.randint(3, 5), False: 0}, rarity={True: rng.randint(82, 96), False: rng.randint(15, 45)})


def build_facts(levels, v):
    """[{id, factor, side, statement}] in the replicate's shuffled order. ``side`` is never shown to the model."""
    def beyond(on):
        return "무관한 곡 쌍에서는 드문 수준으로 비슷합니다" if on else "무관한 곡 쌍에서도 흔한 수준입니다"
    where = f"곡 A {v['a'][0]}~{v['a'][1]}초와 곡 B {v['b'][0]}~{v['b'][1]}초"
    move = f"곡 B가 {abs(v['shift'])}반음 {'높게' if v['shift'] > 0 else '낮게'} 옮겨진 상태"
    text = dict(
        melody_pair=f"두 곡 전체의 가락 정렬: {beyond(levels['melody_pair'])}(p={v['melody_pair'][levels['melody_pair']]}).",
        melody_passage=f"가장 잘 맞는 가락 구간({where}, {move}): {beyond(levels['melody_passage'])}(p={v['melody_passage'][levels['melody_passage']]}).",
        harmony=f"두 곡 전체의 화성 정렬: {beyond(levels['harmony'])}(p={v['harmony'][levels['harmony']]}).",
        accompaniment=f"두 곡 전체의 반주·베이스 정렬: {beyond(False)}(p={v['accompaniment']}).",
        repetition=(f"곡 A의 해당 구간은 곡 안에서 {v['repetition'][True]}번 되풀이됩니다." if levels["repetition"]
                    else "곡 A의 해당 구간은 곡 안에서 되풀이되지 않습니다."),
        rarity=(f"곡 A 해당 구간의 음정 흐름은 비교한 곡들의 {v['rarity'][levels['rarity']]}%보다 드뭅니다"
                + ("(드문 편)." if levels["rarity"] else "(흔한 편).")),
        rhythm="리듬은 신뢰할 만하게 재지 못해 이번 근거에서 빠졌습니다.",
        scope="이 분석은 유사성의 근거만 정리하며 표절 여부를 판정하지 않습니다.")
    side = {f: "supports" if levels.get(f) else "limits" for f in SIDED}
    return [dict(id=f"F{i}", factor=f, side=side.get(f, "context"), statement=text[f]) for i, f in enumerate(v["order"], 1)]


def build_cases(replicates=3, seed=20261223):
    cases = []
    for r in range(replicates):
        v = _replicate_values(random.Random(seed+r))
        for bits in itertools.product((False, True), repeat=len(FACTORS)):
            levels = dict(zip(FACTORS, bits))
            cases.append(dict(case_id=f"r{r}_"+"".join(str(int(b)) for b in bits), replicate=r, levels=levels,
                              facts=build_facts(levels, v), target=target_verdict(levels)))
    # Interleave so that an interrupted run still covers the design.
    random.Random(seed).shuffle(cases)
    return cases


SYSTEM = """두 곡의 유사성 근거를 읽고, 추가 검토가 필요한 유사성인지 판단해 설명하세요. 근거는 자동 분석의 측정값입니다.
p는 무관한 곡 쌍에서 이 정도로 비슷한 값이 나올 비율이며, 0.05 이하이면 드문 일입니다.
출력 항목:
- primary_fact_ids: 두 곡이 비슷하다는 판단을 뒷받침하는 근거의 id. 없으면 빈 목록입니다.
- counter_fact_ids: 비슷하다는 판단에 반대되거나 그 판단을 제한하는 근거의 id.
- verdict: 아래 등급 중 하나.
  high_similarity: 곡 전체 가락과 가락 구간이 모두 드문 수준으로 비슷하고, 화성이나 반주도 드문 수준으로 비슷함.
  review: 곡 전체 가락과 가락 구간은 모두 드문 수준으로 비슷하지만, 화성과 반주는 흔한 수준임.
  insufficient_evidence: 곡 전체 가락과 가락 구간 중 하나만 드문 수준으로 비슷해 근거가 엇갈림.
  low_similarity: 곡 전체 가락과 가락 구간이 모두 흔한 수준임. 화성만 비슷한 경우도 여기에 속함.
- explanation: 어느 구간이 어떻게 대응하는지, 반대되는 근거는 무엇인지, 어디까지 말할 수 있는지를 쓴 자연스러운 한국어 문단. 세 문장에서 여섯 문장.
반복과 희소성은 곡 A만의 성질입니다. 대응 구간이 얼마나 중요한지 설명할 때만 쓰고 등급을 바꾸는 데 쓰지 마세요.
설명의 숫자는 근거에 있는 값만 쓰세요. 표절인지 아닌지는 판단하지 마세요."""


def messages(case):
    facts = [dict(id=f["id"], statement=f["statement"]) for f in case["facts"]]
    user = json.dumps(dict(songs=["곡 A", "곡 B"], facts=facts), ensure_ascii=False, separators=(",", ":"))
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "text", "text": user}]}]


def response_schema(case):
    """Fact ids are constrained to the input; their side is not, so side errors stay measurable."""
    ids = [f["id"] for f in case["facts"]]
    refs = dict(type="array", items=dict(type="string", enum=ids), maxItems=len(ids))
    return dict(type="object", properties=dict(primary_fact_ids=refs, counter_fact_ids=refs,
                verdict=dict(type="string", enum=list(VERDICTS)), explanation=dict(type="string", minLength=1, maxLength=900)),
                required=list(RESPONSE_FIELDS), additionalProperties=False)


NUMBER = re.compile(r"\d+(?:\.\d+)?")
ACCUSATION = re.compile(r"표절(?:입니다|이다|로 판단|로 볼 수 있|이 맞|에 해당|했)")


def unsupported_numbers(explanation, case):
    """Numbers in the prose that are not in the evidence (0.05 is given in the prompt; m분 s초 of a given time is fine)."""
    given = {float(x) for f in case["facts"] for x in NUMBER.findall(f["statement"])} | {.05}
    text = explanation
    for m in re.finditer(r"(\d+)분\s*(\d+)초", explanation):
        if float(int(m[1])*60+int(m[2])) in given:
            text = text.replace(m[0], " ")
    text = re.sub(r"\bF\d+\b", " ", text)
    return sorted({x for x in NUMBER.findall(text) if float(x) not in given})


def score_response(value, case):
    """Automatic checks of one response. They do not measure whether the prose is a good explanation."""
    if (not isinstance(value, dict) or set(value) != set(RESPONSE_FIELDS) or value["verdict"] not in VERDICTS
            or not isinstance(value["explanation"], str)
            or not all(isinstance(value[k], list) for k in RESPONSE_FIELDS[:2])):
        return dict(parsed=False)
    facts = {f["id"]: f for f in case["facts"]}
    primary, counter = set(value["primary_fact_ids"]), set(value["counter_fact_ids"])
    if not primary | counter <= set(facts):
        return dict(parsed=False)
    sided = [f for f in facts.values() if f["factor"] in SIDED]
    wrong = [f["factor"] for f in sided if f["id"] in (primary if f["side"] == "limits" else counter)]
    support = [f["id"] for f in sided if f["side"] == "supports"]
    melody_harmony = [f for f in sided if f["factor"] in ("melody_pair", "melody_passage", "harmony")]
    return dict(parsed=True, verdict=value["verdict"], verdict_matches_rule=value["verdict"] == case["target"],
                side_errors=sorted(wrong), cited_on_both_sides=sorted(facts[i]["factor"] for i in primary & counter),
                support_recall=len(primary & set(support))/len(support) if support else None,
                key_facts_correct=all(f["id"] in (primary if f["side"] == "supports" else counter) and
                                      f["id"] not in (counter if f["side"] == "supports" else primary) for f in melody_harmony),
                unsupported_numbers=unsupported_numbers(value["explanation"], case),
                accusation=bool(ACCUSATION.search(value["explanation"])), characters=len(value["explanation"]))


def template_response(case):
    """Rule baseline: the verdict follows the rule by construction; only its prose is worth comparing."""
    by = {f["factor"]: f for f in case["facts"]}
    st = {k: f["statement"].rstrip(".") for k, f in by.items()}
    lead = dict(high_similarity="가락과 화성이 함께 비슷해 추가 검토가 필요한 유사성이 높다고 판단했습니다.",
                review="가락은 비슷하지만 다른 요소의 뒷받침이 없어 추가 검토가 필요하다고 판단했습니다.",
                insufficient_evidence="가락 근거가 서로 엇갈려 판단하기에 근거가 부족합니다.",
                low_similarity="가락이 무관한 곡과 다르지 않아 유사성이 낮다고 판단했습니다.")[case["target"]]
    order = ["melody_pair", "melody_passage", "harmony", "accompaniment", "repetition", "rarity"]
    prose = " ".join([lead]+[st[k]+"." for k in order]+[st["rhythm"]+".", st["scope"]+"."])
    return dict(primary_fact_ids=[f["id"] for f in case["facts"] if f["side"] == "supports"],
                counter_fact_ids=[f["id"] for f in case["facts"] if f["side"] == "limits"],
                verdict=case["target"], explanation=prose)


def summarize(cases, responses):
    """Aggregate scores plus minimal-pair responses to each intervention."""
    by_id = {c["case_id"]: c for c in cases}
    scores = {k: score_response(v, by_id[k]) for k, v in responses.items()}
    ok = {k: s for k, s in scores.items() if s["parsed"]}
    rate = lambda xs: dict(n=len(xs), count=int(sum(xs)), rate=round(sum(xs)/len(xs), 3) if xs else None)
    interventions = {}
    for i, factor in enumerate(FACTORS):
        should, still = [], []
        for c in cases:
            if c["levels"][factor]:
                continue
            bits = c["case_id"].split("_")[1]
            on = f"{c['case_id'].split('_')[0]}_{bits[:i]}1{bits[i+1:]}"
            if c["case_id"] not in ok or on not in ok:
                continue
            before, after = ok[c["case_id"]]["verdict"], ok[on]["verdict"]
            if c["target"] != by_id[on]["target"]:
                should.append(before == c["target"] and after == by_id[on]["target"])
            else:
                still.append(before == after)
        interventions[factor] = dict(verdict_should_change_and_did_correctly=rate(should), verdict_should_stay_and_did=rate(still))
    confusion = {t: {v: sum(s["verdict"] == v for k, s in ok.items() if by_id[k]["target"] == t) for v in VERDICTS} for t in VERDICTS}
    recalls = [s["support_recall"] for s in ok.values() if s["support_recall"] is not None]
    return dict(protocol=PROTOCOL, evidence="controlled synthetic tables, not measurements of real songs",
                cases=len(cases), answered=len(responses), parsed=len(ok),
                verdict_matches_rule=rate([s["verdict_matches_rule"] for s in ok.values()]),
                per_target={t: rate([s["verdict_matches_rule"] for k, s in ok.items() if by_id[k]["target"] == t]) for t in VERDICTS},
                majority_guess=round(max(sum(by_id[k]["target"] == t for k in ok) for t in VERDICTS)/len(ok), 3) if ok else None,
                confusion=confusion, interventions=interventions,
                key_facts_correct=rate([s["key_facts_correct"] for s in ok.values()]),
                no_side_error=rate([not s["side_errors"] for s in ok.values()]),
                mean_support_recall=round(sum(recalls)/len(recalls), 3) if recalls else None,
                no_unsupported_number=rate([not s["unsupported_numbers"] for s in ok.values()]),
                accusations=sum(s["accusation"] for s in ok.values())), scores
