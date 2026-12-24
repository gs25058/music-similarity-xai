"""songpair_synthesis_v3: Qwen reads several measurements together instead of restating them one by one.

In songpair_reasoning_v2 every fact arrived already interpreted ("supports" / "limits") and the grade followed
from counting roles, so the explanation could only repeat the input. Here
- facts are plain measurements without a role, and relations *between* the matched passages are measured too
  (same transposition, repeated counterpart, harmony at the same place, shared note run);
- a short list of general listening knowledge (``KNOWLEDGE``) is given, the same for every pair;
- the model must write findings that each join two or more kinds of facts with one piece of knowledge, weigh
  "same melody" against "coincidence", and only then grade and explain.

The knowledge list was written by Claude and has not been reviewed by a musicologist. The relation facts were
chosen after the v2 results on the same SMP pairs had been seen, so gains on SMP are exploratory.
"""
import json
import math
import re
from collections import Counter

from .claims import VERDICTS

PROTOCOL = "songpair_synthesis_v3"
NAMES = ("도", "도#", "레", "레#", "미", "파", "파#", "솔", "솔#", "라", "라#", "시")
MIN_MOTIF_NOTES = 4
ARMS = {  # name: (relation facts shown, thinking before the answer, transposition relation reversed)
    "think": (True, True, False),  # primary arm, fixed before any v3 output existed
    "direct": (True, False, False),
    "flip": (True, False, True),  # compared with "direct": does the reading follow the relation between passages?
    "nocontext": (False, False, False),
}
# Both were read closely while this protocol was designed, so they are used for trying the prompt and are left
# out of every reported number.
DEV_CASES = ("pair08", "pair27", "mismatch09", "mismatch20")
RELATION_KINDS = ("same_place_harmony", "same_place_accompaniment", "shared_notes", "transposition_agreement", "counterparts")
SONG_A_ONLY = ("song_a_part",)

KNOWLEDGE = dict(
    K1="같은 노래를 조만 바꿔 부르면 떨어져 있는 구간들도 모두 같은 반음만큼 옮겨진다. 우연히 비슷한 구간들은 옮겨진 폭이 서로 다르기 쉽다.",
    K2="원곡에서 되풀이되는 가락이 상대 곡의 여러 곳과 맞으면, 후렴처럼 곡을 대표하는 가락끼리 대응할 수 있다. 되풀이된다는 사실만으로는 두 곡이 비슷하다는 근거가 되지 않는다.",
    K3="많은 노래가 같은 코드 진행을 쓴다. 화성만 비슷한 것은 약한 근거이고, 가락이 맞는 바로 그 자리에서 화성도 맞으면 두 근거가 서로를 뒷받침한다.",
    K4="가락은 맞는데 화성과 반주가 다르면 편곡을 새로 한 경우일 수도 있고, 짧은 가락이 우연히 겹친 경우일 수도 있다. 겹친 음이 길고 드물수록 우연으로 보기 어렵다.",
    K5="음계를 차례로 오르내리는 짧은 가락은 서로 무관한 노래에도 흔하다.",
    K6="여러 구간이 고르게 대응하면 곡 전체를 다시 부른 경우에 가깝고, 한 구간만 뚜렷하면 일부만 닮은 경우에 가깝다.",
    K7="보컬 분리나 음높이 추적이 틀리면 옮겨진 폭이 구간 안에서 흔들리고 대응이 끊긴다. 그런 구간의 일치는 덜 믿어야 한다.",
)


# ---- measurements between passages (pure functions; the server builder calls them) -------------------------

def folded_steps(notes):
    """[(step, index of the note reached)] with repeated pitches dropped and octaves folded to -5..6."""
    out, last = [], None
    for i, n in enumerate(notes):
        if last is not None and n["pitch"] != last:
            step = ((n["pitch"]-last+5) % 12)-5
            if step:
                out.append((step, i))
        last = n["pitch"]
    return out


def shared_motif(notes_a, notes_b):
    """Longest run of identical melodic steps in both note lists, whatever the transposition. ``None`` if too short."""
    a, b = folded_steps(notes_a), folded_steps(notes_b)
    best, end = 0, None
    row = [0]*(len(b)+1)
    for i in range(1, len(a)+1):
        new = [0]*(len(b)+1)
        for j in range(1, len(b)+1):
            if a[i-1][0] == b[j-1][0]:
                new[j] = row[j-1]+1
                if new[j] > best:
                    best, end = new[j], (i, j)
        row = new
    if best+1 < MIN_MOTIF_NOTES:
        return None
    i, j = end
    steps = [s for s, _ in a[i-best:i]]

    def notes_of(notes, moves, stop):
        reached = [k for _, k in moves[stop-best:stop]]
        return [notes[reached[0]-1]]+[notes[k] for k in reached]
    na, nb = notes_of(notes_a, a, i), notes_of(notes_b, b, j)
    return dict(notes=best+1, steps=steps, names_a=[NAMES[n["pitch"] % 12] for n in na], names_b=[NAMES[n["pitch"] % 12] for n in nb],
                a_start=round(float(na[0]["start"]), 1), b_start=round(float(nb[0]["start"]), 1), scale_like=scale_like(steps),
                shift=(nb[0]["pitch"]-na[0]["pitch"]) % 12, excess=round(motif_excess(best, [x for x, _ in a], [x for x, _ in b]), 2))


def motif_excess(length, steps_a, steps_b):
    """Run length against what chance gives for note lists of this size: length*ln(1/q) - ln(m*n), where q is the
    probability that two random steps of these songs are equal. Longer passages share longer runs by chance."""
    ca, cb = Counter(steps_a), Counter(steps_b)
    q = sum(ca[s]*cb[s] for s in ca)/(len(steps_a)*len(steps_b))
    return length*math.log(1/min(q, .999))-math.log(len(steps_a)*len(steps_b))


def scale_like(steps):
    """Only stepwise motion in one direction."""
    return all(1 <= abs(s) <= 2 for s in steps) and len({s > 0 for s in steps}) == 1


def overlap(x, y):
    """Shared time as a share of the shorter span."""
    return max(0., min(x[1], y[1])-max(x[0], y[0]))/max(1e-9, min(x[1]-x[0], y[1]-y[0]))


def transposition_agreement(passages):
    """(largest number of passages with one transposition, that transposition)."""
    shifts = [p["b_transposition_semitones"] for p in passages]
    if not shifts:
        return 0, None
    best = max(sorted(set(shifts), key=abs), key=lambda s: sum((s-t) % 12 == 0 for t in shifts))
    return sum((best-t) % 12 == 0 for t in shifts), best


def flip_transposition(payload):
    """The same case with only the transposition relation reversed (all equal <-> all different).

    Shared notes are moved along so that the facts stay consistent with each other. ``None`` if there are fewer
    than two passages.
    """
    passages, context = payload["passages"], payload["context"]
    n = len(passages)
    if n < 2:
        return None
    count, best = transposition_agreement(passages)
    targets = [best+d for d in (0, 3, -4)][:n] if count == n else [best]*n
    out = json.loads(json.dumps(payload))
    for p, t in zip(out["passages"], targets):
        t = (t+5) % 12-5
        move = t-p["b_transposition_semitones"]
        p["b_transposition_semitones"] = t
        m = out["context"]["passages"].get(p["evidence_id"], {}).get("motif")
        if m:
            m["names_b"] = [NAMES[(NAMES.index(x)+move) % 12] for x in m["names_b"]]
            m["shift"] = (m["shift"]+move) % 12
    count, best = transposition_agreement(out["passages"])
    by_count = context["transposition"].get("p_by_count", {})
    out["context"]["transposition"].update(count=count, semitones=best, p=by_count.get(str(count)))
    return out


def counterparts(passages):
    """Pairs of passages where one place in a song matches two separate places in the other."""
    a_to_many, b_to_many = [], []
    for i, p in enumerate(passages):
        for q in passages[i+1:]:
            if overlap(p["a"], q["a"]) >= .5 and overlap(p["b"], q["b"]) < .2:
                a_to_many.append((p["evidence_id"], q["evidence_id"]))
            elif overlap(p["b"], q["b"]) >= .5 and overlap(p["a"], q["a"]) < .2:
                b_to_many.append((p["evidence_id"], q["evidence_id"]))
    return a_to_many, b_to_many


# ---- facts shown to the model ------------------------------------------------------------------------------

def how_rare(p):
    """Frequency words instead of a p-value: the model should reason about it, not quote it."""
    if p is None:
        return "무관한 곡과 비교한 값은 없음"
    if p <= .05:
        return "무관한 곡 쌍에서는 드문 수준"
    if p <= .2:
        return "무관한 곡 쌍에서도 가끔 나오는 수준"
    return "무관한 곡 쌍에서도 흔한 수준"


def spell(names, most=12):
    return "-".join(names[:most])+(" 이하 생략" if len(names) > most else "")


def part_of_song(span, seconds):
    x = (span[0]+span[1])/2/max(seconds, 1)
    return "앞부분" if x < 1/3 else "가운데" if x < 2/3 else "뒷부분"


def move_ko(k):
    return "조가 같음" if k % 12 == 0 else f"곡 B가 {abs(k)}반음 {'높음' if k > 0 else '낮음'}"


def build_facts(payload, relations=True):
    """[{id, kind, passage, statement}] of plain measurements; ``relations=False`` hides the relation facts."""
    pair, passages, songs = payload["pair"], payload["passages"], payload["songs"]
    context = payload.get("context") if relations else None
    out = []

    def add(kind, statement, passage=None):
        out.append(dict(id=f"F{len(out)+1:02}", kind=kind, passage=passage, statement=statement))
    for f, name in (("melody", "가락"), ("harmony", "화성"), ("accompaniment_bass", "반주와 베이스")):
        add(f"whole_{f}", f"곡 전체로 본 {name}의 일치: {how_rare(pair[f]['p'])}.")
    for n, e in enumerate(passages, 1):
        name, eid = f"구간 {n}", e["evidence_id"]
        steady = "구간 안에서 일정함" if e["transposition_consistency"] >= .8 else "구간 안에서 흔들림"
        add("passage_melody", f"{name}: 곡 A {e['a'][0]:.0f}~{e['a'][1]:.0f}초({part_of_song(e['a'], songs['a']['seconds'])})와 "
            f"곡 B {e['b'][0]:.0f}~{e['b'][1]:.0f}초({part_of_song(e['b'], songs['b']['seconds'])})의 가락이 대응함. "
            f"{move_ko(e['b_transposition_semitones'])}, 이 폭은 {steady}. 이어진 길이는 {how_rare(e.get('run_net_p'))}.", eid)
        rep, rare = e["salience"].get("repetitions", 0), e["rarity"]
        text = f"{name}의 곡 A 쪽 성질: " + (f"곡 안에서 {rep}번 더 되풀이됨" if rep else "곡 안에서 되풀이되지 않음")
        if rare.get("status") == "available":
            q = rare["heldout_percentile"]
            text += f", 음의 흐름은 {'드문 편' if q >= 75 else '보통' if q >= 40 else '흔한 편'}"
        add("song_a_part", text+".", eid)
        c = (context or {}).get("passages", {}).get(eid)
        if c:
            for key, label in (("harmony", "화성"), ("accompaniment", "반주와 베이스")):
                if key in c:
                    add(f"same_place_{key}", f"{name}의 바로 그 자리에서 {label}의 일치: {how_rare(c[key]['p'])}.", eid)
            m = c.get("motif")
            if m:
                same = "" if m["names_a"] == m["names_b"] else f"(곡 B에서는 {spell(m['names_b'])})"
                add("shared_notes", f"{name}에서 두 곡이 똑같은 음 간격으로 움직인 가장 긴 부분: 곡 A {m['a_start']:.0f}초의 "
                    f"{spell(m['names_a'])}{same}, {m['notes']}음. "
                    f"이 부분의 음높이 차이는 구간 전체의 옮겨진 폭과 {'같음' if (m['shift']-e['b_transposition_semitones']) % 12 == 0 else '다름'}. "
                    f"{'한 방향으로 차례로 움직이는 음계형. ' if m['scale_like'] else ''}이 길이는 {how_rare(m.get('p'))}.", eid)
            elif "motif" in c:
                add("shared_notes", f"{name}에서는 똑같은 음 간격으로 이어지는 음이 {MIN_MOTIF_NOTES}개 이상 나오지 않음(자동 채보 기준).", eid)
    if context and passages:
        t = context["transposition"]
        total = len(passages)
        text = ("비교할 구간이 하나뿐이라 옮겨진 폭을 견줄 수 없음" if total < 2 else
                f"{total}개 구간의 옮겨진 폭이 모두 같음({move_ko(t['semitones'])})" if t["count"] == total else
                f"{total}개 구간 중 {t['count']}개의 옮겨진 폭이 같음" if t["count"] >= 2 else "구간마다 옮겨진 폭이 서로 다름")
        add("transposition_agreement", f"{text}."+(f" 이런 정도의 일치는 {how_rare(t.get('p'))}." if total > 1 else ""))
        number = {e["evidence_id"]: n for n, e in enumerate(passages, 1)}
        many = [("A", "B", x) for x in context["a_to_many"]]+[("B", "A", x) for x in context["b_to_many"]]
        if many:
            text = " ".join(f"구간 {number[x[0]]}과 구간 {number[x[1]]}은 곡 {one}의 같은 부분이 곡 {two}의 서로 다른 두 곳과 맞은 것임."
                            for one, two, x in many)
        else:
            text = "구간들은 두 곡의 서로 다른 부분에서 나온 대응임."
        if total > 1:
            add("counterparts", text)
    add("reliability", "분석기는 완전하지 않음. 특히 일부만 닮은 곡은 놓치거나 잘못 짚는 일이 있음.")
    add("rhythm", "리듬과 가사는 재지 못했음.")
    return out


SYSTEM = """당신은 두 노래의 측정 결과를 받아, 사람 검토자에게 “이 결과들을 함께 보면 무엇을 알 수 있는가”를 설명하는 음악 분석가입니다.
검토자는 측정값 목록을 이미 보고 있습니다. 목록을 다시 읽어 주는 설명은 쓸모가 없습니다. 서로 다른 사실을 이어서, 하나만 볼 때는 알 수 없는 해석을 내놓으세요.

입력
- facts: 자동 분석으로 잰 사실입니다. 하나하나는 약한 단서이며, 유리한지 불리한지는 적혀 있지 않습니다.
- knowledge: 음악을 해석할 때 쓰는 일반 지식입니다. 이 두 노래에 대한 정보가 아닙니다.

생각하는 순서
1. findings: 종류가 다른 사실을 두 개 이상 묶고, 알맞은 지식을 하나 골라 추론을 쓰세요. 서로 뒷받침하는 사실뿐 아니라 서로 어긋나는 사실도 찾아, 왜 어긋나는지 가능한 까닭을 쓰세요.
2. same_melody_facts와 chance_facts: “두 노래가 같은 가락을 공유한다”와 “우연히 겹쳤거나 분석이 틀렸다” 중 각 사실이 어느 쪽과 더 잘 맞는지 나누세요. 어느 쪽도 아니면 넣지 마세요. 곡 A만의 성질은 두 곡이 비슷하다는 근거가 아닙니다.
3. verdict: 두 설명을 견주어 고르세요. 사실의 개수를 세지 말고 서로 얼마나 맞물리는지를 보세요.
   high_similarity: 서로 다른 종류의 사실이 같은 가락의 공유를 함께 가리키고, 우연으로 설명하기 어렵다.
   review: 같은 가락을 가리키는 사실들이 서로 이어지지만, 빠지거나 어긋나는 사실도 있다.
   low_similarity: 우연히 겹친 것으로 충분히 설명된다.
   insufficient_evidence: 사실들이 크게 엇갈리거나 믿기 어려워 어느 쪽으로도 말하기 어렵다.
4. listen_first: 사람이 먼저 들어 볼 구간의 번호 하나와, 거기서 무엇을 들으면 두 설명 중 어느 쪽인지 가릴 수 있는지를 쓰세요.
5. explanation: 검토자에게 주는 글입니다. 네 문장에서 일곱 문장으로 쓰세요. 첫 문장은 종합한 결론, 그다음은 그렇게 본 까닭(사실들이 어떻게 맞물리는지), 다른 설명이 가능한 이유, 마지막은 확인할 점입니다.

글쓰기 규칙
- explanation과 inference에는 F01이나 K1 같은 번호, high_similarity 같은 등급 이름, 통계 용어를 쓰지 마세요. 사실을 음악의 말로 풀어 쓰세요.
- 숫자는 들어 볼 시각이나 반음 수처럼 꼭 필요한 것만, 입력에 있는 값으로 쓰세요.
- 입력에 없는 사실(가수, 장르, 가사, 발표 시기, 코드 이름)을 지어내지 마세요. 짐작은 짐작이라고 쓰세요.
- 표절인지 아닌지는 판단하지 마세요.

아래 모양의 JSON 하나만, 이 순서대로 출력하세요.
{"findings":[{"fact_ids":["F..","F.."],"knowledge_id":"K.","inference":"..."}],"same_melody_facts":["F.."],"chance_facts":["F.."],"verdict":"...","listen_first":{"passage":"1","what_to_check":"..."},"explanation":"..."}"""


def messages(payload, relations=True):
    facts = [dict(id=f["id"], statement=f["statement"]) for f in build_facts(payload, relations)]
    user = dict(facts=facts, knowledge=[dict(id=k, text=v) for k, v in KNOWLEDGE.items()])
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "text", "text": json.dumps(user, ensure_ascii=False, indent=0)}]}]


def response_schema(payload, relations=True):
    facts = build_facts(payload, relations)
    ids = [f["id"] for f in facts]
    text = lambda n: dict(type="string", minLength=1, maxLength=n)
    refs = lambda lo, hi: dict(type="array", items=dict(type="string", enum=ids), minItems=lo, maxItems=hi)
    obj = lambda **p: dict(type="object", properties=p, required=list(p), additionalProperties=False)
    finding = obj(fact_ids=refs(2, 4), knowledge_id=dict(type="string", enum=list(KNOWLEDGE)), inference=text(300))
    passages = [str(n) for n in range(1, len(payload["passages"])+1)] or ["0"]  # ASCII keeps the constrained decoder simple
    return obj(findings=dict(type="array", items=finding, minItems=2, maxItems=4), same_melody_facts=refs(0, 6), chance_facts=refs(0, 6),
               verdict=dict(type="string", enum=list(VERDICTS)),
               listen_first=obj(passage=dict(type="string", enum=passages), what_to_check=text(240)), explanation=text(1200))


# ---- automatic checks --------------------------------------------------------------------------------------

NUMBER = re.compile(r"(?<![A-Za-z0-9#.])\d+(?:\.\d+)?")
LABEL = re.compile(r"(?<![A-Za-z0-9])(?:F\d{2}|K\d|E00\d|p\s*(?:값|=)|review|[a-z]+_[a-z_]+)(?![A-Za-z0-9])")  # Hangul counts as \w, so \b would miss "F03을"
ACCUSATION = re.compile(r"표절(?:입니다|이다|로 판단|로 볼 수 있|이 맞|에 해당|했|한 것)")
SENTENCE = re.compile(r"(?<=[.?!])\s+")


def unsupported_numbers(text, payload, relations=True):
    """Numbers that are not in the facts. Counts up to four ("세 구간", "2개") need no source; m분 s초 is read as seconds."""
    given = {float(x) for f in build_facts(payload, relations) for x in NUMBER.findall(f["statement"])}
    for m in re.finditer(r"(\d+)분\s*(\d+)초", text):
        if float(int(m[1])*60+int(m[2])) in given:
            text = text.replace(m[0], " ")
    return sorted({x for x in NUMBER.findall(text) if float(x) not in given and float(x) > 4})


def _grams(text):
    t = re.sub(r"[^가-힣]", "", text)
    return {t[i:i+3] for i in range(len(t)-2)}


def restating_share(explanation, statements):
    """Share of sentences mostly made of the wording of one input statement (Hangul 3-gram containment >= 0.5).

    A crude, wording-level measure: it finds copied text, not missing insight.
    """
    sources = [_grams(s) for s in statements]
    sentences = [g for g in (_grams(s) for s in SENTENCE.split(explanation.strip())) if g]
    if not sentences:
        return None
    return sum(max((len(g & s)/len(g) for s in sources), default=0) >= .5 for g in sentences)/len(sentences)


def validate(value, payload, relations=True):
    """Automatic contract. It cannot tell whether an inference is musically right; people rate that."""
    fields = {"findings", "same_melody_facts", "chance_facts", "verdict", "listen_first", "explanation"}
    if not isinstance(value, dict) or set(value) != fields:
        return dict(valid=False, errors=[dict(code="response_fields")])
    facts = {f["id"]: f for f in build_facts(payload, relations)}
    errors = []
    error = lambda code, detail=None: errors.append(dict(code=code, detail=detail))
    try:
        cited = [i for x in value["findings"] for i in x["fact_ids"]]+value["same_melody_facts"]+value["chance_facts"]
        for i in sorted(set(cited)-set(facts)):
            error("unknown_fact", i)
        for n, x in enumerate(value["findings"], 1):
            if len({facts[i]["kind"] for i in x["fact_ids"] if i in facts}) < 2:
                error("finding_joins_one_kind_of_fact", n)
            if x["knowledge_id"] not in KNOWLEDGE:
                error("unknown_knowledge", x["knowledge_id"])
        same = [facts[i]["kind"] for i in value["same_melody_facts"] if i in facts]
        prose = " ".join([x["inference"] for x in value["findings"]]+[value["listen_first"]["what_to_check"], value["explanation"]])
    except (TypeError, KeyError, AttributeError):
        return dict(valid=False, errors=[dict(code="response_fields")])
    if any(k in SONG_A_ONLY for k in same):
        error("song_a_property_used_as_similarity")
    for i in sorted(set(value["same_melody_facts"]) & set(value["chance_facts"])):
        error("fact_on_both_sides", i)
    if value["verdict"] not in VERDICTS:
        error("unknown_verdict")
    elif value["verdict"] in ("high_similarity", "review") and not any(k not in SONG_A_ONLY for k in same):
        error("verdict_without_similarity_fact")
    for x in unsupported_numbers(prose, payload, relations):
        error("number_not_in_input", x)
    labels = sorted(set(LABEL.findall(prose)))
    if labels:
        error("internal_label_in_prose", labels[:5])
    if ACCUSATION.search(prose):
        error("plagiarism_claim")
    n = len([s for s in SENTENCE.split(value["explanation"].strip()) if s])
    if not 3 <= n <= 9:
        error("explanation_length", n)
    return dict(valid=not errors, errors=errors)


def measure(value, payload, relations=True):
    """Descriptive numbers of one response (no pass/fail)."""
    facts = {f["id"]: f for f in build_facts(payload, relations)}
    kinds = [{facts[i]["kind"] for i in x["fact_ids"] if i in facts} for x in value["findings"]]
    same = {facts[i]["kind"] for i in value["same_melody_facts"] if i in facts}
    return dict(restating_share=restating_share(value["explanation"], [f["statement"] for f in facts.values()]),
                numbers=len(NUMBER.findall(value["explanation"])), findings=len(kinds),
                findings_joining_kinds=sum(len(k) >= 2 for k in kinds), kinds_joined=len(set().union(*kinds)) if kinds else 0,
                uses_relation_fact=bool(set().union(*kinds, same) & set(RELATION_KINDS)),
                knowledge_ids=sorted({x["knowledge_id"] for x in value["findings"]}))
