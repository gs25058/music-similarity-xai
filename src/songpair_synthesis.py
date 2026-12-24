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
    "think2": (True, True, False),  # the same with other seeds: thinking is sampled, so one run may be luck
    "think3": (True, True, False),
    "direct": (True, False, False),
    "flip": (True, False, True),  # compared with "direct": does the reading follow the relation between passages?
    "nocontext": (False, False, False),
}
# Both were read closely while this protocol was designed, so they are used for trying the prompt and are left
# out of every reported number.
DEV_CASES = ("pair08", "pair27", "mismatch09", "mismatch20")
RELATION_KINDS = ("same_place", "shared_notes", "transposition", "counterparts")
SONG_A_ONLY = ("song_a_part",)
KIND_KO = dict(whole_melody="곡 전체 가락", whole_harmony="곡 전체 화성", whole_accompaniment_bass="곡 전체 반주", passage_melody="구간 가락",
               shared_notes="똑같이 움직인 음", same_place="같은 자리의 화성과 반주", transposition="구간 사이 조옮김", counterparts="구간의 짝",
               song_a_part="곡 A만의 성질")

KNOWLEDGE = dict(
    K1="같은 노래를 조만 바꿔 부르면 떨어져 있는 구간들도 모두 같은 반음만큼 옮겨진다. 우연히 비슷한 구간들은 옮겨진 폭이 서로 다르기 쉽다.",
    K2="한 부분이 상대 곡의 여러 곳과 맞는 것은 후렴이 되풀이될 때도 생기고, 흔한 가락일 때도 생긴다. 옮겨진 폭까지 같아야 후렴끼리의 대응으로 볼 만하다.",
    K3="많은 노래가 같은 코드 진행을 쓴다. 화성만 닮은 것은 약한 근거이고, 가락이 닮은 바로 그 자리에서 화성도 닮으면 두 근거가 서로를 뒷받침한다.",
    K4="가락은 닮았는데 화성과 반주가 다르면 편곡을 새로 한 경우일 수도 있고, 짧은 가락이 우연히 겹친 경우일 수도 있다. 겹친 음이 길고 드물수록 우연으로 보기 어렵다.",
    K5="음계를 차례로 오르내리는 짧은 가락은 서로 무관한 노래에도 흔하다.",
    K6="여러 구간이 고르게 뚜렷이 닮으면 곡 전체를 다시 부른 경우에 가깝고, 한 구간만 뚜렷하면 일부만 닮은 경우에 가깝다.",
    K7="보컬 분리나 음높이 추적이 틀리면 옮겨진 폭이 구간 안에서 흔들리고 대응이 끊긴다. 그런 구간의 닮음은 덜 믿어야 한다.",
    K8="무관한 두 곡에서도 흔히 나오는 정도의 닮음은 여러 개가 모여도 근거가 되지 않는다.",
)
# Given with the facts but not citable: they say how to read every pair, not something about this pair.
NOTES = ("분석기는 어떤 두 곡을 넣어도 가장 비슷한 구간을 세 개까지 골라낸다. 구간이 나왔다는 것만으로는 아무 근거가 되지 않는다.",
         "“무관한 두 곡”은 서로 관계없는 노래 300쌍을 같은 방법으로 잰 값이다. 드물다고 쓴 것은 강하게 닮았다는 뜻이고, 흔하다고 쓴 것은 닮았다고 보기 어렵다는 뜻이다.",
         "검토 대상에는 서로 무관한 두 곡도 많다.",
         "분석기는 완전하지 않아 일부만 닮은 곡을 놓치기도 한다. 리듬과 가사는 재지 못했다.")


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

def level(p):
    """rare / sometimes / common among unrelated pairs, ``None`` without a reference."""
    return None if p is None else "rare" if p <= .05 else "sometimes" if p <= .2 else "common"


def likeness(p):
    """Degree and meaning in one sentence. "일치: 드문 수준" was read as a weak match in the first trial."""
    return {"rare": "뚜렷하게 닮음(무관한 두 곡이 이만큼 닮는 일은 드묾)", "sometimes": "조금 닮음(무관한 두 곡도 가끔 이만큼 닮음)",
            "common": "닮았다고 보기 어려움(무관한 두 곡도 흔히 이 정도는 됨)", None: "비교할 값이 없음"}[level(p)]


def length_ko(p):
    return {"rare": "무관한 두 곡에서는 드물 만큼 긺", "sometimes": "무관한 두 곡에서도 가끔 나오는 길이",
            "common": "무관한 두 곡에서도 흔히 나오는 길이", None: "비교할 값이 없음"}[level(p)]


def spell(names, most=12):
    return "-".join(names[:most])+(" 이하 생략" if len(names) > most else "")


def part_of_song(span, seconds):
    x = (span[0]+span[1])/2/max(seconds, 1)
    return "앞부분" if x < 1/3 else "가운데" if x < 2/3 else "뒷부분"


def move_ko(k):
    return "조가 같음" if k % 12 == 0 else f"곡 B가 {abs(k)}반음 {'높음' if k > 0 else '낮음'}"


def build_facts(payload, relations=True):
    """[{id, kind, passage, level, statement}] of plain measurements; ``relations=False`` hides the relation facts.

    ``level`` (how unusual the likeness is) is used by the checks only; the statement says the same in words.
    """
    pair, passages, songs = payload["pair"], payload["passages"], payload["songs"]
    context = payload.get("context") if relations else None
    out = []

    def add(kind, statement, passage=None, p=None):
        out.append(dict(id=f"F{len(out)+1:02}", kind=kind, passage=passage, level=level(p), statement=statement))
    for f, name in (("melody", "가락은"), ("harmony", "화성은"), ("accompaniment_bass", "반주와 베이스는")):
        add(f"whole_{f}", f"곡 전체로 보면 {name} {likeness(pair[f]['p'])}.", p=pair[f]["p"])
    for n, e in enumerate(passages, 1):
        eid, p = e["evidence_id"], e.get("run_net_p")
        move = "" if context else f" 옮겨진 폭: {move_ko(e['b_transposition_semitones'])}."  # compared across passages in one fact below
        add("passage_melody", f"구간 {n}: 곡 A {e['a'][0]:.0f}~{e['a'][1]:.0f}초({part_of_song(e['a'], songs['a']['seconds'])})와 "
            f"곡 B {e['b'][0]:.0f}~{e['b'][1]:.0f}초({part_of_song(e['b'], songs['b']['seconds'])})의 가락이 가장 비슷하다고 골라짐. "
            f"비슷함이 이어진 길이는 {length_ko(p)}.{move}", eid, p)
        c = (context or {}).get("passages", {}).get(eid)
        if not c:
            continue
        if "motif" in c:
            m = c["motif"]
            if m:
                same = "" if m["names_a"] == m["names_b"] else f", 곡 B {m['b_start']:.0f}초의 {spell(m['names_b'])}"
                add("shared_notes", f"구간 {n}에서 두 곡이 똑같은 음 간격으로 움직인 가장 긴 부분: 곡 A {m['a_start']:.0f}초의 {spell(m['names_a'])}{same}. "
                    f"{m['notes']}음이고 {length_ko(m.get('p'))}. {'한 방향으로 차례로 움직이는 음계형임. ' if m['scale_like'] else ''}"
                    f"여기서 잰 음높이 차이는 구간 {n} 전체의 옮겨진 폭과 "
                    f"{'같음' if (m['shift']-e['b_transposition_semitones']) % 12 == 0 else '어긋남'}.", eid, m.get("p"))
            else:
                add("shared_notes", f"구간 {n}에서는 두 곡이 똑같은 음 간격으로 {MIN_MOTIF_NOTES}음 이상 함께 움직인 부분이 없음(자동 채보 기준).", eid, 1.)
        ps = [c[k]["p"] for k in ("harmony", "accompaniment")]
        add("same_place", f"구간 {n}의 바로 그 자리에서 화성은 {likeness(ps[0])}, 반주와 베이스는 {likeness(ps[1])}.", eid,
            None if None in ps else min(ps))
    if context and len(passages) > 1:
        t, total = context["transposition"], len(passages)
        each = ", ".join(f"구간 {n}({move_ko(e['b_transposition_semitones'])})" for n, e in enumerate(passages, 1))
        if t["count"] == total:
            text = f"옮겨진 폭이 {total}개 구간 모두 같음. " + {"rare": "무관한 두 곡에서는 드문 일임.", "sometimes": "무관한 두 곡에서는 가끔만 있는 일임.",
                                                    "common": "무관한 두 곡에서도 흔한 일임.", None: ""}[level(t.get("p"))]
        elif t["count"] > 1:
            text = "옮겨진 폭이 모두 같지는 않음(두 구간만 같음). 무관한 두 곡에서도 흔한 일임."
        else:
            text = "옮겨진 폭이 구간마다 서로 다름. 무관한 두 곡에서도 흔한 일임."
        loose = [str(n) for n, e in enumerate(passages, 1) if e["transposition_consistency"] < .8]
        if loose:
            text += f" 구간 {', '.join(loose)}에서는 구간 안에서도 폭이 흔들림."
        add("transposition", f"{each}. {text.strip()}", p=t.get("p") if t["count"] == total else 1.)
        number = {e["evidence_id"]: (n, e["b_transposition_semitones"]) for n, e in enumerate(passages, 1)}
        many = [("A", "B", x) for x in context["a_to_many"]]+[("B", "A", x) for x in context["b_to_many"]]
        if many:
            text = " ".join(f"구간 {number[x[0]][0]}, {number[x[1]][0]}에서는 곡 {one}의 같은 부분이 곡 {two}의 서로 다른 두 곳과 짝지어졌고, 두 곳의 옮겨진 폭은 "
                            f"{'같음' if (number[x[0]][1]-number[x[1]][1]) % 12 == 0 else '다름'}." for one, two, x in many)
            usual = {"rare": "드문 일임", "sometimes": "가끔만 있는 일임", "common": "흔한 일임"}.get(level(context.get("counterparts_p")))
            add("counterparts", text+(f" 이런 짝은 무관한 두 곡에서도 {usual}." if usual else ""), p=context.get("counterparts_p"))
        else:
            add("counterparts", "세 구간은 두 곡의 서로 다른 부분끼리 짝지어진 것임." if total == 3 else "두 구간은 두 곡의 서로 다른 부분끼리 짝지어진 것임.")
    parts = []
    for n, e in enumerate(passages, 1):
        rep, rare = e["salience"].get("repetitions", 0), e["rarity"]
        text = f"구간 {n}의 가락은 곡 A 안에서 " + (f"{rep}번 더 되풀이됨" if rep else "되풀이되지 않음")
        if rare.get("status") == "available":
            q = rare["heldout_percentile"]
            text += f"({'다른 노래에 드문' if q >= 75 else '보통의' if q >= 40 else '다른 노래에도 흔한'} 음 흐름)"
        parts.append(text)
    if parts:
        add("song_a_part", ". ".join(parts)+". 곡 B와는 상관없는 값임.")
    return out


SYSTEM = """당신은 두 노래의 측정 결과를 받아, 사람 검토자에게 “이 결과들을 함께 보면 무엇을 알 수 있는가”를 설명하는 음악 분석가입니다.
검토자는 측정값 목록을 이미 보고 있습니다. 목록을 다시 읽어 주는 설명은 쓸모가 없습니다. 서로 다른 사실을 이어서, 하나만 볼 때는 알 수 없는 해석을 내놓으세요.

입력
- notes: 측정값을 읽는 법입니다. 먼저 읽으세요.
- facts: 이 두 곡에서 잰 사실입니다. kind는 사실의 종류입니다.
- knowledge: 음악을 해석할 때 쓰는 일반 지식입니다. 이 두 노래에 대한 정보가 아닙니다.

출력에 채울 것
1. findings: 2개에서 4개. 하나마다 kind가 서로 다른 사실을 2개 이상 묶고, 맞는 지식 하나를 골라 inference에 추론을 쓰세요. 같은 kind만 묶으면 안 됩니다(구간 1, 2, 3의 같은 측정을 모으는 것은 종합이 아닙니다). 서로 뒷받침하는 사실도, 서로 어긋나는 사실도 찾으세요. 어긋나면 가능한 까닭을 쓰세요.
2. same_melody_facts와 chance_facts: “두 노래가 같은 가락을 공유한다”와 “우연히 겹쳤거나 분석이 틀렸다” 중 각 사실이 어느 쪽에서 더 자연스러운지 나누세요. 어느 쪽도 아니면 넣지 마세요. 무관한 두 곡에서도 흔한 정도의 닮음과 곡 A만의 성질은 same_melody_facts에 넣지 마세요.
3. verdict: 두 설명을 견주어 고르세요. 사실의 개수가 아니라, 우연으로 보기 어려운 사실들이 서로 맞물리는지를 보세요.
   high_similarity: 뚜렷하게 닮은 사실이 두 종류 이상이고, 서로 맞물려 우연으로 설명하기 어렵다.
   review: 우연으로 보기 어려운 사실이 있지만, 이를 뒷받침해야 할 다른 사실이 빠졌거나 어긋난다.
   low_similarity: 눈에 띄는 사실이 없거나, 하나쯤 있어도 다른 사실과 이어지지 않아 우연으로 충분히 설명된다.
   insufficient_evidence: 구간이 없거나 측정이 크게 흔들려 어느 쪽으로도 말하기 어렵다.
4. listen_first: 사람이 먼저 들어 볼 구간의 번호 하나와, 거기서 무엇을 들으면 두 설명 중 어느 쪽인지 가릴 수 있는지를 쓰세요.
5. explanation: 검토자에게 주는 글입니다. 문장 수는 5개 안팎입니다. 첫 문장은 종합한 결론, 그다음은 그렇게 본 까닭(사실들이 어떻게 맞물리거나 어긋나는지), 다른 설명이 가능한 이유, 마지막은 확인할 점입니다.

글쓰기 규칙
- explanation과 inference에는 F01이나 K1 같은 번호, high_similarity 같은 등급 이름, 통계 용어를 쓰지 마세요. 사실을 음악의 말로 풀어 쓰세요.
- 숫자는 들어 볼 시각이나 반음 수처럼 꼭 필요한 것만, 입력에 있는 값으로 쓰세요.
- 입력에 없는 사실(가수, 장르, 가사, 발표 시기, 코드 이름)을 지어내지 마세요. 짐작은 짐작이라고 쓰세요.
- 옮겨진 폭이 같다고 쓰기 전에 구간별 폭을 다시 확인하세요.
- 표절인지 아닌지는 판단하지 마세요. 베꼈는지, 일부러 그랬는지, 복제나 차용인지도 이 측정으로는 알 수 없으니 쓰지 마세요. 억지로 닮은 점을 만들지 마세요.
- 생각은 어느 언어로 해도 되지만 JSON 안의 문장은 모두 한국어로 쓰세요. 음악을 전공하지 않은 사람도 아는 쉬운 말로 쓰고, 영어를 그대로 옮긴 말이나 새로 만든 낱말은 쓰지 마세요. 영문자는 곡 이름인 A와 B에만 씁니다.

아래 모양의 JSON 하나만, 이 순서대로 출력하세요.
{"findings":[{"fact_ids":["F..","F.."],"knowledge_id":"K.","inference":"..."}],"same_melody_facts":["F.."],"chance_facts":["F.."],"verdict":"...","listen_first":{"passage":"1","what_to_check":"..."},"explanation":"..."}"""


def messages(payload, relations=True):
    facts = [dict(id=f["id"], kind=KIND_KO[f["kind"]], statement=f["statement"]) for f in build_facts(payload, relations)]
    user = dict(notes=NOTES, facts=facts, knowledge=[dict(id=k, text=v) for k, v in KNOWLEDGE.items()])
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
FOREIGN = re.compile(r"[A-Za-z]{2,}|[C-Zc-z]")  # one trial answer was written in English; only the song names A and B need Latin letters
INTENT = re.compile(r"의도|일부러|베낀|베꼈|베껴|복제|차용|도용|모방")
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
        same = [facts[i] for i in value["same_melody_facts"] if i in facts]
        prose = " ".join([x["inference"] for x in value["findings"]]+[value["listen_first"]["what_to_check"], value["explanation"]])
    except (TypeError, KeyError, AttributeError):
        return dict(valid=False, errors=[dict(code="response_fields")])
    if any(f["kind"] in SONG_A_ONLY for f in same):
        error("song_a_property_used_as_similarity")
    for i in sorted(set(value["same_melody_facts"]) & set(value["chance_facts"])):
        error("fact_on_both_sides", i)
    if value["verdict"] not in VERDICTS:
        error("unknown_verdict")
    elif value["verdict"] in ("high_similarity", "review") and not any(f["level"] in ("rare", "sometimes") for f in same):
        error("verdict_without_unusual_likeness")
    for x in unsupported_numbers(prose, payload, relations):
        error("number_not_in_input", x)
    labels = sorted(set(LABEL.findall(prose)))
    if labels:
        error("internal_label_in_prose", labels[:5])
    if FOREIGN.search(re.sub(LABEL, " ", prose)):
        error("not_korean")
    if ACCUSATION.search(prose):
        error("plagiarism_claim")
    n = len([s for s in SENTENCE.split(value["explanation"].strip()) if s])
    if not 3 <= n <= 9:
        error("explanation_length", n)
    return dict(valid=not errors, errors=errors)


FEEDBACK = dict(
    response_fields="JSON의 항목이 빠졌거나 이름이 다릅니다.",
    unknown_fact="{0}은 입력에 없는 사실 번호입니다.",
    finding_joins_one_kind_of_fact="findings의 {0}번째는 kind가 같은 사실만 묶었습니다. kind가 다른 사실을 넣어 둘이 어떻게 이어지는지 다시 추론하세요. 이을 것이 없으면 이 항목을 빼세요(2개 이상은 남기세요).",
    song_a_property_used_as_similarity="same_melody_facts에 곡 A만의 성질이 들어 있습니다. 빼세요.",
    fact_on_both_sides="{0}이 same_melody_facts와 chance_facts에 모두 들어 있습니다. 한쪽에만 두세요.",
    verdict_without_unusual_likeness="same_melody_facts에 무관한 두 곡에서 드물거나 가끔만 나오는 닮음이 하나도 없습니다. 그런 사실이 정말 있는지 다시 보고, 없으면 verdict와 설명을 그에 맞게 고치세요.",
    number_not_in_input="입력에 없는 숫자 {0}을 썼습니다.",
    internal_label_in_prose="문장에 내부 기호 {0}를 썼습니다. 우리말로 풀어 쓰세요.",
    not_korean="문장에 영어가 섞여 있습니다. 모두 한국어로 쓰세요. 영문자는 곡 이름 A와 B에만 씁니다.",
    plagiarism_claim="표절 여부를 판단하는 표현을 빼세요.",
    explanation_length="explanation이 {0}문장입니다. 5문장 안팎으로 쓰세요.",
    json_parse_failure="JSON이 끝나지 않았습니다. 더 짧게 쓰세요.")


def feedback(errors):
    """Retry message in words: the first trial sent bare codes and the model repeated the same mistake."""
    lines = [FEEDBACK.get(e["code"], e["code"]).format(e.get("detail")) for e in errors]
    return "자동 점검에서 나온 문제를 고쳐 JSON 전체를 다시 쓰세요.\n- "+"\n- ".join(lines)


SAME_SHIFT = re.compile(r"(?:일정한|같은|동일한|일관된)\s*(?:반음|폭|이동|조옮김)|(?:반음|폭|이동|조옮김)[^.]{0,12}(?:일정|동일|일관|모두 같)")
HEDGED = re.compile(r"다르|다름|않|달라|제각각|어긋|두 구간|일부|흔들")


def false_same_shift(value, payload):
    """Sentences saying the passages share one transposition when they do not. A word pattern, so only a rough count."""
    passages = payload["passages"]
    if len(passages) < 2 or transposition_agreement(passages)[0] == len(passages):
        return 0
    prose = " ".join([x["inference"] for x in value["findings"]]+[value["explanation"]])
    return sum(bool(SAME_SHIFT.search(s)) and not HEDGED.search(s) for s in SENTENCE.split(prose))


def measure(value, payload, relations=True):
    """Descriptive numbers of one response (no pass/fail)."""
    facts = {f["id"]: f for f in build_facts(payload, relations)}
    kinds = [{facts[i]["kind"] for i in x["fact_ids"] if i in facts} for x in value["findings"]]
    same = {facts[i]["kind"] for i in value["same_melody_facts"] if i in facts}
    return dict(restating_share=restating_share(value["explanation"], [f["statement"] for f in facts.values()]),
                numbers=len(NUMBER.findall(value["explanation"])), findings=len(kinds),
                findings_joining_kinds=sum(len(k) >= 2 for k in kinds), kinds_joined=len(set().union(*kinds)) if kinds else 0,
                speaks_of_intent=bool(INTENT.search(" ".join([x["inference"] for x in value["findings"]]+[value["explanation"]]))),
                false_same_shift=false_same_shift(value, payload),
                uses_relation_fact=bool(set().union(*kinds, same) & set(RELATION_KINDS)),
                knowledge_ids=sorted({x["knowledge_id"] for x in value["findings"]}))
