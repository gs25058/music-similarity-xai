"""Run and evaluate songpair_synthesis_v3 (docs/SYNTHESIS_QWEN_20261224.md) on the cases of the v2 run.

context: add relations between passages to the v2 payloads, with rates over the same 300 unrelated FMA pairs (GPU)
run:     one arm over all cases, one worker per GPU; run it again to continue after an interruption
show:    print the readable part of finished cases
report:  arms against each other, against v2 and against rules without a language model
sheet:   blinded explanations of the same songs (v2, v3 with and without thinking) for people to rank
"""
import argparse
import contextlib
import csv
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.songpair_synthesis import (ARMS, DEV_CASES, PROTOCOL, build_facts, counterparts, feedback, flip_transposition,  # noqa: E402
                                    measure, messages, response_schema, shared_motif, transposition_agreement, validate)

PRIMARY = "think"
REPEATS = ("think", "think2", "think3")  # same condition, other seeds
FLAGGED = ("high_similarity", "review")
FACTORS = (("harmony", "harmony"), ("accompaniment_bass", "accompaniment"))
RANKED = ("v2", PRIMARY, "direct")
QUESTIONS = ("여러 근거를 이어 해석한 순서(예: 나>가>다)", "근거와 잘 맞는 순서", "읽기 쉽고 자연스러운 순서", "검토에 도움이 되는 순서", "메모")
VERDICT_KO = dict(high_similarity="유사성 높음", review="추가 검토 필요", low_similarity="유사성 낮음", insufficient_evidence="판단 보류")


# ---- context -----------------------------------------------------------------------------------------------

def upper_tail(x, null):
    return round((1+sum(v >= x for v in null))/(1+len(null)), 3) if null else None


def relations_of(a, b, songs, scorer, q95, track):
    """Passages of a pair with the matrix values on their paths and the notes both songs share there."""
    import numpy as np
    from songpair_eval import route_matrix
    from songpair_qwen import FPS, WIN, passage_paths, signed
    from src.key_elements import track_to_notes
    mats = scorer.matrices(a, b)
    A, B = songs.get(a), songs.get(b)
    raw = route_matrix(A, B, 10.)[0]
    mel, shift = mats["melody"]
    tracks = {}
    for s in (a, b):
        if Path(track(s)).exists():
            with np.load(track(s)) as d:
                tracks[s] = d["midi"], d["confidence"]

    def notes(song, span):
        midi, conf = tracks[song]
        i, j = int(span[0]*FPS), int(span[1]*FPS)
        return [dict(n, start=n["start"]+span[0]) for n in track_to_notes(midi[i:j], conf[i:j])]
    out = []
    for k, found in enumerate(passage_paths(mel, shift, raw, q95), 1):
        path, span = found["path"], found["span"]
        if span and span[1]-span[0] >= 2:
            path = path[span[0]:span[1]]
        ks = [int(shift[i, j]) for i, j in path]
        p = dict(evidence_id=f"E00{k}", b_transposition_semitones=signed(max(set(ks), key=ks.count)),
                 a=[round(float(A["starts"][path[0][0]]), 1), round(float(A["starts"][path[-1][0]]+WIN), 1)],
                 b=[round(float(B["starts"][path[0][1]]), 1), round(float(B["starts"][path[-1][1]]+WIN), 1)])
        p.update({name: float(np.mean([mats[f][0][i, j] for i, j in path])) for f, name in FACTORS})
        if len(tracks) == len({a, b}):
            p["motif"] = shared_motif(notes(a, p["a"]), notes(b, p["b"]))
        out.append(p)
    return out


def context_of(passages, null):
    """What the model is told about relations, with upper-tail rates over unrelated pairs."""
    count, best = transposition_agreement(passages)
    rows = {}
    for p in passages:
        row = {name: dict(value=round(p[name], 3), p=upper_tail(p[name], null[name])) for _, name in FACTORS}
        if "motif" in p:
            m = p["motif"]
            row["motif"] = m and dict(m, p=upper_tail(m["excess"], null["motif_excess"]))
        rows[p["evidence_id"]] = row
    a_to_many, b_to_many = counterparts(passages)
    by_count = {str(c): upper_tail(c, null["transposition_count"]) for c in (1, 2, 3)}
    return dict(passages=rows, a_to_many=a_to_many, b_to_many=b_to_many, counterparts_p=upper_tail(len(a_to_many)+len(b_to_many), null["counterparts"]),
                transposition=dict(count=count, semitones=best, p=by_count.get(str(count)), p_by_count=by_count))


def null_of(pairs_of_passages):
    flat = [p for passages in pairs_of_passages for p in passages]
    null = {name: [p[name] for p in flat] for _, name in FACTORS}
    # a passage without a shared run of four notes counts as "nothing shared", not as missing
    null["motif_excess"] = [p["motif"]["excess"] if p["motif"] else -99. for p in flat if "motif" in p]
    null["transposition_count"] = [transposition_agreement(p)[0] for p in pairs_of_passages]
    null["counterparts"] = [sum(map(len, counterparts(p))) for p in pairs_of_passages]
    return null


def context(args):
    import numpy as np
    from songpair_qwen import load_scorer
    cases = json.loads(args.v2_cases.read_text())
    songs, scorer, have = load_scorer(args)
    q95 = json.loads(Path(args.key_elements).read_text())["thresholds"]["melody"]

    def track(s):
        if s.startswith("fma_"):
            return f"results/full/window_eval/pitch_tracks/crepe/{int(s.removeprefix('fma_')):06d}_vocals.npz"
        return f"results/full/smp/pitch_tracks/crepe/{s.removeprefix('smp_')}_vocals.npz"
    null_path = args.out/"relation_null.json"
    if null_path.exists():
        null = json.loads(null_path.read_text())
    else:  # the draw of songpair_qwen.build, so every rate in a payload refers to the same unrelated pairs
        rng = np.random.default_rng(0)
        artists = {s["id"]: s.get("artist") for s in json.loads(Path("results/full/songpair/songs.json").read_text())}
        fma = sorted(x for x in have if x.startswith("fma_"))
        null_all = [(x, y) for i, x in enumerate(fma) for y in fma[i+1:] if artists.get(x) != artists.get(y)]
        drawn = []
        for n, i in enumerate(rng.choice(len(null_all), size=min(300, len(null_all)), replace=False), 1):
            drawn.append(relations_of(*null_all[i], songs, scorer, q95, track))
            if n % 25 == 0:
                print(f"unrelated pairs {n}/300", flush=True)
        null = null_of(drawn)
        null_path.write_text(json.dumps(null)+"\n")
    agree = dict(same=0, mirrored=0, n=0)
    for n, c in enumerate(cases, 1):
        passages = relations_of(c["a"], c["b"], songs, scorer, q95, track)
        same = lambda p: (p["a"], p["b"], p["b_transposition_semitones"])
        if [same(p) for p in passages] != [same(p) for p in c["payload"]["passages"]]:
            raise SystemExit(f"{c['case_id']}: passages differ from the v2 cases; encoder, features or code changed")
        c["payload"].update(protocol=PROTOCOL, context=context_of(passages, null))
        for p in passages:
            m = p.get("motif")
            if m and p["b_transposition_semitones"] % 6:
                agree["n"] += 1
                agree["same"] += (m["shift"]-p["b_transposition_semitones"]) % 12 == 0
                agree["mirrored"] += (m["shift"]+p["b_transposition_semitones"]) % 12 == 0
        if n % 25 == 0:
            print(f"cases {n}/{len(cases)}", flush=True)
    args.cases.write_text(json.dumps(cases, ensure_ascii=False, indent=1)+"\n")
    print(f"wrote {args.cases}; null passages with notes {len(null['motif_excess'])}")
    print("transposition of the shared notes against the encoder's (same should beat mirrored):", agree)


# ---- run ---------------------------------------------------------------------------------------------------

def arm_payload(payload, arm):
    """Payload shown in this arm, or ``None`` when the arm does not apply to the case."""
    return flip_transposition(payload) if ARMS[arm][2] else payload


def seed_of(cid, arm):
    repeat = REPEATS.index(arm) if arm in REPEATS else 0
    return 20261224+int(re.sub(r"\D", "", cid))+(1000 if cid.startswith("mismatch") else 0)+10000*repeat


def read_rows(folder):
    rows = {}
    for f in sorted(Path(folder).glob("progress_*.jsonl")):
        for line in f.read_text().splitlines():
            with contextlib.suppress(json.JSONDecodeError):  # a line cut off when a worker was stopped
                row = json.loads(line)
                rows[row["case_id"]] = row
    return rows


def run(args):
    folder = args.out/args.arm
    folder.mkdir(parents=True, exist_ok=True)
    cases = json.loads(args.cases.read_text())
    done = read_rows(folder)
    todo = [c["case_id"] for c in cases if c["case_id"] not in done and arm_payload(c["payload"], args.arm)]
    # The four cases used to try the prompt come first, so a problem shows before hours are spent.
    todo.sort(key=lambda k: k not in DEV_CASES)
    if args.dev_only:
        todo = [k for k in todo if k in DEV_CASES]
    print(f"{args.arm}: {len(done)} done, {len(todo)} to run", flush=True)
    procs = []
    for k, gpu in enumerate(args.gpus.split(",")):
        part = todo[k::len(args.gpus.split(","))]
        if not part:
            continue
        cmd = [args.qwen_python, __file__, "worker", "--arm", args.arm, "--out", str(args.out), "--cases", str(args.cases), "--slot", str(k),
               "--ids", ",".join(part), "--think-tokens", str(args.think_tokens), "--model-key", args.model_key]
        log = (folder/f"worker_{k}.log").open("a")
        procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}, stdout=log, stderr=log))
    if any([p.wait() for p in procs]):
        raise SystemExit(f"a worker failed; see {folder}/worker_*.log and run the same command again to continue")


def think(model, processor, inputs, budget, seed):
    """Free thinking after the prompt, closed with </think>. Returns the extended ids and what was generated.

    Sampling values are those of the Qwen3.5-4B model card for thinking mode (temperature 1.0, top_p 0.95, top_k 20);
    transformers has no presence penalty, so it is left out.
    """
    import torch
    tok = processor.tokenizer
    close = tok.convert_tokens_to_ids("</think>")
    if close is None or close == tok.unk_token_id:
        raise ValueError("the tokenizer has no </think> token")
    torch.manual_seed(seed)
    start = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=budget, do_sample=True, temperature=1., top_p=.95, top_k=20, repetition_penalty=1.,
                             eos_token_id=[tok.eos_token_id, close], pad_token_id=tok.pad_token_id)
    new = ids[0, start:].tolist()
    finished = close in new
    kept = new[:new.index(close)] if finished else [t for t in new if t != tok.eos_token_id]
    tail = [close]+tok.encode("\n\n", add_special_tokens=False)
    full = torch.tensor([inputs["input_ids"][0].tolist()+kept+tail], device=ids.device)
    return full, dict(tokens=len(kept), finished=finished, text=tok.decode(kept, skip_special_tokens=True))


def extend(inputs, ids):
    """Model inputs for longer text: other per-token tensors (attention mask, token types) grow with their last value."""
    import torch
    out, old = dict(inputs), inputs["input_ids"].shape
    for k, v in inputs.items():
        if k != "input_ids" and getattr(v, "shape", None) == old:
            out[k] = torch.cat([v, v[:, -1:].repeat(1, ids.shape[-1]-old[-1])], -1)
    out["input_ids"] = ids
    return out


def answer(model, processor, data, payload, relations, thinking, budget, seed, decoding):
    import torch
    from qwen_decoding import build_schema_decoder
    from qwen_runtime import generation_stop_args
    chat, attempts = messages(payload, relations), []
    for attempt in range(decoding["max_retries"]+1):
        started = time.perf_counter()
        with_thought = thinking and attempt == 0  # a retry repairs the listed errors only
        inputs = dict(processor.apply_chat_template(chat, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True,
                                                    enable_thinking=with_thought).to(model.device))
        prompt_tokens, thought = inputs["input_ids"].shape[-1], None
        if with_thought:
            ids, thought = think(model, processor, inputs, budget, seed)
            inputs = extend(inputs, ids)
        prefix = build_schema_decoder(data, response_schema(payload, relations), decoding["prose_filter"], field_order=True)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=decoding["max_new_tokens"], do_sample=False,
                                 repetition_penalty=decoding["repetition_penalty"], prefix_allowed_tokens_fn=prefix, **generation_stop_args(processor))
        new = ids[0, inputs["input_ids"].shape[-1]:]
        raw = processor.decode(new, skip_special_tokens=True).strip()
        try:
            value = json.loads(raw)
            validation = validate(value, payload, relations)
        except json.JSONDecodeError as error:
            value, validation = None, dict(valid=False, errors=[dict(code="json_parse_failure", detail=str(error))])
        attempts.append(dict(raw=raw, response=value, validation=validation, thought=thought, prompt_tokens=prompt_tokens,
                             output_tokens=len(new), seconds=round(time.perf_counter()-started, 1)))
        if validation["valid"]:
            break
        chat += [{"role": "assistant", "content": [{"type": "text", "text": raw}]},
                 {"role": "user", "content": [{"type": "text", "text": feedback(validation["errors"])}]}]
    return attempts


def worker(args):
    from qwen_decoding import build_tokenizer_data
    from qwen_runtime import load_qwen
    from src.evidence import digest, file_digest
    decoding = dict(prose_filter="korean", repetition_penalty=1.05, max_new_tokens=2600, max_retries=1)
    relations, thinking, _ = ARMS[args.arm]
    cases = {c["case_id"]: c for c in json.loads(args.cases.read_text())}
    model, processor, load = load_qwen(args.device, model_key=args.model_key)
    model.eval()
    data = build_tokenizer_data(processor.tokenizer, decoding["prose_filter"], False)
    code = {k: file_digest(k) for k in ("src/songpair_synthesis.py", "scripts/synthesis_qwen.py", "scripts/qwen_decoding.py")}
    with (args.out/args.arm/f"progress_{args.slot}.jsonl").open("a") as stream:
        for cid in args.ids.split(","):
            payload = arm_payload(cases[cid]["payload"], args.arm)
            seed = seed_of(cid, args.arm)
            attempts = answer(model, processor, data, payload, relations, thinking, args.think_tokens, seed, decoding)
            row = dict(case_id=cid, arm=args.arm, attempts=attempts,
                       metadata=dict(load=load, decoding=decoding, think_tokens=args.think_tokens if thinking else 0, seed=seed,
                                     prompt_sha256=digest(messages(payload, relations)), code_sha256=code))
            stream.write(json.dumps(row, ensure_ascii=False)+"\n")
            stream.flush()
            print(cid, sum(a["seconds"] for a in attempts), "s", attempts[-1]["validation"], flush=True)


# ---- report ------------------------------------------------------------------------------------------------

def usable(attempt):
    return isinstance(attempt.get("response"), dict) and "explanation" in attempt["response"]


def last_response(row):
    """The last attempt that is complete JSON; every case keeps an answer whether or not it passed the checks."""
    values = [a["response"] for a in row["attempts"] if usable(a)]
    return values[-1] if values else None


def agreement_rule(payload):
    """Rule without a language model: three passages, one transposition. Found on these data, so exploratory."""
    return len(payload["passages"]) == 3 and transposition_agreement(payload["passages"])[0] == 3


def unusual_kinds_rule(payload):
    """Two or more kinds of facts that are rare among unrelated pairs: what the prompt asks for, without a language model."""
    return len({f["kind"] for f in build_facts(payload) if f["level"] == "rare"}) >= 2


def arm_agrees(payload):
    """Do all passages share one transposition? ``None`` with fewer than two passages."""
    n = len(payload["passages"])
    return transposition_agreement(payload["passages"])[0] == n if n > 1 else None


def repeats(answers, cases):
    """How far a verdict depends on the sampled thinking: agreement over seeds and the majority flag."""
    keys = [k for k in cases if all(answers[a].get(k) for a in REPEATS)]
    votes = {k: [answers[a][k]["verdict"] for a in REPEATS] for k in keys}
    majority = {k: sum(v in FLAGGED for v in vs) >= 2 for k, vs in votes.items()}
    return majority, dict(n=len(keys), same_verdict_in_all=sum(len(set(v)) == 1 for v in votes.values()),
                          same_flag_in_all=sum(len({x in FLAGGED for x in v}) == 1 for v in votes.values()), majority_flags=flags(majority, cases))


def sign_test(wins, losses):
    """Two-sided exact test on discordant pairs (McNemar)."""
    n, k = wins+losses, min(wins, losses)
    return min(1., 2*sum(math.comb(n, i) for i in range(k+1))/2**n) if n else 1.


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs)/len(xs), 3) if xs else None


def flags(flagged, cases):
    """Detections on annotated pairs and false alarms on re-paired songs; ``flagged`` maps case -> bool."""
    group = lambda f: [flagged[k] for k in flagged if f(cases[k])]
    out = {}
    for name, f in (("plagiarism", lambda c: c["relation"] == "plag"), ("remake", lambda c: c["relation"] == "remake"),
                    ("mismatched", lambda c: c["kind"] == "mismatched_pair")):
        out[name] = dict(flagged=sum(group(f)), n=len(group(f)))
    return out


def paired(x, y, cases):
    """Discordant cases of two flaggings, split into annotated and mismatched pairs."""
    out = {}
    for name, kind in (("detection", "annotated_pair"), ("false_alarm", "mismatched_pair")):
        keys = [k for k in x if k in y and cases[k]["kind"] == kind]
        only_x, only_y = sum(x[k] and not y[k] for k in keys), sum(y[k] and not x[k] for k in keys)
        out[name] = dict(n=len(keys), only_first=only_x, only_second=only_y, p=round(sign_test(only_x, only_y), 4))
    return out


def report(args):
    from src.songpair_reasoning import draft_response, facts_v2
    from src.songpair_synthesis import NUMBER, restating_share
    cases = {c["case_id"]: c for c in json.loads(args.cases.read_text())}
    v2_payloads = {c["case_id"]: c["payload"] for c in json.loads(args.v2_cases.read_text())}
    keep = [k for k in cases if k not in DEV_CASES]
    out = dict(excluded_as_prompt_trials=list(DEV_CASES), primary_arm=PRIMARY, arms={}, paired={})
    answers = {}
    for arm in ARMS:
        rows = read_rows(args.out/arm)
        answers[arm] = {k: last_response(rows[k]) for k in keep if k in rows}
        got = {k: v for k, v in answers[arm].items() if v}
        if not got:
            continue
        relations = ARMS[arm][0]
        first = {k: rows[k]["attempts"][0]["response"] for k in got if usable(rows[k]["attempts"][0])}
        m = {k: measure(v, arm_payload(cases[k]["payload"], arm), relations) for k, v in got.items()}
        checks = {k: validate(v, arm_payload(cases[k]["payload"], arm), relations) for k, v in got.items()}
        codes = [e["code"] for c in checks.values() for e in {x["code"]: x for x in c["errors"]}.values()]
        thoughts = [rows[k]["attempts"][0]["thought"] for k in got if rows[k]["attempts"][0].get("thought")]
        out["arms"][arm] = dict(
            answered=len(got), run=len(answers[arm]), passes_checks=sum(c["valid"] for c in checks.values()),
            cases_per_error={c: codes.count(c) for c in sorted(set(codes))},
            verdicts={v: sum(x["verdict"] == v for x in got.values()) for v in VERDICT_KO},
            flags=flags({k: v["verdict"] in FLAGGED for k, v in got.items()}, cases),
            flags_before_retry=flags({k: v["verdict"] in FLAGGED for k, v in first.items()}, cases),
            verdict_changed_by_retry=sum(first[k]["verdict"] != got[k]["verdict"] for k in first),
            cases_speaking_of_intent=sum(x["speaks_of_intent"] for x in m.values()),
            false_same_shift=dict(cases=sum(x["false_same_shift"] > 0 for x in m.values()),
                                  of=sum(arm_agrees(arm_payload(cases[k]["payload"], arm)) is False for k in got)),
            restating_share=mean(x["restating_share"] for x in m.values()), numbers_per_explanation=mean(x["numbers"] for x in m.values()),
            findings=mean(x["findings"] for x in m.values()), findings_joining_kinds=mean(x["findings_joining_kinds"] for x in m.values()),
            cases_using_a_relation_fact=sum(x["uses_relation_fact"] for x in m.values()),
            thinking_finished=f"{sum(t['finished'] for t in thoughts)}/{len(thoughts)}" if thoughts else None,
            thinking_tokens=mean(t["tokens"] for t in thoughts), seconds_per_case=mean(sum(a["seconds"] for a in rows[k]["attempts"]) for k in got))
    v2 = {k: last_response(r) for k, r in read_rows(args.v2_dir).items() if k in keep}
    v2 = {k: v for k, v in v2.items() if v}
    flagged = {"v2": {k: v["verdict"] in FLAGGED for k, v in v2.items()},
               "v2_rule": {k: draft_response(v2_payloads[k])["verdict"] in FLAGGED for k in keep},
               "same_transposition_rule": {k: agreement_rule(cases[k]["payload"]) for k in keep},
               "unusual_kinds_rule": {k: unusual_kinds_rule(cases[k]["payload"]) for k in keep},
               "v2_rule_or_same_transposition": {k: draft_response(v2_payloads[k])["verdict"] in FLAGGED or agreement_rule(cases[k]["payload"]) for k in keep}}
    out["references"] = {k: flags(v, cases) for k, v in flagged.items()}
    statements = {k: [f["statement"] for f in facts_v2(v2_payloads[k])] for k in v2}
    out["references"]["v2"].update(restating_share=mean(restating_share(v["explanation"], statements[k]) for k, v in v2.items()),
                                   numbers_per_explanation=mean(len(NUMBER.findall(v["explanation"])) for v in v2.values()))
    for arm, got in answers.items():
        flagged[arm] = {k: v["verdict"] in FLAGGED for k, v in got.items() if v}
    flagged["majority"], out["repeated_thinking"] = repeats(answers, cases)
    for x, y in (("v2", PRIMARY), ("v2", "majority"), ("v2_rule_or_same_transposition", PRIMARY), ("same_transposition_rule", PRIMARY), ("unusual_kinds_rule", PRIMARY), ("direct", PRIMARY), ("nocontext", "direct")):
        if flagged[x] and flagged[y]:
            out["paired"][f"{x} -> {y}"] = paired(flagged[x], flagged[y], cases)
    out["reversed_transposition"] = flip_effect(answers["direct"], answers["flip"], cases)
    (args.out/"report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)+"\n")
    print(json.dumps(out, ensure_ascii=False, indent=1))


def flip_effect(before, after, cases):
    """Reversing one relation, everything else equal: does the model's use of it reverse as well?

    "side" is where the model puts the transposition fact (same melody +1, chance -1, neither 0).
    """
    def side(value, payload):
        fact = next(f["id"] for f in build_facts(payload) if f["kind"] == "transposition")
        return (fact in value["same_melody_facts"])-(fact in value["chance_facts"])
    order = {"low_similarity": 0, "insufficient_evidence": 1, "review": 2, "high_similarity": 3}
    out = {}
    for name, agreed in (("agreeing_made_different", True), ("different_made_agreeing", False)):
        keys = [k for k in before if before[k] and after.get(k) and
                (transposition_agreement(cases[k]["payload"]["passages"])[0] == len(cases[k]["payload"]["passages"])) == agreed]
        want = -1 if agreed else 1
        moved = [want*(side(after[k], flip_transposition(cases[k]["payload"]))-side(before[k], cases[k]["payload"])) for k in keys]
        grade = [want*(order[after[k]["verdict"]]-order[before[k]["verdict"]]) for k in keys]
        out[name] = dict(n=len(keys), fact_moved_as_expected=sum(x > 0 for x in moved), fact_moved_against=sum(x < 0 for x in moved),
                         verdict_moved_as_expected=sum(x > 0 for x in grade), verdict_moved_against=sum(x < 0 for x in grade))
    return out


def readable(text):
    """Codes of the v2 format in reader's words, applied to both versions, so that codes do not give the source away."""
    text = re.sub(r"\(?(?<![A-Za-z0-9])M\d{2}(?:\s*,\s*M\d{2})*(?![A-Za-z0-9])\)?", "", text)
    text = re.sub(r"(?<![A-Za-z0-9])[EP]00(\d)(?![0-9])", r"구간 \1", text)
    for k, v in {**VERDICT_KO, "weak_passage_alignment": "약한 구간 대응"}.items():
        text = re.sub(rf"(?<![A-Za-z_]){k}(?![A-Za-z_])", v, text)
    return re.sub(r"\s*\(\s*\)", "", re.sub(r"  +", " ", text))


def sheet(args):
    """Cases are drawn by group before looking at the answers; only cases answered in every version can be used."""
    cases = {c["case_id"]: c for c in json.loads(args.cases.read_text())}
    texts = {name: {k: last_response(r) for k, r in read_rows(args.v2_dir if name == "v2" else args.out/name).items()} for name in RANKED}
    rng = random.Random(20261224)
    groups = [[k for k in sorted(cases) if test(cases[k]) and k not in DEV_CASES and all(t.get(k) for t in texts.values())]
              for test in (lambda c: c["relation"] == "plag", lambda c: c["relation"] == "remake", lambda c: c["kind"] == "mismatched_pair")]
    chosen = [k for g in groups for k in rng.sample(g, min(args.rate//3, len(g)))]
    rng.shuffle(chosen)
    rating, key = [], []
    for n, k in enumerate(chosen, 1):
        order = rng.sample(RANKED, len(RANKED))
        text = [f"[{VERDICT_KO[texts[x][k]['verdict']]}] {readable(texts[x][k]['explanation'])}" for x in order]
        rating.append([n, "\n".join(f["statement"] for f in build_facts(cases[k]["payload"])), *text]+[""]*len(QUESTIONS))
        key.append([n, k, *order])
    for name, head, body in (("preference_rating.csv", ("번호", "측정된 근거", "설명 가", "설명 나", "설명 다")+QUESTIONS, rating),
                             ("preference_key.csv", ("번호", "case_id", "가", "나", "다"), key)):
        with (args.out/name).open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows([head]+body)
    print(f"{len(rating)} song pairs -> {args.out/'preference_rating.csv'} (keep the key away from raters)")


def show(args):
    for k, row in sorted(read_rows(args.out/args.arm).items()):
        value = last_response(row)
        if args.dev_only and k not in DEV_CASES or not value:
            continue
        print(f"\n===== {args.arm} {k} {value['verdict']} {sum(a['seconds'] for a in row['attempts']):.0f} s", row["attempts"][-1]["validation"])
        for x in value["findings"]:
            print(f"- {x['fact_ids']} {x['knowledge_id']}: {x['inference']}")
        print(f"들어 볼 곳: 구간 {value['listen_first']['passage']}, {value['listen_first']['what_to_check']}\n{value['explanation']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["context", "run", "worker", "show", "report", "sheet"])
    p.add_argument("--out", type=Path, default=Path("results/synthesis_20261224c"))
    p.add_argument("--cases", type=Path, help="default: OUT/cases_v3.json")
    p.add_argument("--v2-cases", type=Path, default=Path("results/final_20261223/cases_v2.json"))
    p.add_argument("--v2-dir", type=Path, default=Path("results/final_20261223/v2"))
    p.add_argument("--features", default="results/full/songpair/features")
    p.add_argument("--encoder", default="checkpoints/full/melody_equivariant.pt")
    p.add_argument("--heads", default="checkpoints/full/heads_mix.pt")
    p.add_argument("--key-elements", default="results/full/songpair/key_elements.json")
    p.add_argument("--arm", choices=list(ARMS), default=PRIMARY)
    p.add_argument("--gpus", default="0")
    p.add_argument("--qwen-python", default=".venv-qwen/bin/python")
    p.add_argument("--model-key", default="qwen4b")
    p.add_argument("--device", default="cuda")
    p.add_argument("--think-tokens", type=int, default=16000)
    p.add_argument("--dev-only", action="store_true", help="run/show: only the four cases used to try the prompt")
    p.add_argument("--ids", default="", help="worker: cases of this process")
    p.add_argument("--slot", default="0", help="worker: number of the progress file")
    p.add_argument("--rate", type=int, default=12, help="sheet: song pairs to rate, a third per group")
    args = p.parse_args()
    args.cases = args.cases or args.out/"cases_v3.json"
    args.out.mkdir(parents=True, exist_ok=True)
    dict(context=context, run=run, worker=worker, show=show, report=report, sheet=sheet)[args.command](args)


if __name__ == "__main__":
    main()
