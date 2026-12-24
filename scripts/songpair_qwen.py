"""Build songpair_reasoning_v1 payloads for SMP song pairs and run Qwen on them.

build: factor alignment p-values against unrelated FMA pairs, up to three aligned melody passages per
       pair (Smith-Waterman, band-masked between passages), transposition, share of windows above the
       unrelated-window q95, salience in song A, interval rarity against the CREPE transcriptions of the
       FMA training songs. SMP annotations go to an evaluation-only field, never into the payload.
run:   Qwen worker (scripts/qwen_claim_worker.py) over the cases, split across GPUs.
report: validation, verdicts per case kind, and whether cited passages hit the annotations.
"""
import argparse
import csv
import json
import math
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

FPS, WIN, MAX_PASSAGES, BAND = 20, 10., 3, 3


def smith_waterman(*a, **k):
    from songpair_eval import smith_waterman as sw
    return sw(*a, **k)


def signed(k):
    t = int(-k) % 12
    return t-12 if t > 6 else t


def densest_run(above):
    """Contiguous run maximising (#above - #below) threshold windows; ``None`` when no window is above."""
    return densest_run_net(above)[0]


def densest_run_net(above):
    """(span, net) of the run maximising #above - #below; net 0 and span None when nothing is above."""
    best, cur, cur_start = 0, 0, 0
    span = None
    for n, a in enumerate(above):
        if cur <= 0:
            cur, cur_start = 0, n
        cur += 1 if a else -1
        if cur > best:
            best, span = cur, (cur_start, n+1)
    return span, best


def passage_paths(mel, shift, raw, q95):
    """Up to MAX_PASSAGES Smith-Waterman paths with their densest above-threshold run and its net count."""
    work, out = mel.copy(), []
    for _ in range(MAX_PASSAGES):
        score, path = smith_waterman(work, shift)
        if score <= 0 or len(path) < 3:
            break
        span, net = densest_run_net([raw[i, j] >= q95 for i, j in path])
        out.append(dict(score=score, path=path, span=span, net=net))
        for i, j in path:
            work[max(0, i-BAND):i+BAND+1, max(0, j-BAND):j+BAND+1] = -10.
    return out


def mismatch_draw(pairs, count, seed):
    """[(key of A, key of B)] of re-paired songs. The first ten equal the 2026-12-21 draw, so earlier runs stay
    comparable; further ones use each remaining pair's A once and never join two annotated partners."""
    rng = np.random.default_rng(seed)
    keys = sorted(pairs)
    related = {frozenset((q["a"], q["b"])) for q in pairs.values()}
    out = []
    for key in rng.choice(keys, size=min(10, count), replace=False):
        out.append((int(key), int(rng.choice([k for k in keys if k != key]))))
    rest = [k for k in keys if k not in {a for a, _ in out}]
    for key in rng.permutation(rest)[:max(0, count-len(out))]:
        a = pairs[int(key)]["a"]
        options = [k for k in keys if k != key and pairs[k]["b"] != a and frozenset((a, pairs[k]["b"])) not in related]
        out.append((int(key), int(rng.choice(options))))
    return out


def mask_titles(payload):
    """The model must judge the measurements, not a dispute it remembers from the title."""
    songs = {k: {**v, "title": f"곡 {k.upper()}"} for k, v in payload["songs"].items()}
    return {**payload, "songs": songs}


def load_scorer(args):
    """(songs, scorer, names of songs with features) of the frozen melody encoder and factor heads."""
    import torch
    from factor_songpair import FactorScorer
    from songpair_eval import Songs
    from src.melody_encoder import EquivariantMelodyEncoder
    from src.model import FactorModel
    torch.set_num_threads(8)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    e = torch.load(args.encoder, map_location=dev, weights_only=True)
    enc = EquivariantMelodyEncoder(**e["config"]).to(dev).eval()
    enc.load_state_dict(e["state_dict"])
    ck = torch.load(args.heads, map_location="cpu", weights_only=True)
    model = FactorModel(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    heads = {f: model.heads[f].to(dev).eval() for f in ("rhythm", "harmony", "accompaniment_bass")}
    fd = Path(args.features)
    songs = Songs(fd, enc, heads["rhythm"], dev)
    return songs, FactorScorer(songs, heads, fd, dev), {f.stem for f in fd.glob("*.npz")}


def build(args):
    from songpair_eval import normalise, route_matrix
    from src.key_elements import NgramCorpus, salience, track_to_notes
    songs, scorer, have = load_scorer(args)
    vid = lambda u: re.search(r"(?:v=|youtu\.be/)([\w-]{11})", u).group(1)
    pairs = {}
    for r in csv.DictReader(open(args.csv, encoding="utf-8")):
        a, b = f"smp_{vid(r['ori_link'])}", f"smp_{vid(r['comp_link'])}"
        if a in have and b in have:
            q = pairs.setdefault(int(r["pair_number"]), dict(a=a, b=b, relation=r["relation"], title_a=r["ori_title"], title_b=r["comp_title"], ann=[]))
            q["ann"] += [(float(x), float(y)) for x, y in zip(json.loads(r["ori_times"]), json.loads(r["comp_times"]))]
    titles = {}
    for q in pairs.values():
        titles[q["a"]], titles[q["b"]] = q["title_a"], q["title_b"]
    # null of factor scores over unrelated FMA pairs (same draw as factor_songpair.py)
    null_path = Path(args.null_cache)
    if null_path.exists():
        null = json.loads(null_path.read_text())
    else:
        rng = np.random.default_rng(0)
        artists = {s["id"]: s.get("artist") for s in json.loads(Path("results/full/songpair/songs.json").read_text())}
        fma = sorted(x for x in have if x.startswith("fma_"))
        null_all = [(x, y) for i, x in enumerate(fma) for y in fma[i+1:] if artists.get(x) != artists.get(y)]
        idx = rng.choice(len(null_all), size=min(300, len(null_all)), replace=False)
        null = {f: [] for f in ("melody", "harmony", "accompaniment_bass")}
        for k, i in enumerate(idx, 1):
            s = scorer.scores(*null_all[i])
            for f in null:
                null[f].append(s[f]["sw_norm"])
            if k % 50 == 0:
                print(f"null {k}/{len(idx)}", flush=True)
        null_path.write_text(json.dumps(null)+"\n")
    pvalue = lambda f, x: float((1+sum(v >= x for v in null[f]))/(1+len(null[f])))
    ke = json.loads(Path(args.key_elements).read_text())
    q95 = ke["thresholds"]["melody"]
    # rarity corpus: CREPE of the FMA training songs (same front end); held-out reference: FMA val/test windows
    corpus = NgramCorpus(4, "interval")
    for t in sorted(Path(args.corpus_tracks).glob("*.npz")):
        with np.load(t) as d:
            corpus.add(track_to_notes(d["midi"], d["confidence"]))
    held = []
    for s in json.loads(Path(args.fma_manifest).read_text())["songs"]:
        if s["split"] not in ("validation", "test"):
            continue
        t = Path(args.heldout_tracks)/f"{s['track_id']:06d}_vocals.npz"
        if not t.exists():
            continue
        with np.load(t) as d:
            m, c = d["midi"], d["confidence"]
        for a in range(0, len(m)-int(WIN*FPS), int(WIN*FPS)):
            mm, cc = m[a:a+int(WIN*FPS)], c[a:a+int(WIN*FPS)]
            if (np.isfinite(mm) & (cc >= .5)).mean() >= .3:
                r = corpus.rarity(track_to_notes(mm, cc))
                if r["status"] == "available":
                    held.append(r["mean_surprise_bits"])
    held = np.sort(held)
    print(f"rarity corpus {corpus.documents} songs; held-out windows {len(held)}", flush=True)
    track = lambda s: f"results/full/smp/pitch_tracks/crepe/{s.removeprefix('smp_')}_vocals.npz"
    # Null of the densest-run net count: max over the passages of each unrelated FMA pair (same 300 pairs as
    # the factor null), so a passage is "strong" only if its run beats what unrelated songs reach anywhere.
    run_null_path = Path(args.null_cache).with_name("passage_run_null.json")
    if run_null_path.exists():
        run_null = json.loads(run_null_path.read_text())
    else:
        rng0 = np.random.default_rng(0)
        artists = {s_["id"]: s_.get("artist") for s_ in json.loads(Path("results/full/songpair/songs.json").read_text())}
        fma = sorted(x for x in have if x.startswith("fma_"))
        null_all = [(x, y) for i, x in enumerate(fma) for y in fma[i+1:] if artists.get(x) != artists.get(y)]
        idx = rng0.choice(len(null_all), size=min(300, len(null_all)), replace=False)
        run_null = []
        for n_, i in enumerate(idx, 1):
            x, y = null_all[i]
            m_, sh_ = scorer.matrices(x, y)["melody"]
            r_, _, _ = route_matrix(songs.get(x), songs.get(y), 10.)
            run_null.append(max([f_["net"] for f_ in passage_paths(m_, sh_, r_, q95)] or [0]))
            if n_ % 50 == 0:
                print(f"passage run null {n_}/{len(idx)}", flush=True)
        run_null_path.write_text(json.dumps(run_null)+"\n")
    run_p = lambda net: float((1+sum(v >= net for v in run_null))/(1+len(run_null)))
    reliability_run = dict(null="max densest-run net count over passages of the same 300 unrelated FMA pairs",
                           q95=float(np.quantile(run_null, .95)))
    reliability = dict(
        validation=dict(source="SMP re-performed cases (docs/MELODY_EMBEDDING_20261202.md sections 12-14)",
                        song_pair_auc_melody=dict(all=.80, plagiarism=.74, remake=.92),
                        passage_auc_vs_same_song_other_passage=dict(all=.74, plagiarism=.65, remake=.84),
                        passage_localisation_top1=dict(all=.47, plagiarism=.31, remake=.66)),
        threshold=dict(null="300 unrelated FMA song pairs (different artists)", p_value="upper tail", alpha=.05,
                       window_q95=round(q95, 3)),
        rarity_corpus=dict(songs=corpus.documents, source="CREPE transcriptions of FMA training-split vocals",
                           ngram="4 successive intervals", heldout_windows=int(len(held))),
        passage_run=reliability_run,
        rhythm=dict(status="excluded", reason="rhythm head and vocal IOI rhythm did not separate matched passages on SMP"))

    def case(a, b):
        mats = scorer.matrices(a, b)
        sc = scorer.scores(a, b, mats)
        A, B = songs.get(a), songs.get(b)
        raw, _, _ = route_matrix(A, B, 10.)
        mel, shift = mats["melody"]
        passages = []
        S_a = normalise(route_matrix(A, A, 10.)[0])
        with np.load(track(a)) as d:
            midi, conf = d["midi"], d["confidence"]
        for k, found in enumerate(passage_paths(mel, shift, raw, q95)):
            score, full_path, path = found["score"], found["path"], found["path"]
            trimmed = args.trim_passages and found["span"] and found["span"][1]-found["span"][0] >= 2
            if trimmed:
                # Long paths (e.g. 16-251 s) mostly below the threshold buried the matched part; keep the run
                # where above-threshold windows concentrate. Its strength is then judged against the same
                # statistic on unrelated pairs (run_net_p), because picking the densest run inflates the share.
                path = path[found["span"][0]:found["span"][1]]
            ii, jj = [p[0] for p in path], [p[1] for p in path]
            ks = [int(shift[i, j]) for i, j in path]
            k_mode = max(set(ks), key=ks.count)
            a0, a1 = float(A["starts"][ii[0]]), float(A["starts"][ii[-1]]+WIN)
            b0, b1 = float(B["starts"][jj[0]]), float(B["starts"][jj[-1]]+WIN)
            mid = ii[len(ii)//2]
            sal = salience(S_a, mid, A["starts"], WIN, threshold=1.5, song_seconds=float(A["starts"][-1]+WIN))
            s0, s1 = int(a0*FPS), int(min(a1, a0+30.)*FPS)
            rar = corpus.rarity(track_to_notes(midi[s0:s1], conf[s0:s1]))
            if rar["status"] == "available":
                rar = dict(status="available", mean_surprise_bits=rar["mean_surprise_bits"],
                           heldout_percentile=round(100*float(np.searchsorted(held, rar["mean_surprise_bits"]))/max(1, len(held))),
                           unseen_share=rar["unseen_share"], ngrams=rar["ngrams"])
            passage = dict(evidence_id=f"E00{k+1}", a=[round(a0, 1), round(a1, 1)], b=[round(b0, 1), round(b1, 1)],
                           aligned_windows=len(path), path_windows=len(full_path), alignment_score=round(score, 2),
                           b_transposition_semitones=signed(k_mode), transposition_consistency=round(ks.count(k_mode)/len(ks), 2),
                           windows_above_unrelated_q95=round(float(np.mean([raw[i, j] >= q95 for i, j in path])), 2),
                           salience=dict(repetitions=sal["repetitions"], song_share=sal["song_share"]),
                           rarity=rar)
            if args.trim_passages:
                passage["run_net_windows"] = int(found["net"])
                passage["run_net_p"] = round(run_p(found["net"]), 3)
            passages.append(passage)
        pair = {f: dict(alignment_per_window=round(v["sw_norm"], 3), p=round(pvalue(f, v["sw_norm"]), 3)) for f, v in sc.items()}
        return dict(protocol=args.protocol, language_mode="ko_ko",
                    songs=dict(a=dict(title=titles.get(a, a), seconds=round(float(A["starts"][-1]+WIN))),
                               b=dict(title=titles.get(b, b), seconds=round(float(B["starts"][-1]+WIN)))),
                    pair=pair, passages=passages, reliability=reliability)

    keys = sorted(pairs)
    cases = []
    for key in keys:
        q = pairs[key]
        cases.append(dict(case_id=f"pair{key:02d}", kind="annotated_pair", relation=q["relation"], a=q["a"], b=q["b"],
                          payload=case(q["a"], q["b"]), evaluation_only=dict(annotations=q["ann"])))
        print(f"built pair {key}", flush=True)
    for n, (key, other) in enumerate(mismatch_draw(pairs, args.negatives, args.seed)):
        q, o = pairs[key], pairs[other]
        cases.append(dict(case_id=f"mismatch{n:02d}", kind="mismatched_pair", relation=None, a=q["a"], b=o["b"],
                          payload=case(q["a"], o["b"]), evaluation_only=dict(annotations=[], note=f"A of pair {key}, B of pair {other}")))
        print(f"built mismatch {n}", flush=True)
    for c in cases:  # real titles stay available to people, outside the payload
        c["evaluation_only"]["titles"] = [c["payload"]["songs"][k]["title"] for k in ("a", "b")]
        if args.mask_titles:
            c["payload"] = mask_titles(c["payload"])
    Path(args.cases).write_text(json.dumps(cases, ensure_ascii=False, indent=1, default=float)+"\n")
    print(f"wrote {len(cases)} cases to {args.cases}")


def attach_knowledge(cases, mode, k=3, reviewed_only=False, allow_nonstrict_eval=False):
    """Add retrieved knowledge to each payload. ``mode="off"`` leaves payloads untouched (baseline)."""
    from src.rag_context import RAG_MODES, retrieve
    from src.songpair_reasoning import fact_catalog
    if mode not in RAG_MODES:
        raise ValueError(mode)
    if mode == "off":
        return cases
    # Every case here is built from SMP pairs (annotated or re-paired), i.e. evaluation data.
    if mode != "strict" and not allow_nonstrict_eval and any(c["kind"] in ("annotated_pair", "mismatched_pair") for c in cases):
        raise SystemExit(f"--rag {mode} on SMP evaluation cases leaks held-out cards; use strict or --allow-nonstrict-eval")
    out = []
    for c in cases:
        payload = dict(c["payload"])
        # Facts are frozen from the music evidence alone before retrieval; the query never sees titles,
        # annotations or model output.
        payload["knowledge"], payload["rag_meta"] = retrieve(payload, fact_catalog(c["payload"]), policy=mode, k=k,
                                                             reviewed_only=reviewed_only)
        out.append({**c, "payload": payload})
    return out


def read_progress(out):
    rows = {}
    for f in sorted(Path(out).glob("progress_*.jsonl")):
        for line in f.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # line cut off when a worker was stopped
                continue
            rows[row["case_id"]] = row
    return list(rows.values())


def run(args):
    cases = json.loads(Path(args.cases).read_text())
    cases = attach_knowledge(cases, args.rag, args.rag_k, args.rag_reviewed_only, args.allow_nonstrict_eval)
    gpus = args.gpus.split(",")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    done = {r["case_id"] for r in read_progress(out)}  # an interrupted run continues where it stopped
    (out/"rag_manifest.json").write_text(json.dumps(dict(
        mode=args.rag, k=args.rag_k, reviewed_only=args.rag_reviewed_only,
        cases={c["case_id"]: c["payload"].get("rag_meta") for c in cases}), ensure_ascii=False, indent=1)+"\n")
    cfg = dict(model_key=args.model_key, decoding=dict(json_constraints=True, prose_filter="korean", forbid_numeric_prose=False,
                                                       repetition_penalty=1.05, no_repeat_ngram=0, max_new_tokens=2304,
                                                       max_claims=10, max_retries=1))
    todo = [c for c in cases if c["case_id"] not in done]
    print(f"{len(done)} done, {len(todo)} to run", flush=True)
    procs = []
    for k, g in enumerate(gpus):
        part = [c for i, c in enumerate(todo) if i % len(gpus) == k]
        if not part:
            continue
        req = dict(device="cuda" if g else "cpu", config=cfg, progress_file=str(out/f"progress_{k}.jsonl"),
                   requests=[dict(case_id=c["case_id"], payload=c["payload"]) for c in part])
        (out/f"request_{k}.json").write_text(json.dumps(req, ensure_ascii=False)+"\n")
        procs.append(subprocess.Popen(f"CUDA_VISIBLE_DEVICES={g} {args.qwen_python} scripts/qwen_claim_worker.py < {out}/request_{k}.json > {out}/result_{k}.json 2> {out}/worker_{k}.log",
                                      shell=True))
    for p in procs:
        p.wait()
    codes = [p.returncode for p in procs]
    print("exit codes", codes)
    if any(codes):
        raise SystemExit(f"a worker failed; see {out}/worker_*.log and run the same command again to continue")


def report(args):
    from src.songpair_reasoning import V2, draft_response, expand_v2, unsupported_numbers
    cases = {c["case_id"]: c for c in json.loads(Path(args.cases).read_text())}
    results = read_progress(args.out_dir)
    rows = []
    for r in results:
        c = cases[r["case_id"]]
        resp = r["result"] or (r["attempts"][-1]["response"] if r["attempts"] else None)
        if resp and c["payload"].get("protocol") == V2:
            resp = expand_v2(resp, c["payload"])
        passages = {p["evidence_id"]: p for p in c["payload"]["passages"]}

        def hits(p):
            return any(p["a"][0]-5 <= ta <= p["a"][1]+5 and p["b"][0]-5 <= tb <= p["b"][1]+5 for ta, tb in c["evaluation_only"]["annotations"])
        cited, kcited = [], []
        if resp:
            kcited = list(dict.fromkeys(resp["reasoning"].get("knowledge_ids", [])))
            byid = {x["claim_id"]: x for x in resp["claims"]}
            prim = [byid[i] for i in resp["reasoning"]["primary_claim_ids"] if i in byid]
            cited = sorted({e for x in prim for e in x["evidence_ids"] if e.startswith("E")})
        # Checks that mean the same thing for v1 and v2 (the automatic contracts differ, so ``success`` does not).
        claims = {x["claim_id"]: x for x in resp["claims"]} if resp else {}
        primary = [claims[i] for i in resp["reasoning"]["primary_claim_ids"] if i in claims] if resp else []
        prose = " ".join([resp["reasoning"]["weighing"], resp["explanation"]]+[x["statement"] for x in claims.values()]) if resp else ""
        common = dict(numbers_not_in_input=unsupported_numbers(prose, c["payload"]) if resp else None,
                      limit_cited_as_primary=any(x["role"] != "supports" for x in primary) if resp else None,
                      attempts=len(r["attempts"]), first_attempt_valid=bool(r["attempts"] and r["attempts"][0]["validation"]["valid"]))
        rows.append(dict(common, case_id=r["case_id"], kind=c["kind"], relation=c["relation"], success=r["success"],
                         errors=[e["code"] for e in r["validation"]["automatic_errors"]],
                         verdict=resp["verdict"] if resp else None, rule_verdict=draft_response(c["payload"])["verdict"],
                         passages_hitting_annotation=[k for k, p in passages.items() if hits(p)],
                         primary_cited_passages=cited,
                         primary_cites_annotated=bool(set(cited) & {k for k, p in passages.items() if hits(p)}),
                         melody_p=c["payload"]["pair"]["melody"]["p"], seconds=r["metadata"]["case_seconds"],
                         evidence_cited=sorted({e for x in (resp["claims"] if resp else []) for e in x["evidence_ids"]}),
                         knowledge_retrieved=[h["chunk_id"] for h in (r["metadata"].get("rag") or {}).get("retrieved", [])],
                         knowledge_cited=kcited))
    def tab(sel):
        out = dict(n=len(sel), valid=sum(r["success"] for r in sel),
                   first_attempt_valid=sum(r["first_attempt_valid"] for r in sel),
                   answered=sum(r["verdict"] is not None for r in sel),
                   with_number_not_in_input=sum(bool(r["numbers_not_in_input"]) for r in sel),
                   with_limit_cited_as_primary=sum(bool(r["limit_cited_as_primary"]) for r in sel),
                   verdict_equals_rule=sum(r["verdict"] == r["rule_verdict"] for r in sel),
                   rule={v: sum(r["rule_verdict"] == v for r in sel) for v in ("high_similarity", "review", "low_similarity")})
        for v in ("high_similarity", "review", "low_similarity", "insufficient_evidence", None):
            out[str(v)] = sum(r["verdict"] == v for r in sel)
        return out
    summary = dict(annotated_plag=tab([r for r in rows if r["relation"] == "plag"]),
                   annotated_remake=tab([r for r in rows if r["relation"] == "remake"]),
                   mismatched=tab([r for r in rows if r["kind"] == "mismatched_pair"]))
    ann = [r for r in rows if r["kind"] == "annotated_pair"]
    summary["localisation"] = dict(cases_with_a_passage_on_annotation=sum(bool(r["passages_hitting_annotation"]) for r in ann),
                                   primary_claims_cite_annotated_passage=sum(r["primary_cites_annotated"] for r in ann), n=len(ann))
    summary["median_seconds_per_case"] = float(np.median([r["seconds"] for r in rows])) if rows else None
    rag = [r["metadata"].get("rag") or dict(enabled=False) for r in results]
    on = [m for m in rag if m.get("enabled")]
    summary["rag"] = dict(enabled=bool(on), policy=sorted({m["policy"] for m in on}), cards_sha256=sorted({m["cards_sha256"] for m in on}),
                          uses_unreviewed_knowledge=any(m.get("uses_unreviewed_knowledge") for m in on),
                          cases_citing_knowledge=sum(bool(r["knowledge_cited"]) for r in rows))
    Path(args.out_dir, "report.json").write_text(json.dumps(dict(summary=summary, rows=rows), ensure_ascii=False, indent=1)+"\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def compare(args):
    """Same cases, two runs (e.g. --rag off vs strict): per-case verdict, evidence and knowledge differences."""
    a = {r["case_id"]: r for r in json.loads(Path(args.out_dir, "report.json").read_text())["rows"]}
    b = {r["case_id"]: r for r in json.loads(Path(args.compare_dir, "report.json").read_text())["rows"]}
    rows = []
    for cid in sorted(set(a) & set(b)):
        x, y = a[cid], b[cid]
        rows.append(dict(case_id=cid, kind=x["kind"], relation=x["relation"], verdict=[x["verdict"], y["verdict"]],
                         valid=[x["success"], y["success"]], primary_cites_annotated=[x["primary_cites_annotated"], y["primary_cites_annotated"]],
                         evidence_only_a=sorted(set(x["evidence_cited"]) - set(y["evidence_cited"])),
                         evidence_only_b=sorted(set(y["evidence_cited"]) - set(x["evidence_cited"])),
                         knowledge_cited=[x["knowledge_cited"], y["knowledge_cited"]]))
    summary = dict(n=len(rows), verdict_changed=sum(r["verdict"][0] != r["verdict"][1] for r in rows),
                   valid=[sum(r["valid"][i] for r in rows) for i in (0, 1)],
                   primary_cites_annotated=[sum(r["primary_cites_annotated"][i] for r in rows) for i in (0, 1)],
                   evidence_set_changed=sum(bool(r["evidence_only_a"] or r["evidence_only_b"]) for r in rows),
                   runs=[args.out_dir, args.compare_dir])
    Path(args.compare_dir, "compare.json").write_text(json.dumps(dict(summary=summary, rows=rows), ensure_ascii=False, indent=1)+"\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["build", "run", "report", "compare"])
    p.add_argument("--features", default="results/full/songpair/features")
    p.add_argument("--encoder", default="checkpoints/full/melody_equivariant.pt")
    p.add_argument("--heads", default="checkpoints/full/heads_mix.pt")
    p.add_argument("--csv", default="data/external/smp_dataset/smp_dataset.csv")
    p.add_argument("--key-elements", default="results/full/songpair/key_elements.json")
    p.add_argument("--corpus-tracks", default="data/fma_train_20261209/pitch_tracks/crepe")
    p.add_argument("--heldout-tracks", default="results/full/window_eval/pitch_tracks/crepe")
    p.add_argument("--fma-manifest", default="data/fma_eval_20261121/manifest.json")
    p.add_argument("--null-cache", default="results/full/songpair/factor_null.json")
    p.add_argument("--negatives", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cases", default="results/songpair_qwen/cases.json")
    p.add_argument("--out-dir", default="results/songpair_qwen/qwen4b")
    p.add_argument("--model-key", default="qwen4b")
    p.add_argument("--qwen-python", default=".venv-qwen/bin/python")
    p.add_argument("--gpus", default="0")
    p.add_argument("--protocol", default="songpair_reasoning_v2", choices=["songpair_reasoning_v1", "songpair_reasoning_v2"],
                   help="build: protocol written into payloads (v1 = before the response-format fix)")
    p.add_argument("--mask-titles", action="store_true", help="build: show the model 곡 A / 곡 B instead of song titles")
    p.add_argument("--no-trim-passages", dest="trim_passages", action="store_false",
                   help="build: keep whole alignment paths as passages (v1 behaviour)")
    p.add_argument("--rag", default="off", choices=["off", "strict", "pair", "none"],
                   help="knowledge retrieval: off (baseline) or a leakage policy; SMP evaluation requires strict")
    p.add_argument("--rag-k", type=int, default=3)
    p.add_argument("--rag-reviewed-only", action="store_true", help="retrieve only human_reviewed cards")
    p.add_argument("--allow-nonstrict-eval", action="store_true")
    p.add_argument("--compare-dir", help="compare: second run directory (out-dir is the first)")
    args = p.parse_args()
    Path(args.cases).parent.mkdir(parents=True, exist_ok=True)
    dict(build=build, run=run, report=report, compare=compare)[args.command](args)


if __name__ == "__main__":
    main()
