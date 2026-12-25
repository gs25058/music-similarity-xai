"""Evidence payloads for SMP song pairs (build), Qwen reasoning over them (run) and its evaluation (report, compare)."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from src.explain.rag_context import RAG_MODES, retrieve
from src.explain.reasoning import V1, V2, VERDICTS, draft_response, expand_v2, fact_catalog, unsupported_numbers
from src.songpair.alignment import FPS, WIN, normalise, passage_paths, route_matrix, signed_shift
from src.songpair.key_elements import NgramCorpus, salience, track_to_notes
from src.songpair.scoring import FACTORS, SMP_CSV, available_songs, load_scorer, smp_pairs, smp_track, unrelated_pairs

DECODING = dict(
    json_constraints=True,
    prose_filter="korean",
    forbid_numeric_prose=False,
    repetition_penalty=1.05,
    no_repeat_ngram=0,
    max_new_tokens=2304,
    max_claims=10,
    max_retries=1,
)


def mismatch_draw(pairs, count, seed):
    """[(key of A, key of B)] of re-paired songs that never join two annotated partners."""
    rng = np.random.default_rng(seed)
    keys = sorted(pairs)
    related = {frozenset((q["a"], q["b"])) for q in pairs.values()}
    out = []
    for key in rng.choice(keys, size=min(10, count), replace=False):
        out.append((int(key), int(rng.choice([k for k in keys if k != key]))))
    rest = [k for k in keys if k not in {a for a, _ in out}]
    for key in rng.permutation(rest)[: max(0, count - len(out))]:
        a = pairs[int(key)]["a"]
        options = [k for k in keys if k != key and pairs[k]["b"] != a and frozenset((a, pairs[k]["b"])) not in related]
        out.append((int(key), int(rng.choice(options))))
    return out


def mask_titles(payload):
    songs = {k: {**v, "title": f"곡 {k.upper()}"} for k, v in payload["songs"].items()}
    return {**payload, "songs": songs}


def upper_tail(null, x):
    return float((1 + sum(v >= x for v in null)) / (1 + len(null)))


def cached(path, compute):
    path = Path(path)
    if not path.exists():
        path.write_text(json.dumps(compute()) + "\n")
    return json.loads(path.read_text())


def rarity_reference(corpus_tracks, heldout_tracks, manifest):
    """N-gram corpus of the FMA training vocals and sorted surprise of held-out FMA windows."""
    corpus = NgramCorpus(4, "interval")
    for track in sorted(Path(corpus_tracks).glob("*.npz")):
        with np.load(track) as d:
            corpus.add(track_to_notes(d["midi"], d["confidence"]))
    held, n = [], int(WIN * FPS)
    for song in json.loads(Path(manifest).read_text())["songs"]:
        track = Path(heldout_tracks) / f"{song['track_id']:06d}_vocals.npz"
        if song["split"] not in ("validation", "test") or not track.exists():
            continue
        with np.load(track) as d:
            midi, conf = d["midi"], d["confidence"]
        for a in range(0, len(midi) - n, n):
            m, c = midi[a : a + n], conf[a : a + n]
            if (np.isfinite(m) & (c >= 0.5)).mean() >= 0.3:
                r = corpus.rarity(track_to_notes(m, c))
                if r["status"] == "available":
                    held.append(r["mean_surprise_bits"])
    return corpus, np.sort(held)


class PayloadBuilder:
    def __init__(self, args):
        self.args = args
        self.songs, self.scorer = load_scorer(args.encoder, args.heads, args.features)
        have = available_songs(args.features)
        self.pairs, _ = smp_pairs(args.csv, have)
        self.titles = {}
        for q in self.pairs.values():
            self.titles.update({q["a"]: q["title_a"], q["b"]: q["title_b"]})
        self.q95 = json.loads(Path(args.key_elements).read_text())["thresholds"]["melody"]
        unrelated = unrelated_pairs(have, 300, np.random.default_rng(0))
        self.null = cached(args.null_cache, lambda: self.factor_null(unrelated))
        self.run_null = cached(
            Path(args.null_cache).with_name("passage_run_null.json"),
            lambda: [self.longest_run(*pair) for pair in unrelated],
        )
        self.corpus, self.held = rarity_reference(args.corpus_tracks, args.heldout_tracks, args.fma_manifest)
        print(f"rarity corpus {self.corpus.documents} songs; held-out windows {len(self.held)}", flush=True)
        self.reliability = self.describe_reliability()

    def factor_null(self, unrelated):
        scores = [self.scorer.scores(*pair) for pair in unrelated]
        return {f: [s[f]["sw_norm"] for s in scores] for f in FACTORS}

    def longest_run(self, a, b):
        melody, shift = self.scorer.matrices(a, b)["melody"]
        raw = route_matrix(self.songs.get(a), self.songs.get(b), WIN)[0]
        return max([p["net"] for p in passage_paths(melody, shift, raw, self.q95)] or [0])

    def describe_reliability(self):
        return dict(
            validation=dict(
                source="SMP song pairs (docs/experiments.md)",
                song_pair_auc_melody=dict(all=0.80, plagiarism=0.74, remake=0.92),
                passage_auc_vs_same_song_other_passage=dict(all=0.74, plagiarism=0.65, remake=0.84),
                passage_localisation_top1=dict(all=0.47, plagiarism=0.31, remake=0.66),
            ),
            threshold=dict(
                null="300 unrelated FMA song pairs (different artists)",
                p_value="upper tail",
                alpha=0.05,
                window_q95=round(self.q95, 3),
            ),
            rarity_corpus=dict(
                songs=self.corpus.documents,
                source="CREPE transcriptions of FMA training-split vocals",
                ngram="4 successive intervals",
                heldout_windows=int(len(self.held)),
            ),
            passage_run=dict(
                null="max densest-run net count over passages of the same 300 unrelated FMA pairs",
                q95=float(np.quantile(self.run_null, 0.95)),
            ),
            rhythm=dict(
                status="excluded", reason="rhythm head and vocal IOI rhythm did not separate matched passages on SMP"
            ),
        )

    def rarity(self, notes):
        r = self.corpus.rarity(notes)
        if r["status"] != "available":
            return r
        percentile = round(100 * float(np.searchsorted(self.held, r["mean_surprise_bits"])) / max(1, len(self.held)))
        return dict(
            status="available",
            mean_surprise_bits=r["mean_surprise_bits"],
            heldout_percentile=percentile,
            unseen_share=r["unseen_share"],
            ngrams=r["ngrams"],
        )

    def passages(self, a, b, melody, shift):
        A, B = self.songs.get(a), self.songs.get(b)
        raw = route_matrix(A, B, WIN)[0]
        self_similarity = normalise(route_matrix(A, A, WIN)[0])
        with np.load(smp_track(a)) as d:
            midi, conf = d["midi"], d["confidence"]
        out = []
        for k, found in enumerate(passage_paths(melody, shift, raw, self.q95), 1):
            path, span = found["path"], found["span"]
            if self.args.trim_passages and span and span[1] - span[0] >= 2:
                path = path[span[0] : span[1]]
            shifts = [int(shift[i, j]) for i, j in path]
            common = max(set(shifts), key=shifts.count)
            a0, a1 = float(A["starts"][path[0][0]]), float(A["starts"][path[-1][0]] + WIN)
            b0, b1 = float(B["starts"][path[0][1]]), float(B["starts"][path[-1][1]] + WIN)
            s = salience(
                self_similarity,
                path[len(path) // 2][0],
                A["starts"],
                WIN,
                threshold=1.5,
                song_seconds=float(A["starts"][-1] + WIN),
            )
            frames = slice(int(a0 * FPS), int(min(a1, a0 + 30.0) * FPS))
            passage = dict(
                evidence_id=f"E00{k}",
                a=[round(a0, 1), round(a1, 1)],
                b=[round(b0, 1), round(b1, 1)],
                aligned_windows=len(path),
                path_windows=len(found["path"]),
                alignment_score=round(found["score"], 2),
                b_transposition_semitones=signed_shift(common),
                transposition_consistency=round(shifts.count(common) / len(shifts), 2),
                windows_above_unrelated_q95=round(float(np.mean([raw[i, j] >= self.q95 for i, j in path])), 2),
                salience=dict(repetitions=s["repetitions"], song_share=s["song_share"]),
                rarity=self.rarity(track_to_notes(midi[frames], conf[frames])),
            )
            if self.args.trim_passages:
                passage.update(
                    run_net_windows=int(found["net"]), run_net_p=round(upper_tail(self.run_null, found["net"]), 3)
                )
            out.append(passage)
        return out

    def payload(self, a, b):
        matrices = self.scorer.matrices(a, b)
        scores = self.scorer.scores(a, b, matrices)
        songs = {
            k: dict(title=self.titles.get(s, s), seconds=round(float(self.songs.get(s)["starts"][-1] + WIN)))
            for k, s in (("a", a), ("b", b))
        }
        pair = {
            f: dict(alignment_per_window=round(v["sw_norm"], 3), p=round(upper_tail(self.null[f], v["sw_norm"]), 3))
            for f, v in scores.items()
        }
        return dict(
            protocol=self.args.protocol,
            language_mode="ko_ko",
            songs=songs,
            pair=pair,
            passages=self.passages(a, b, *matrices["melody"]),
            reliability=self.reliability,
        )


def build(args):
    builder = PayloadBuilder(args)
    pairs, cases = builder.pairs, []
    for key in sorted(pairs):
        q = pairs[key]
        cases.append(
            dict(
                case_id=f"pair{key:02d}",
                kind="annotated_pair",
                relation=q["relation"],
                a=q["a"],
                b=q["b"],
                evaluation_only=dict(annotations=q["annotations"]),
            )
        )
    for n, (key, other) in enumerate(mismatch_draw(pairs, args.negatives, args.seed)):
        cases.append(
            dict(
                case_id=f"mismatch{n:02d}",
                kind="mismatched_pair",
                relation=None,
                a=pairs[key]["a"],
                b=pairs[other]["b"],
                evaluation_only=dict(annotations=[], note=f"A of pair {key}, B of pair {other}"),
            )
        )
    for c in cases:
        payload = builder.payload(c["a"], c["b"])
        c["evaluation_only"]["titles"] = [payload["songs"][k]["title"] for k in ("a", "b")]
        c["payload"] = mask_titles(payload) if args.mask_titles else payload
        print(f"built {c['case_id']}", flush=True)
    Path(args.cases).write_text(json.dumps(cases, ensure_ascii=False, indent=1, default=float) + "\n")
    print(f"wrote {len(cases)} cases to {args.cases}")


def attach_knowledge(cases, mode, k=3, reviewed_only=False, allow_nonstrict_eval=False):
    """Add retrieved knowledge to each payload; the query uses the measured facts only."""
    if mode not in RAG_MODES:
        raise ValueError(mode)
    if mode == "off":
        return cases
    if (
        mode != "strict"
        and not allow_nonstrict_eval
        and any(c["kind"] in ("annotated_pair", "mismatched_pair") for c in cases)
    ):
        raise SystemExit(
            f"--rag {mode} on SMP evaluation cases leaks held-out cards; use strict or --allow-nonstrict-eval"
        )
    out = []
    for c in cases:
        payload = dict(c["payload"])
        payload["knowledge"], payload["rag_meta"] = retrieve(
            payload, fact_catalog(c["payload"]), policy=mode, k=k, reviewed_only=reviewed_only
        )
        out.append({**c, "payload": payload})
    return out


def read_progress(out):
    rows = {}
    for f in sorted(Path(out).glob("progress_*.jsonl")):
        for line in f.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # truncated by an interrupted worker
                continue
            rows[row["case_id"]] = row
    return list(rows.values())


def run(args):
    cases = json.loads(Path(args.cases).read_text())
    cases = attach_knowledge(cases, args.rag, args.rag_k, args.rag_reviewed_only, args.allow_nonstrict_eval)
    out, gpus = Path(args.out_dir), args.gpus.split(",")
    out.mkdir(parents=True, exist_ok=True)
    (out / "rag_manifest.json").write_text(
        json.dumps(
            dict(
                mode=args.rag,
                k=args.rag_k,
                reviewed_only=args.rag_reviewed_only,
                cases={c["case_id"]: c["payload"].get("rag_meta") for c in cases},
            ),
            ensure_ascii=False,
            indent=1,
        )
        + "\n"
    )
    done = {r["case_id"] for r in read_progress(out)}
    todo = [c for c in cases if c["case_id"] not in done]
    print(f"{len(done)} done, {len(todo)} to run", flush=True)
    workers = []
    for k, gpu in enumerate(gpus):
        part = todo[k :: len(gpus)]
        if not part:
            continue
        request = dict(
            device="cuda" if gpu else "cpu",
            config=dict(model_key=args.model_key, decoding=DECODING),
            progress_file=str(out / f"progress_{k}.jsonl"),
            requests=[dict(case_id=c["case_id"], payload=c["payload"]) for c in part],
        )
        (out / f"request_{k}.json").write_text(json.dumps(request, ensure_ascii=False) + "\n")
        with (
            (out / f"request_{k}.json").open() as stdin,
            (out / f"result_{k}.json").open("w") as stdout,
            (out / f"worker_{k}.log").open("w") as log,
        ):
            workers.append(
                subprocess.Popen(
                    [args.qwen_python, "-m", "scripts.explain.qwen_worker"],
                    stdin=stdin,
                    stdout=stdout,
                    stderr=log,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
                )
            )
    if any([w.wait() for w in workers]):
        raise SystemExit(f"a worker failed; see {out}/worker_*.log and run the same command again to continue")


def evaluate_case(row, case):
    payload = case["payload"]
    response = row["result"] or (row["attempts"][-1]["response"] if row["attempts"] else None)
    if response and payload.get("protocol") == V2:
        response = expand_v2(response, payload)

    def on_annotation(p):
        return any(
            p["a"][0] - 5 <= ta <= p["a"][1] + 5 and p["b"][0] - 5 <= tb <= p["b"][1] + 5
            for ta, tb in case["evaluation_only"]["annotations"]
        )

    hits = [p["evidence_id"] for p in payload["passages"] if on_annotation(p)]
    claims = {x["claim_id"]: x for x in response["claims"]} if response else {}
    primary = [claims[i] for i in response["reasoning"]["primary_claim_ids"] if i in claims] if response else []
    cited = sorted({e for x in primary for e in x["evidence_ids"] if e.startswith("E")})
    prose = (
        " ".join(
            [response["reasoning"]["weighing"], response["explanation"]] + [x["statement"] for x in claims.values()]
        )
        if response
        else ""
    )
    return dict(
        numbers_not_in_input=unsupported_numbers(prose, payload) if response else None,
        limit_cited_as_primary=any(x["role"] != "supports" for x in primary) if response else None,
        attempts=len(row["attempts"]),
        first_attempt_valid=bool(row["attempts"] and row["attempts"][0]["validation"]["valid"]),
        case_id=row["case_id"],
        kind=case["kind"],
        relation=case["relation"],
        success=row["success"],
        errors=[e["code"] for e in row["validation"]["automatic_errors"]],
        verdict=response["verdict"] if response else None,
        rule_verdict=draft_response(payload)["verdict"],
        passages_hitting_annotation=hits,
        primary_cited_passages=cited,
        primary_cites_annotated=bool(set(cited) & set(hits)),
        melody_p=payload["pair"]["melody"]["p"],
        seconds=row["metadata"]["case_seconds"],
        evidence_cited=sorted({e for x in claims.values() for e in x["evidence_ids"]}),
        knowledge_retrieved=[h["chunk_id"] for h in (row["metadata"].get("rag") or {}).get("retrieved", [])],
        knowledge_cited=list(dict.fromkeys(response["reasoning"].get("knowledge_ids", []))) if response else [],
    )


def tabulate(rows):
    out = dict(
        n=len(rows),
        valid=sum(r["success"] for r in rows),
        first_attempt_valid=sum(r["first_attempt_valid"] for r in rows),
        answered=sum(r["verdict"] is not None for r in rows),
        with_number_not_in_input=sum(bool(r["numbers_not_in_input"]) for r in rows),
        with_limit_cited_as_primary=sum(bool(r["limit_cited_as_primary"]) for r in rows),
        verdict_equals_rule=sum(r["verdict"] == r["rule_verdict"] for r in rows),
        rule={v: sum(r["rule_verdict"] == v for r in rows) for v in VERDICTS[:3]},
    )
    return dict(out, **{str(v): sum(r["verdict"] == v for r in rows) for v in (*VERDICTS, None)})


def report(args):
    cases = {c["case_id"]: c for c in json.loads(Path(args.cases).read_text())}
    results = read_progress(args.out_dir)
    rows = [evaluate_case(r, cases[r["case_id"]]) for r in results]
    annotated = [r for r in rows if r["kind"] == "annotated_pair"]
    rag = [m for m in (r["metadata"].get("rag") or {} for r in results) if m.get("enabled")]
    summary = dict(
        annotated_plag=tabulate([r for r in rows if r["relation"] == "plag"]),
        annotated_remake=tabulate([r for r in rows if r["relation"] == "remake"]),
        mismatched=tabulate([r for r in rows if r["kind"] == "mismatched_pair"]),
        localisation=dict(
            cases_with_a_passage_on_annotation=sum(bool(r["passages_hitting_annotation"]) for r in annotated),
            primary_claims_cite_annotated_passage=sum(r["primary_cites_annotated"] for r in annotated),
            n=len(annotated),
        ),
        median_seconds_per_case=float(np.median([r["seconds"] for r in rows])) if rows else None,
        rag=dict(
            enabled=bool(rag),
            policy=sorted({m["policy"] for m in rag}),
            cards_sha256=sorted({m["cards_sha256"] for m in rag}),
            uses_unreviewed_knowledge=any(m.get("uses_unreviewed_knowledge") for m in rag),
            cases_citing_knowledge=sum(bool(r["knowledge_cited"]) for r in rows),
        ),
    )
    Path(args.out_dir, "report.json").write_text(
        json.dumps(dict(summary=summary, rows=rows), ensure_ascii=False, indent=1) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def compare(args):
    """Per-case differences between two runs over the same cases."""
    a = {r["case_id"]: r for r in json.loads(Path(args.out_dir, "report.json").read_text())["rows"]}
    b = {r["case_id"]: r for r in json.loads(Path(args.compare_dir, "report.json").read_text())["rows"]}
    rows = []
    for cid in sorted(set(a) & set(b)):
        x, y = a[cid], b[cid]
        rows.append(
            dict(
                case_id=cid,
                kind=x["kind"],
                relation=x["relation"],
                verdict=[x["verdict"], y["verdict"]],
                valid=[x["success"], y["success"]],
                primary_cites_annotated=[x["primary_cites_annotated"], y["primary_cites_annotated"]],
                evidence_only_a=sorted(set(x["evidence_cited"]) - set(y["evidence_cited"])),
                evidence_only_b=sorted(set(y["evidence_cited"]) - set(x["evidence_cited"])),
                knowledge_cited=[x["knowledge_cited"], y["knowledge_cited"]],
            )
        )
    summary = dict(
        n=len(rows),
        verdict_changed=sum(r["verdict"][0] != r["verdict"][1] for r in rows),
        valid=[sum(r["valid"][i] for r in rows) for i in (0, 1)],
        primary_cites_annotated=[sum(r["primary_cites_annotated"][i] for r in rows) for i in (0, 1)],
        evidence_set_changed=sum(bool(r["evidence_only_a"] or r["evidence_only_b"]) for r in rows),
        runs=[args.out_dir, args.compare_dir],
    )
    Path(args.compare_dir, "compare.json").write_text(
        json.dumps(dict(summary=summary, rows=rows), ensure_ascii=False, indent=1) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["build", "run", "report", "compare"])
    p.add_argument("--features", default="results/full/songpair/features")
    p.add_argument("--encoder", default="checkpoints/full/melody_equivariant.pt")
    p.add_argument("--heads", default="checkpoints/full/heads_mix.pt")
    p.add_argument("--csv", default=SMP_CSV)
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
    p.add_argument("--protocol", default=V2, choices=[V1, V2], help="build: response protocol")
    p.add_argument("--mask-titles", action="store_true", help="build: replace song titles by 곡 A and 곡 B")
    p.add_argument(
        "--no-trim-passages",
        dest="trim_passages",
        action="store_false",
        help="build: keep whole alignment paths as passages",
    )
    p.add_argument(
        "--rag",
        default="off",
        choices=["off", "strict", "pair", "none"],
        help="run: knowledge retrieval policy; SMP evaluation requires strict",
    )
    p.add_argument("--rag-k", type=int, default=3)
    p.add_argument("--rag-reviewed-only", action="store_true", help="retrieve only human_reviewed cards")
    p.add_argument("--allow-nonstrict-eval", action="store_true")
    p.add_argument("--compare-dir", help="compare: second run directory (out-dir is the first)")
    args = p.parse_args()
    Path(args.cases).parent.mkdir(parents=True, exist_ok=True)
    dict(build=build, run=run, report=report, compare=compare)[args.command](args)


if __name__ == "__main__":
    main()
