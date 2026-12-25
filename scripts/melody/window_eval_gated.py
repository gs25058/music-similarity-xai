"""Window-level evaluation of the gated melody front end.

Windows sung on both sides use the pitch track of the separated vocal, all others the melody head on the mix.
The vocal transcriber is chosen on FMA validation, and thresholds are percentiles of scores between random
validation windows of different songs.
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from src.models.melody_encoder import load_melody_encoder
from src.models.melody_input import best_shift_cosine, encode_window, notes_window, track_window, vocal_activity
from src.utils import auc, save_json

POP_STEMS = Path("results/full/window_eval/pop909_stems")
TRACKS = Path("results/full/window_eval/pitch_tracks")
TRANSCRIBERS = [("basic_pitch", None)] + [(t, c) for t in ("pesto", "crepe") for c in (0.3, 0.5, 0.7, 0.9)]


class GatedScorer:
    def __init__(self, posteriors, encoder, pop909_notes, gate):
        self.posteriors, self.encoder, self.gate = posteriors, encoder, gate
        self.pop909_notes = Path(pop909_notes) / "vocal_stems"

    def activity(self, w, s):
        if w["dataset"] == "fma":
            return w["vocal_activity"]["ab".index(s)]
        stem = Path(w[s]["mix"]).stem
        vocal = POP_STEMS / f"{stem}_vocals.flac"
        if not vocal.exists():
            return 0.0
        return vocal_activity(
            sf.read(vocal, dtype="float32")[0], sf.read(POP_STEMS / f"{stem}_accompaniment.flac", dtype="float32")[0]
        )

    def vocal(self, w, s, transcriber):
        name, threshold = transcriber
        side = w[s]
        stem, start = (
            (Path(side["vocal"]).stem, side["start"])
            if w["dataset"] == "fma"
            else (Path(side["mix"]).stem + "_vocals", 0.0)
        )
        if name == "basic_pitch":
            return notes_window(
                side["notes"] if w["dataset"] == "fma" else self.pop909_notes / f"{stem}.notes.json", start
            )
        track = TRACKS / name / f"{stem}.npz"
        return track_window(track, start, threshold) if track.exists() else None

    def similarity(self, a, b):
        if a is None or b is None or a.sum() < 1 or b.sum() < 1:
            return None
        return best_shift_cosine(encode_window(self.encoder, a), encode_window(self.encoder, b))

    def __call__(self, a, b, transcriber):
        """a and b are (window, side) tuples; returns the route and the score."""
        if all(self.activity(*x) >= self.gate for x in (a, b)):
            return "vocal", self.similarity(self.vocal(*a, transcriber), self.vocal(*b, transcriber))
        return "mix", self.similarity(*(self.posteriors[w[s]["post_mix"]] for w, s in (a, b)))


def compare_transcribers(windows, scorer):
    table = {}
    for name, threshold in TRANSCRIBERS:
        table[f"{name}@{threshold}"] = {}
        for split in ("validation", "test"):
            rows = [
                (w, scorer.similarity(*(scorer.vocal(w, s, (name, threshold)) for s in "ab")))
                for w in windows
                if w["dataset"] == "fma" and w["split"] == split
            ]
            rows = [(w, s) for w, s in rows if s is not None]
            pos, neg = [s for w, s in rows if w["target"] == 1], [s for w, s in rows if w["target"] != 1]
            borrow, hard = ([s for w, s in rows if w["kind"] == k] for k in ("melody_borrow", "hard_negative"))
            table[f"{name}@{threshold}"][split] = dict(
                auc=auc(pos, neg), borrow_vs_hard=auc(borrow, hard), n_pos=len(pos), n_neg=len(neg)
            )
    return table


def null_thresholds(windows, scorer, transcriber, count, seed):
    def song(w):
        return w["dataset"], Path(w["a"]["mix"]).stem.split("_")[1] if w["dataset"] == "pop909" else w["a"]["mix"]

    rng = np.random.default_rng(seed)
    pool = [w for w in windows if w["split"] == "validation"]
    null = collections.defaultdict(list)
    for _ in range(count * 5):
        if sum(len(v) for v in null.values()) >= count:
            break
        a, b = pool[rng.integers(len(pool))], pool[rng.integers(len(pool))]
        if song(a) == song(b):
            continue
        route, score = scorer((a, "a"), (b, "a"), transcriber)
        if score is not None:
            null[route].append(score)
    return {
        route: dict(q95=float(np.percentile(v, 95)), q99=float(np.percentile(v, 99)), n=len(v))
        for route, v in null.items()
        if len(v) >= 30
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="results/full/window_eval")
    p.add_argument("--encoder", default="checkpoints/full/melody_equivariant.pt")
    p.add_argument("--pop909-notes", default="results/full/window_eval/pop909_notes")
    p.add_argument("--null-pairs", type=int, default=3000)
    p.add_argument("--gate", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--report", default="results/full/window_eval/gated_report.json")
    args = p.parse_args()
    windows = json.loads((Path(args.dir) / "windows.json").read_text())["windows"]
    posteriors = np.load(Path(args.dir) / "posteriors.npy").astype(np.float32)
    scorer = GatedScorer(posteriors, load_melody_encoder(args.encoder), args.pop909_notes, args.gate)

    transcribers = compare_transcribers(windows, scorer)
    best = max(TRANSCRIBERS, key=lambda t: transcribers[f"{t[0]}@{t[1]}"]["validation"]["auc"] or 0)
    thresholds = null_thresholds(windows, scorer, best, args.null_pairs, args.seed)
    rows = []
    for w in windows:
        route, score = scorer((w, "a"), (w, "b"), best)
        rows.append(
            dict(dataset=w["dataset"], split=w["split"], kind=w["kind"], target=w["target"], route=route, score=score)
        )

    def rate(selected, q):
        return float(np.mean([r["route"] in thresholds and r["score"] >= thresholds[r["route"]][q] for r in selected]))

    results = {}
    for dataset in ("pop909", "fma"):
        test = [r for r in rows if r["dataset"] == dataset and r["split"] == "test" and r["score"] is not None]
        pos, neg = [r for r in test if r["target"] == 1], [r for r in test if r["target"] == 0]
        by_kind = {k: [r for r in test if r["kind"] == k] for k in sorted({r["kind"] for r in test})}

        def kind_auc(a, b):
            return auc([r["score"] for r in by_kind.get(a, [])], [r["score"] for r in by_kind.get(b, [])])

        entry = dict(
            n=len(test),
            routes=collections.Counter(r["route"] for r in test),
            auc=auc([r["score"] for r in pos], [r["score"] for r in neg]),
            **{q: dict(tpr=rate(pos, q), fpr=rate(neg, q)) for q in ("q95", "q99")},
        )
        if dataset == "fma":
            entry.update(
                borrow_vs_hard_negative_auc=kind_auc("melody_borrow", "hard_negative"),
                insertion_vs_control_auc=kind_auc("insertion", "insertion_control"),
                kind_detect_q95={k: rate(v, "q95") for k, v in by_kind.items()},
            )
        results[dataset] = entry
    report = dict(
        gate_vocal_activity=args.gate,
        transcriber=f"{best[0]}@{best[1]}",
        transcriber_choice=transcribers,
        null_thresholds=thresholds,
        results=results,
    )
    save_json(args.report, report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
