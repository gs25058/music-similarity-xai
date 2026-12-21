"""Gated melody front-end with label-free thresholds (window level), and vocal pitch-tracker choice.

Front-end choice per window pair, without knowing the dataset: Demucs separates each side; if
the vocal is active on both sides (0.5 s frames with vocal RMS > 0.1 x accompaniment RMS, at least
half of the window) the melody is a voice -> monophonic/polyphonic transcription of the vocal stem;
otherwise the melody head on the mixture. Both routes feed the same frozen equivariant encoder.

Thresholds without labels: the 95th / 99th percentile of the gated score over random pairs of
windows from different songs (different artists for FMA) in the validation split, per route,
since routes produce scores on different scales. Applied unchanged to the test split.

Vocal transcriber choice: basic-pitch notes vs PESTO vs CREPE (confidence thresholds), chosen on
FMA validation only (borrow-vs-negatives AUC), then reported on test.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import soundfile as sf
import torch

from window_eval import FRAMES, FPS, WIN, activity, auc, notes_pc

POP_STEMS = Path("results/full/window_eval/pop909_stems")
TRACKS = Path("results/full/window_eval/pitch_tracks")


def track_pc(tracker, vocal_path, start, threshold):
    f = TRACKS/tracker/(Path(vocal_path).stem+".npz")
    if not f.exists():
        return None
    d = np.load(f)
    a = int(round(start*FPS))
    midi, conf = d["midi"][a:a+FRAMES], d["confidence"][a:a+FRAMES]
    pc = np.zeros((FRAMES, 12), np.float32)
    ok = np.isfinite(midi) & (conf >= threshold)
    idx = np.flatnonzero(ok)
    pc[idx, np.round(midi[idx]).astype(int) % 12] = 1
    return pc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results/full/window_eval")
    p.add_argument("--encoder", default="checkpoints/full/melody_equivariant.pt")
    p.add_argument("--pop909-notes", default="results/full/window_eval/pop909_notes")
    p.add_argument("--null-pairs", type=int, default=3000)
    p.add_argument("--gate", type=float, default=.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--report", default="results/full/window_eval/gated_report.json")
    args = p.parse_args()
    from src.melody_encoder import EquivariantMelodyEncoder
    d = Path(args.dir)
    meta = json.loads((d/"windows.json").read_text())
    windows, posts = meta["windows"], np.load(d/"posteriors.npy").astype(np.float32)
    ck = torch.load(args.encoder, map_location="cpu", weights_only=True)
    enc = EquivariantMelodyEncoder(**ck["config"]).eval()
    enc.load_state_dict(ck["state_dict"])

    def encode(x):
        with torch.no_grad():
            return enc(torch.tensor(x)[None], torch.ones(1, FRAMES, dtype=torch.bool))[0].numpy()

    def sim(za, zb):
        return float(max((za*np.roll(zb, k, -1)).sum() for k in range(12)))

    # ---- per-side inputs -------------------------------------------------------------------------------
    def side_activity(w, s):
        side = w[s]
        if w["dataset"] == "fma":
            return w["vocal_activity"][0 if s == "a" else 1]
        stem = Path(side["mix"]).stem
        v, a = POP_STEMS/f"{stem}_vocals.flac", POP_STEMS/f"{stem}_accompaniment.flac"
        if not v.exists():
            return None
        return activity(sf.read(v, dtype="float32")[0], sf.read(a, dtype="float32")[0])

    def vocal_input(w, s, front, thr=None):
        side = w[s]
        if w["dataset"] == "fma":
            vocal, notes, start = side["vocal"], side["notes"], side["start"]
        else:
            stem = Path(side["mix"]).stem
            vocal, notes, start = str(POP_STEMS/f"{stem}_vocals.flac"), str(Path(args.pop909_notes)/"vocal_stems"/f"{stem}_vocals.notes.json"), 0.
        if front == "basic_pitch":
            return notes_pc(notes, start)
        return track_pc(front, vocal, start, thr)

    def mix_input(w, s):
        return posts[w[s]["post_mix"]]

    # ---- vocal transcriber choice on FMA validation -------------------------------------------------------
    fronts = [("basic_pitch", None)]+[(t, c) for t in ("pesto", "crepe") for c in (.3, .5, .7, .9)]
    choice = {}
    for split in ("validation", "test"):
        for front, thr in fronts:
            pos, neg, hard, borrow = [], [], [], []
            for w in windows:
                if w["dataset"] != "fma" or w["split"] != split:
                    continue
                xa, xb = vocal_input(w, "a", front, thr), vocal_input(w, "b", front, thr)
                if xa is None or xb is None or xa.sum() < 1 or xb.sum() < 1:
                    continue
                s = sim(encode(xa), encode(xb))
                (pos if w["target"] == 1 else neg).append(s)
                if w["kind"] == "hard_negative":
                    hard.append(s)
                if w["kind"] == "melody_borrow":
                    borrow.append(s)
            choice.setdefault(f"{front}@{thr}", {})[split] = dict(auc=auc(pos, neg), borrow_vs_hard=auc(borrow, hard),
                                                                 n_pos=len(pos), n_neg=len(neg))
    best = max(fronts, key=lambda f: choice[f"{f[0]}@{f[1]}"]["validation"]["auc"] or 0)
    print(json.dumps(dict(transcriber_choice={k: {s: round(v[s]["auc"] or 0, 3) for s in v} for k, v in choice.items()},
                          chosen=f"{best[0]}@{best[1]}")), flush=True)

    # ---- gated scoring ---------------------------------------------------------------------------------------
    def gated(w_a, s_a, w_b, s_b, front=best):
        act = [side_activity(w_a, s_a), side_activity(w_b, s_b)]
        route = "vocal" if all(x is not None and x >= args.gate for x in act) else "mix"
        if route == "vocal":
            xa, xb = vocal_input(w_a, s_a, *front), vocal_input(w_b, s_b, *front)
        else:
            xa, xb = mix_input(w_a, s_a), mix_input(w_b, s_b)
        if xa is None or xb is None or xa.sum() < 1 or xb.sum() < 1:
            return route, None
        return route, sim(encode(xa), encode(xb))

    rows = []
    for w in windows:
        route, score = gated(w, "a", w, "b")
        rows.append(dict(dataset=w["dataset"], split=w["split"], kind=w["kind"], target=w["target"], route=route, score=score))

    # label-free null: random validation window pairs from different songs (A sides), routed the same way
    rng = np.random.default_rng(args.seed)
    pool = [w for w in windows if w["split"] == "validation"]
    song = lambda w: (w["dataset"], Path(w["a"]["mix"]).stem.split("_")[1] if w["dataset"] == "pop909" else w["a"]["mix"])
    null = collections.defaultdict(list)
    tries = 0
    while sum(len(v) for v in null.values()) < args.null_pairs and tries < args.null_pairs*5:
        tries += 1
        wa, wb = pool[rng.integers(len(pool))], pool[rng.integers(len(pool))]
        if song(wa) == song(wb):
            continue
        route, score = gated(wa, "a", wb, "a")
        if score is not None:
            null[route].append(score)
    thresholds = {r: dict(q95=float(np.percentile(v, 95)), q99=float(np.percentile(v, 99)), n=len(v)) for r, v in null.items() if len(v) >= 30}
    report = dict(status="gated_front_end_label_free_thresholds", gate_vocal_activity=args.gate, transcriber=f"{best[0]}@{best[1]}",
                  transcriber_choice=choice, null_thresholds=thresholds, results={})
    for ds in ("pop909", "fma"):
        test = [r for r in rows if r["dataset"] == ds and r["split"] == "test" and r["score"] is not None]
        pos = [r["score"] for r in test if r["target"] == 1]
        neg = [r["score"] for r in test if r["target"] == 0]
        e = dict(n=len(test), routes=dict(collections.Counter(r["route"] for r in test)), auc=auc(pos, neg))
        for q in ("q95", "q99"):
            hit = lambda r: r["route"] in thresholds and r["score"] >= thresholds[r["route"]][q]
            e[q] = dict(tpr=float(np.mean([hit(r) for r in test if r["target"] == 1])),
                        fpr=float(np.mean([hit(r) for r in test if r["target"] == 0])))
        if ds == "fma":
            by = lambda k: [r["score"] for r in test if r["kind"] == k]
            e["borrow_vs_hard_negative_auc"] = auc(by("melody_borrow"), by("hard_negative"))
            e["insertion_vs_control_auc"] = auc(by("insertion"), by("insertion_control"))
            e["kind_detect_q95"] = {k: float(np.mean([hit_ for hit_ in [(r["route"] in thresholds and r["score"] >= thresholds[r["route"]]["q95"]) for r in test if r["kind"] == k]]))
                                    for k in sorted({r["kind"] for r in test})}
        report["results"][ds] = e
    Path(args.report).write_text(json.dumps(report, indent=1)+"\n")
    print(json.dumps(dict(null_thresholds=thresholds, results=report["results"]), indent=1))


if __name__ == "__main__":
    main()
