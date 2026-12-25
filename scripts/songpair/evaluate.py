"""Song-pair and segment retrieval on SMP with aligned A x B window matrices."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.models.factor_model import load_factor_model
from src.models.melody_encoder import load_melody_encoder
from src.songpair.alignment import (
    GAP,
    HOP,
    RHYTHM_WEIGHT,
    SCALES,
    SHIFT_PENALTY,
    THETA,
    Songs,
    multi_scale_melody,
    multi_scale_rhythm,
    normalise,
    route_matrix,
    smith_waterman,
)
from src.songpair.scoring import SMP_CSV, available_songs, smp_pairs, unrelated_pairs
from src.utils import auc, save_json

METHODS = ("raw10", "norm10", "multi", "multi_rhythm")
SONG_SCORES = ("raw_max", "norm_max", "sw", "sw_norm")
RELATIONS = ("all", "plag", "remake")


def pair_matrices(a, b):
    raw, shift, both = route_matrix(a, b, 10.0)
    multi = multi_scale_melody(a, b)
    combined = multi + RHYTHM_WEIGHT * multi_scale_rhythm(a, b)
    return dict(
        raw10=raw, norm10=normalise(raw, both), multi=multi, multi_rhythm=combined, sw=smith_waterman(combined, shift)
    )


def song_score(v):
    sw, path = v["sw"]
    return dict(
        sw=sw,
        sw_norm=sw / max(1, min(v["multi_rhythm"].shape)),
        path_cells=len(path),
        raw_max=float(v["raw10"].max()),
        norm_max=float(v["multi_rhythm"].max()),
    )


def nearest(starts, t):
    return int(np.argmin(np.abs(starts - t)))


def segment_rows(segments, pairs, songs, matrices, rng):
    """Annotated cell, a distant cell of the same pair and a random cell of another pair for every segment."""
    rows = []
    for s in segments:
        starts_b = songs.get(s["b"])["starts"]
        i, j = nearest(songs.get(s["a"])["starts"], s["ta"]), nearest(starts_b, s["tb"])
        annotated = [
            nearest(starts_b, x["tb"]) for x in segments if (x["pair"], x["a"], x["b"]) == (s["pair"], s["a"], s["b"])
        ]
        far = [q for q in range(len(starts_b)) if all(abs(q - u) * HOP >= 20 for u in annotated)]
        within = int(rng.choice(far)) if far else None
        others = [p for k, p in pairs.items() if k != s["pair"]]
        other = others[rng.integers(len(others))]
        cross = int(rng.integers(len(songs.get(other["b"])["starts"])))
        rows.append(
            dict(
                segment=s,
                own=matrices(s["a"], s["b"]),
                other=matrices(s["a"], other["b"]),
                i=i,
                j=j,
                within=within,
                cross=cross,
            )
        )
    return rows


def segment_metrics(rows, method, songs):
    pos = [r["own"][method][r["i"], r["j"]] for r in rows]
    within = [r["own"][method][r["i"], r["within"]] for r in rows if r["within"] is not None]
    cross = [r["other"][method][r["i"], r["cross"]] for r in rows]
    hits = []
    for r in rows:
        starts = songs.get(r["segment"]["b"])["starts"]
        hits.append([abs(starts[k] - r["segment"]["tb"]) <= 5 for k in np.argsort(r["own"][method][r["i"]])[::-1][:3]])
    return dict(
        auc_within=auc(pos, within),
        auc_cross=auc(pos, cross),
        hit1=float(np.mean([h[0] for h in hits])),
        hit3=float(np.mean([any(h) for h in hits])),
        n=len(pos),
    )


def song_metrics(positives, negatives, thresholds):
    out = {}
    for k in SONG_SCORES:
        out[k] = {}
        for rel in RELATIONS:
            pos, neg = ([s[k] for r, s in rows if rel in ("all", r)] for rows in (positives, negatives))
            entry = dict(auc=auc(pos, neg), n_pos=len(pos), n_neg=len(neg))
            if k in thresholds:
                entry.update(
                    tpr_at_null_q95=float(np.mean([x >= thresholds[k] for x in pos])),
                    fpr_at_null_q95=float(np.mean([x >= thresholds[k] for x in neg])),
                )
            out[k][rel] = entry
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", default="results/full/songpair/features")
    p.add_argument("--encoders", nargs="+", default=["checkpoints/full/melody_equivariant.pt"])
    p.add_argument("--heads", default="checkpoints/full/heads_mix.pt")
    p.add_argument("--csv", default=SMP_CSV)
    p.add_argument("--negatives-per-pair", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/full/songpair/report.json")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    have = available_songs(args.features)
    pairs, segments = smp_pairs(args.csv, have)
    print(f"{len(pairs)} song pairs, {len(segments)} annotated segments", flush=True)
    rhythm = load_factor_model(args.heads, device).heads["rhythm"]
    report = dict(
        song_pairs=len(pairs),
        segments=len(segments),
        encoders={},
        constants=dict(
            hop=HOP, scales=SCALES, theta=THETA, gap=GAP, shift_penalty=SHIFT_PENALTY, rhythm_weight=RHYTHM_WEIGHT
        ),
    )
    rng = np.random.default_rng(args.seed)
    null_pairs = unrelated_pairs(have)
    negative_pairs = []
    for key, pair in pairs.items():
        others = [k for k in pairs if k != key]
        for k in rng.choice(others, size=min(args.negatives_per_pair, len(others)), replace=False):
            negative_pairs.append((pair["a"], pairs[int(k)]["b"], pair["relation"]))
    for path in args.encoders:
        songs = Songs(args.features, load_melody_encoder(path, device), rhythm, device)
        memo = {}

        def matrices(a, b):
            if (a, b) not in memo:
                memo[a, b] = pair_matrices(songs.get(a), songs.get(b))
            return memo[a, b]

        rows = segment_rows(segments, pairs, songs, matrices, rng)
        segment = {
            rel: {
                m: segment_metrics([r for r in rows if rel in ("all", r["segment"]["relation"])], m, songs)
                for m in METHODS
            }
            for rel in RELATIONS
        }
        positives = [(q["relation"], song_score(matrices(q["a"], q["b"]))) for q in pairs.values()]
        negatives = [(rel, song_score(matrices(a, b))) for a, b, rel in negative_pairs]
        null, thresholds = [], {}
        if null_pairs:
            chosen = rng.choice(len(null_pairs), size=min(300, len(null_pairs)), replace=False)
            null = [song_score(matrices(*null_pairs[i])) for i in chosen]
            thresholds = {
                k: float(np.percentile([x[k] for x in null], 95)) for k in ("sw", "sw_norm", "norm_max", "raw_max")
            }
        result = dict(
            segment=segment,
            song_pair=song_metrics(positives, negatives, thresholds),
            thresholds=thresholds,
            null_pairs=len(null),
        )
        report["encoders"][Path(path).stem] = result
        print(json.dumps({Path(path).stem: result}, default=float), flush=True)
    save_json(args.out, report)


if __name__ == "__main__":
    main()
