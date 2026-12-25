"""Song-pair decision on SMP from melody, harmony and accompaniment alignment p-values (Sidak-corrected minimum)."""

import argparse
import json

import numpy as np

from src.songpair.scoring import FACTORS, SMP_CSV, available_songs, load_scorer, smp_pairs, unrelated_pairs
from src.utils import auc, save_json

ALPHA = 0.05


def judge(scores, null):
    p = {f: float((1 + (null[f] >= scores[f]["sw_norm"]).sum()) / (1 + len(null[f]))) for f in FACTORS}
    best = min(p, key=p.get)
    combined = 1 - (1 - p[best]) ** len(FACTORS)
    return dict(p=p, best=best, p_combined=combined, score=-np.log10(combined))


def summarize(rows):
    pos, neg = ([r for r in rows if r["kind"] == kind] for kind in ("positive", "negative"))
    out = {}
    for f in FACTORS:
        out[f] = dict(
            auc=auc([r["scores"][f]["sw_norm"] for r in pos], [r["scores"][f]["sw_norm"] for r in neg]),
            tpr_p05=float(np.mean([r["p"][f] <= ALPHA for r in pos])),
            fpr_p05=float(np.mean([r["p"][f] <= ALPHA for r in neg])),
        )
    out["combined"] = dict(
        auc=auc([r["score"] for r in pos], [r["score"] for r in neg]),
        tpr_p05=float(np.mean([r["p_combined"] <= ALPHA for r in pos])),
        fpr_p05=float(np.mean([r["p_combined"] <= ALPHA for r in neg])),
    )
    detected = [r for r in pos if r["p_combined"] <= ALPHA]
    out["best_factor_among_detected"] = {f: sum(r["best"] == f for r in detected) for f in FACTORS}
    out["detected_without_melody"] = sum(r["p"]["melody"] > ALPHA for r in detected)
    return dict(out, n_pos=len(pos), n_neg=len(neg))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", default="results/full/songpair/features")
    p.add_argument("--encoder", default="checkpoints/full/melody_equivariant.pt")
    p.add_argument("--heads", default="checkpoints/full/heads_mix.pt")
    p.add_argument("--csv", default=SMP_CSV)
    p.add_argument("--negatives-per-pair", type=int, default=5)
    p.add_argument("--null-pairs", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/full/songpair/factor_songpair.json")
    args = p.parse_args()
    _, scorer = load_scorer(args.encoder, args.heads, args.features)
    have = available_songs(args.features)
    pairs, _ = smp_pairs(args.csv, have)
    rng = np.random.default_rng(args.seed)
    null_pairs = unrelated_pairs(have, args.null_pairs, rng)
    print(f"{len(pairs)} SMP song pairs; {len(null_pairs)} unrelated FMA pairs", flush=True)
    null_scores = [scorer.scores(*pair) for pair in null_pairs]
    null = {f: np.array([x[f]["sw_norm"] for x in null_scores]) for f in FACTORS}

    rows = []
    for key, q in pairs.items():
        s = scorer.scores(q["a"], q["b"])
        rows.append(
            dict(
                kind="positive",
                pair=key,
                relation=q["relation"],
                titles=(q["title_a"], q["title_b"]),
                scores=s,
                **judge(s, null),
                annotated_a=sorted(a for a, _ in q["annotations"]),
                annotated_b=sorted(b for _, b in q["annotations"]),
            )
        )
        for k in rng.choice(
            [x for x in pairs if x != key], size=min(args.negatives_per_pair, len(pairs) - 1), replace=False
        ):
            s = scorer.scores(q["a"], pairs[int(k)]["b"])
            rows.append(dict(kind="negative", pair=key, relation=q["relation"], scores=s, **judge(s, null)))
        print(f"pair {key} done", flush=True)
    report = dict(
        factors=FACTORS,
        alpha=ALPHA,
        correction="sidak",
        null_pairs=len(null_pairs),
        null_q95={f: float(np.percentile(v, 95)) for f, v in null.items()},
        null_fpr_combined=float(np.mean([judge(x, null)["p_combined"] <= ALPHA for x in null_scores])),
        **{rel: summarize([r for r in rows if rel in ("all", r["relation"])]) for rel in ("all", "plag", "remake")},
    )
    print(json.dumps(report, indent=1, default=float), flush=True)
    save_json(args.out, dict(report, rows=rows))


if __name__ == "__main__":
    main()
