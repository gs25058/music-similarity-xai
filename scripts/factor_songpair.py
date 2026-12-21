"""Factor-combined song-pair judgement on SMP (no training; constants fixed before looking at SMP).

The melody alignment (songpair_eval) is run the same way on harmony and accompaniment/bass head
matrices. Per factor: Smith-Waterman score / shorter song length (sw_norm). Each factor score becomes an
upper-tail p-value against unrelated FMA song pairs (different artists); the song-pair score is the
smallest p-value with a Sidak correction for the number of factors, 1-(1-p_min)^k. Decision: p <= 0.05.
This targets borrowing where the melody differs but the accompaniment / harmony pattern is shared,
and reports which factor carried the evidence (with its aligned A/B times) for the explanation model.

Harmony and accompaniment heads are not transposition invariant, so no shift penalty is used for them
(a transposed copy of a progression is only caught if the head itself is key-robust).
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

from songpair_eval import FPS, SCALES, Songs, auc, normalise, route_matrix, smith_waterman

FACTORS = ("melody", "harmony", "accompaniment_bass")
ALPHA = .05


def head_embeddings(path, starts, head, device):
    """Head embeddings of windows of every scale on the common start grid."""
    with np.load(path) as d:
        last = d["mert_last"]
    out = {}
    for L in SCALES:
        n = int(L*FPS)
        idx = (starts*FPS).astype(int)
        x = np.stack([np.pad(last[i:i+n], ((0, max(0, n-len(last[i:i+n]))), (0, 0))) for i in idx]).astype(np.float32)
        v = np.stack([np.arange(n) < (len(last)-i) for i in idx])
        with torch.no_grad():
            z = torch.cat([head(torch.tensor(x[o:o+256], device=device), torch.tensor(v[o:o+256], device=device))["embedding"]
                           for o in range(0, len(x), 256)])
        out[L] = z.cpu().numpy()
    return out


class FactorScorer:
    """Per-factor song-pair matrices and Smith-Waterman scores (melody, harmony, accompaniment/bass)."""

    def __init__(self, songs, heads, features, device):
        self.songs, self.heads, self.fd, self.dev, self.cache = songs, heads, Path(features), device, {}

    def embs(self, song):
        if song not in self.cache:
            st = self.songs.get(song)["starts"]
            self.cache[song] = {f: head_embeddings(self.fd/f"{song}.npz", st, self.heads[f], self.dev) for f in ("harmony", "accompaniment_bass")}
        return self.cache[song]

    def matrices(self, a, b):
        A, B = self.songs.get(a), self.songs.get(b)
        _, shift, _ = route_matrix(A, B, 10.)
        mel = np.mean([normalise(*route_matrix(A, B, L)[::2]) for L in SCALES], 0)
        mats = dict(melody=(mel, shift))
        EA, EB = self.embs(a), self.embs(b)
        zero = np.zeros_like(shift)
        for f in ("harmony", "accompaniment_bass"):
            mats[f] = (np.mean([normalise(EA[f][L] @ EB[f][L].T) for L in SCALES], 0), zero)
        return mats

    def scores(self, a, b, mats=None):
        A, B = self.songs.get(a), self.songs.get(b)
        mats = mats or self.matrices(a, b)
        n = min(mats["melody"][0].shape)
        out = {}
        for f, (m, sh) in mats.items():
            sc, path = smith_waterman(m, sh)
            span = None
            if path:
                (i0, j0), (i1, j1) = path[0], path[-1]
                span = dict(a=[float(A["starts"][i0]), float(A["starts"][i1]+10)], b=[float(B["starts"][j0]), float(B["starts"][j1]+10)])
            out[f] = dict(sw_norm=sc/max(1, n), path_cells=len(path), span=span)
        return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="results/full/songpair/features")
    p.add_argument("--encoder", default="checkpoints/full/melody_equivariant.pt")
    p.add_argument("--heads", default="checkpoints/full/heads_mix.pt")
    p.add_argument("--csv", default="data/external/smp_dataset/smp_dataset.csv")
    p.add_argument("--negatives-per-pair", type=int, default=5)
    p.add_argument("--null-pairs", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/full/songpair/factor_songpair.json")
    args = p.parse_args()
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
    have = {f.stem for f in fd.glob("*.npz")}
    vid = lambda u: re.search(r"(?:v=|youtu\.be/)([\w-]{11})", u).group(1)
    pairs = {}
    for r in csv.DictReader(open(args.csv, encoding="utf-8")):
        a, b = f"smp_{vid(r['ori_link'])}", f"smp_{vid(r['comp_link'])}"
        if a in have and b in have:
            pairs.setdefault(int(r["pair_number"]), dict(a=a, b=b, relation=r["relation"], titles=(r["ori_title"], r["comp_title"]),
                                                         ta=[], tb=[]))
            pairs[int(r["pair_number"])]["ta"] += json.loads(r["ori_times"])
            pairs[int(r["pair_number"])]["tb"] += json.loads(r["comp_times"])
    scorer = FactorScorer(songs, heads, fd, dev)
    factor_scores = scorer.scores

    rng = np.random.default_rng(args.seed)
    artists = {s["id"]: s.get("artist") for s in json.loads(Path("results/full/songpair/songs.json").read_text())}
    fma = sorted(x for x in have if x.startswith("fma_"))
    null_all = [(x, y) for i, x in enumerate(fma) for y in fma[i+1:] if artists.get(x) != artists.get(y)]
    null_idx = rng.choice(len(null_all), size=min(args.null_pairs, len(null_all)), replace=False)
    print(f"{len(pairs)} SMP song pairs; null: {len(null_idx)} FMA pairs from {len(fma)} songs", flush=True)
    null = []
    for k, i in enumerate(null_idx, 1):
        null.append(factor_scores(*null_all[i]))
        if k % 50 == 0:
            print(f"null {k}/{len(null_idx)}", flush=True)
    null_vals = {f: np.array([x[f]["sw_norm"] for x in null]) for f in FACTORS}

    def pvalue(f, x):
        return float((1+(null_vals[f] >= x).sum())/(1+len(null_vals[f])))

    def judge(s):
        ps = {f: pvalue(f, s[f]["sw_norm"]) for f in FACTORS}
        best = min(ps, key=ps.get)
        p_comb = 1-(1-ps[best])**len(FACTORS)
        return dict(p=ps, best=best, p_combined=p_comb, score=-np.log10(p_comb))

    rows = []
    keys = list(pairs)
    for key, pr in pairs.items():
        s = factor_scores(pr["a"], pr["b"])
        rows.append(dict(kind="positive", pair=key, relation=pr["relation"], titles=pr["titles"], scores=s, **judge(s),
                         annotated_a=sorted(pr["ta"]), annotated_b=sorted(pr["tb"])))
        for k in rng.choice([x for x in keys if x != key], size=min(args.negatives_per_pair, len(keys)-1), replace=False):
            s = factor_scores(pr["a"], pairs[int(k)]["b"])
            rows.append(dict(kind="negative", pair=key, relation=pr["relation"], scores=s, **judge(s)))
        print(f"pair {key} done", flush=True)

    def summary(sel):
        pos = [r for r in sel if r["kind"] == "positive"]
        neg = [r for r in sel if r["kind"] == "negative"]
        res = {}
        for f in FACTORS:
            res[f] = dict(auc=auc([r["scores"][f]["sw_norm"] for r in pos], [r["scores"][f]["sw_norm"] for r in neg]),
                          tpr_p05=float(np.mean([r["p"][f] <= ALPHA for r in pos])), fpr_p05=float(np.mean([r["p"][f] <= ALPHA for r in neg])))
        res["combined"] = dict(auc=auc([r["score"] for r in pos], [r["score"] for r in neg]),
                               tpr_p05=float(np.mean([r["p_combined"] <= ALPHA for r in pos])),
                               fpr_p05=float(np.mean([r["p_combined"] <= ALPHA for r in neg])))
        res["best_factor_among_detected"] = {f: sum(1 for r in pos if r["p_combined"] <= ALPHA and r["best"] == f) for f in FACTORS}
        res["detected_without_melody"] = sum(1 for r in pos if r["p_combined"] <= ALPHA and r["p"]["melody"] > ALPHA)
        res["n_pos"], res["n_neg"] = len(pos), len(neg)
        return res
    report = dict(status="smp_factor_combined_song_pair_fixed_constants", factors=FACTORS, alpha=ALPHA, correction="sidak",
                  null_pairs=len(null), null_q95={f: float(np.percentile(v, 95)) for f, v in null_vals.items()},
                  null_fpr_combined=float(np.mean([judge(x)["p_combined"] <= ALPHA for x in null])),
                  **{rel: summary([r for r in rows if rel == "all" or r["relation"] == rel]) for rel in ("all", "plag", "remake")})
    print(json.dumps(report, indent=1, default=float), flush=True)
    Path(args.out).write_text(json.dumps(dict(report, rows=rows), indent=1, ensure_ascii=False, default=float)+"\n")


if __name__ == "__main__":
    main()
