"""Song-pair level judgement on SMP: normalised A x B window matrices, multi-scale windows, rhythm, alignment.

Cell score = best of 12 cyclic shifts of the equivariant melody embedding (vocal track when both
windows are vocal-active, mixture posterior otherwise; routes are normalised separately). Inside a
song pair the matrix is double-centred (row and column means removed, per route) and divided by its
standard deviation, so "these two songs share key, register and motifs everywhere" no longer
raises every cell. Multi-scale: mean of normalised matrices of 4, 6, 8 and 10 s windows on a common
1 s start grid. Rhythm: normalised cosine matrix of the rhythm head on the mixture, added with a
fixed weight. Alignment: Smith-Waterman over the normalised matrix, 1:1 / 1:2 / 2:1 steps, with a
penalty for changing the transposition, gathers repeated correspondences; its score is the song-pair
score and its path maps A times to B times.

All constants are fixed in advance (no tuning on SMP). Song-level label-free threshold: 95th
percentile over FMA validation songs paired across artists.
"""
import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

FPS, HOP = 20, 1.
SCALES = (4., 6., 8., 10.)
THETA, GAP, SHIFT_PENALTY, RHYTHM_WEIGHT = 1.0, .5, .5, .5


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg).sum()+.5*(pos == neg).sum())/(pos.size*neg.size))


class Songs:
    def __init__(self, directory, encoder, rhythm, device="cuda"):
        self.dir, self.enc, self.rhythm, self.device, self.cache = Path(directory), encoder, rhythm, device, {}

    def starts(self, seconds):
        return np.arange(0, max(seconds-10., 0)+1e-6, HOP)  # a common grid: windows that fit the longest scale

    def get(self, song):
        if song not in self.cache:
            with np.load(self.dir/f"{song}.npz") as f:
                d = {k: f[k] for k in f.files}  # decompress each array once
            seconds = float(d["seconds"])
            starts = self.starts(seconds)
            act = d["act_half"]
            out = dict(starts=starts, emb={}, active=None, rhythm={})
            for L in SCALES:
                n = int(L*FPS)
                idx = (starts*FPS).astype(int)
                frames = len(d["pc_mix"])
                take = lambda a: np.stack([np.pad(a[i:i+n], ((0, max(0, n-len(a[i:i+n]))), (0, 0))) for i in idx]).astype(np.float32)
                valid = np.stack([np.arange(n) < (frames-i) for i in idx])
                emb = {}
                with torch.no_grad():
                    for route, key in (("vocal", "pc_vocal"), ("mix", "pc_mix")):
                        x = torch.tensor(take(d[key]), device=self.device)
                        v = torch.tensor(valid, device=self.device)
                        z = torch.cat([self.enc(x[o:o+256], v[o:o+256]) for o in range(0, len(x), 256)])
                        emb[route] = z.cpu().numpy()
                    h = torch.tensor(take(d["mert_last"]), device=self.device)
                    r = torch.cat([self.rhythm(h[o:o+256], torch.tensor(valid, device=self.device)[o:o+256])["embedding"] for o in range(0, len(h), 256)])
                out["emb"][L] = emb
                out["rhythm"][L] = r.cpu().numpy()
                # vocal activity: at least half of the 0.5 s frames of the 10 s window
                half = [act[int(s*2):int((s+L)*2)] for s in starts]
                if L == 10.:
                    out["active"] = np.array([x.mean() >= .5 if len(x) else False for x in half])
            self.cache[song] = out
        return self.cache[song]


def route_matrix(a, b, L):
    """Best-of-12-shift cosine and its shift for both routes, plus the vocal mask."""
    res = {}
    for route in ("vocal", "mix"):
        za, zb = a["emb"][L][route], b["emb"][L][route]
        stack = np.stack([np.einsum("acp,bcp->ab", za, np.roll(zb, k, -1)) for k in range(12)])
        res[route] = (stack.max(0), stack.argmax(0))
    both = a["active"][:, None] & b["active"][None, :]
    score = np.where(both, res["vocal"][0], res["mix"][0])
    shift = np.where(both, res["vocal"][1], res["mix"][1])
    return score, shift, both


def normalise(m, mask=None):
    """Double-centre (row/column means) and scale by the standard deviation, per route mask."""
    groups = [np.ones_like(m, bool)] if mask is None else [mask, ~mask]
    out = np.zeros_like(m)
    for g in groups:
        if g.sum() < 10:
            continue
        x = np.where(g, m, np.nan)
        with np.errstate(all="ignore"):
            row = np.nanmean(x, 1, keepdims=True)
            col = np.nanmean(x, 0, keepdims=True)
        c = x-row-col+np.nanmean(x)
        out[g] = (c/(np.nanstd(c)+1e-9))[g]
    return np.nan_to_num(out)


def sw_table(norm, shift, theta=THETA, gap=GAP, change=SHIFT_PENALTY):
    """Smith-Waterman table over the song-pair matrix and the chosen step per cell (0 = start).

    Steps 1:1, 1:2, 2:1; a 1:2 or 2:1 step costs ``gap``; changing the transposition between the
    previous and the current cell costs ``change``. Row i depends only on rows i-1 and i-2, so each
    row is computed at once. (Before 12/8 the transposition check compared the wrong cell, so
    diagonal steps were never penalised.)
    """
    n, m = norm.shape
    s = norm-theta
    h = np.zeros((n+2, m+2))  # two padding rows/columns: h[i+2, j+2] is cell (i, j)
    back = np.zeros((n, m), int)
    sh = np.full((n+2, m+2), -1)
    sh[2:, 2:] = shift
    for i in range(n):
        opts = [np.zeros(m)]
        for di, dj in ((1, 1), (1, 2), (2, 1)):
            prev = h[i+2-di, 2-dj:m+2-dj]
            prev_shift = sh[i+2-di, 2-dj:m+2-dj]
            pen = change*((prev_shift >= 0) & (prev_shift != shift[i]))
            opts.append(prev+s[i]-pen-(gap if (di, dj) != (1, 1) else 0))
        opts = np.stack(opts)
        back[i] = opts.argmax(0)
        h[i+2, 2:] = opts.max(0)
    return h[2:, 2:], back


def smith_waterman(norm, shift, theta=THETA, gap=GAP, change=SHIFT_PENALTY):
    """Local path over the song-pair matrix; returns score and the list of (i, j) cells."""
    h, back = sw_table(norm, shift, theta, gap, change)
    i, j = np.unravel_index(h.argmax(), h.shape)
    score, path = float(h[i, j]), []
    while i >= 0 and j >= 0 and h[i, j] > 0:
        path.append((int(i), int(j)))
        k = back[i, j]
        if k == 0:
            break
        di, dj = ((1, 1), (1, 2), (2, 1))[k-1]
        i, j = i-di, j-dj
    return score, path[::-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="results/full/songpair/features")
    p.add_argument("--encoders", nargs="+", default=["checkpoints/full/melody_equivariant.pt"])
    p.add_argument("--heads", default="checkpoints/full/heads_mix.pt")
    p.add_argument("--csv", default="data/external/smp_dataset/smp_dataset.csv")
    p.add_argument("--negatives-per-pair", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/full/songpair/report.json")
    args = p.parse_args()
    from src.melody_encoder import EquivariantMelodyEncoder
    from src.model import FactorModel
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fd = Path(args.features)
    have = {f.stem for f in fd.glob("*.npz")}
    vid = lambda u: re.search(r"(?:v=|youtu\.be/)([\w-]{11})", u).group(1)
    pairs, segs = {}, []
    for r in csv.DictReader(open(args.csv, encoding="utf-8")):
        a, b = f"smp_{vid(r['ori_link'])}", f"smp_{vid(r['comp_link'])}"
        if a not in have or b not in have:
            continue
        key = int(r["pair_number"])
        pairs.setdefault(key, dict(a=a, b=b, relation=r["relation"]))
        for ta, tb in zip(json.loads(r["ori_times"]), json.loads(r["comp_times"])):
            segs.append(dict(pair=key, a=a, b=b, ta=float(ta), tb=float(tb), relation=r["relation"]))
    print(f"{len(pairs)} song pairs, {len(segs)} annotated segments", flush=True)
    ck = torch.load(args.heads, map_location="cpu", weights_only=True)
    model = FactorModel(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    rhythm = model.heads["rhythm"].to(device).eval()
    report = dict(status="smp_song_pair_evaluation_fixed_constants", song_pairs=len(pairs), segments=len(segs),
                  constants=dict(hop=HOP, scales=SCALES, theta=THETA, gap=GAP, shift_penalty=SHIFT_PENALTY, rhythm_weight=RHYTHM_WEIGHT), encoders={})
    fma = sorted(x for x in have if x.startswith("fma_"))
    artists = {s["id"]: s.get("artist") for s in json.loads(Path("results/full/songpair/songs.json").read_text())}
    rng = np.random.default_rng(args.seed)
    smp_ids = sorted({p["a"] for p in pairs.values()}|{p["b"] for p in pairs.values()})
    null_pairs = [(x, y) for i, x in enumerate(fma) for y in fma[i+1:] if artists.get(x) != artists.get(y)]
    neg_pairs = []
    for key, pr in pairs.items():
        others = [k for k in pairs if k != key]
        for k in rng.choice(others, size=min(args.negatives_per_pair, len(others)), replace=False):
            neg_pairs.append((pr["a"], pairs[int(k)]["b"], pr["relation"]))
    for path in args.encoders:
        e = torch.load(path, map_location=device, weights_only=True)
        enc = EquivariantMelodyEncoder(**e["config"]).to(device).eval()
        enc.load_state_dict(e["state_dict"])
        songs = Songs(fd, enc, rhythm, device)
        memo = {}

        def variants(a, b):
            if (a, b) in memo:
                return memo[(a, b)]
            A, B = songs.get(a), songs.get(b)
            out = {}
            raw, shift, both = route_matrix(A, B, 10.)
            out["raw10"] = raw
            out["shift10"] = shift
            n10 = normalise(raw, both)
            out["norm10"] = n10
            multi, nsum, rsum = [], [], []
            for L in SCALES:
                s_, _, both_ = route_matrix(A, B, L)
                multi.append(normalise(s_, both_))
                rsum.append(normalise(A["rhythm"][L] @ B["rhythm"][L].T))
            out["multi"] = np.mean(multi, 0)
            rhythm_m = np.mean(rsum, 0)
            out["rhythm"] = rhythm_m
            out["multi_rhythm"] = out["multi"]+RHYTHM_WEIGHT*rhythm_m
            out["sw"] = smith_waterman(out["multi_rhythm"], shift)
            memo[(a, b)] = out
            return out

        def cell(starts, t):
            return int(np.argmin(np.abs(starts-t)))

        def segment_rows(kind_scores):
            rows = []
            for s in segs:
                v = variants(s["a"], s["b"])
                A, B = songs.get(s["a"]), songs.get(s["b"])
                i, j = cell(A["starts"], s["ta"]), cell(B["starts"], s["tb"])
                annotated = [cell(B["starts"], x["tb"]) for x in segs if x["pair"] == s["pair"] and x["a"] == s["a"] and x["b"] == s["b"]]
                far = [q for q in range(len(B["starts"])) if all(abs(q-u)*HOP >= 20 for u in annotated)]
                qj = int(rng.choice(far)) if far else None
                other = [p for k, p in pairs.items() if k != s["pair"]]
                o = other[rng.integers(len(other))]
                w = variants(s["a"], o["b"])
                oj = int(rng.integers(len(songs.get(o["b"])["starts"])))
                rows.append((s, v, w, i, j, qj, oj))
            return rows

        rows = segment_rows(None)
        methods = ("raw10", "norm10", "multi", "multi_rhythm")
        result = {}
        for rel in ("all", "plag", "remake"):
            sel = [r for r in rows if rel == "all" or r[0]["relation"] == rel]
            res = {}
            for m in methods:
                pos = [v[m][i, j] for _, v, _, i, j, _, _ in sel]
                within = [v[m][i, q] for _, v, _, i, _, q, _ in sel if q is not None]
                cross = [w[m][i, oj] for _, _, w, i, _, _, oj in sel]
                hit1, hit3 = [], []
                for s, v, _, i, j, _, _ in sel:
                    order = np.argsort(v[m][i])[::-1][:3]
                    ok = [abs(songs.get(s["b"])["starts"][k]-s["tb"]) <= 5 for k in order]
                    hit1.append(ok[0]); hit3.append(any(ok))
                res[m] = dict(auc_within=auc(pos, within), auc_cross=auc(pos, cross), hit1=float(np.mean(hit1)),
                              hit3=float(np.mean(hit3)), n=len(pos))
            result[rel] = res
        # song-pair level: SW path score (normalised by the shorter song) and max-cell scores
        def song_score(v):
            sw, path = v["sw"]
            n = min(v["multi_rhythm"].shape)
            return dict(sw=sw, sw_norm=sw/max(1, n), path_cells=len(path), raw_max=float(v["raw10"].max()),
                        norm_max=float(v["multi_rhythm"].max()))
        song_rows = []
        for key, pr in pairs.items():
            song_rows.append(dict(kind="positive", relation=pr["relation"], **song_score(variants(pr["a"], pr["b"]))))
        for a, b, rel in neg_pairs:
            song_rows.append(dict(kind="negative", relation=rel, **song_score(variants(a, b))))
        null = [song_score(variants(a, b)) for a, b in [null_pairs[i] for i in rng.choice(len(null_pairs), size=min(300, len(null_pairs)), replace=False)]] if null_pairs else []
        thresholds = {k: float(np.percentile([x[k] for x in null], 95)) for k in ("sw", "sw_norm", "norm_max", "raw_max")} if null else {}
        song = {}
        for k in ("raw_max", "norm_max", "sw", "sw_norm"):
            entry = {}
            for rel in ("all", "plag", "remake"):
                pos = [r[k] for r in song_rows if r["kind"] == "positive" and (rel == "all" or r["relation"] == rel)]
                neg = [r[k] for r in song_rows if r["kind"] == "negative" and (rel == "all" or r["relation"] == rel)]
                ent = dict(auc=auc(pos, neg), n_pos=len(pos), n_neg=len(neg))
                if k in thresholds:
                    ent.update(tpr_at_null_q95=float(np.mean([x >= thresholds[k] for x in pos])),
                               fpr_at_null_q95=float(np.mean([x >= thresholds[k] for x in neg])))
                entry[rel] = ent
            song[k] = entry
        report["encoders"][Path(path).stem] = dict(segment=result, song_pair=song, thresholds=thresholds, null_pairs=len(null))
        print(json.dumps({Path(path).stem: {rel: {m: {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()} for m, v in r.items()} for rel, r in result.items()}}, indent=0), flush=True)
        print(json.dumps({Path(path).stem+"_songpair": song}, default=float), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, default=float)+"\n")


if __name__ == "__main__":
    main()
