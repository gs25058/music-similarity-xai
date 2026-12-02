"""Training-free checks of transposition-invariant melody comparison (stages 0-2 of the melody plan).

Stage 0: how good are the heads model's frame melody-pitch predictions (RPA, RCA, voicing)?
Stage 1: fold predictions to pitch classes; compare with max over 12 cyclic shifts
         (pitch-class profile, and pitch-class transition matrix which keeps order).
Stage 2: Smith-Waterman alignment of 0.25 s pitch-class tokens under the best shift.
Each representation is also computed from the ground-truth melody labels, which
separates transcription error from representation error. Validation pairs only:
these numbers guide design and are not test results.
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from src.features import FACTORS
from src.model import FactorModel
from src.train import alignment_specs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layer_probe import auc, feature_key  # noqa: E402

UNVOICED = 84
TOKEN = 5  # frames per token (0.25 s at 20 Hz)


def pc_frames(prob):
    """(T, 85) pitch probabilities -> (T, 12) pitch-class mass (sums to voiced probability)."""
    pc = np.zeros((len(prob), 12))
    for c in range(12):
        pc[:, c] = prob[:, c:UNVOICED:12].sum(1)
    return pc


def one_hot(labels, mask):
    p = np.zeros((len(labels), 85))
    p[np.arange(len(labels)), labels.astype(int)] = 1
    p[~mask] = 0
    return p


def shift_max(a, b, fn):
    scores = [fn(a, np.roll(b, k, axis=-1) if b.ndim == 1 else np.roll(np.roll(b, k, 0), k, 1)) for k in range(12)]
    return max(scores), int(np.argmax(scores))


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float((a*b).sum()/(na*nb)) if na > 1e-8 and nb > 1e-8 else None


def profile(pc):
    return pc.sum(0)


def transitions(pc, lag=5):
    q = pc/np.clip(pc.sum(1, keepdims=True), 1e-8, None)
    q[pc.sum(1) < .5] = 0
    return np.einsum("ti,tj->ij", q[:-lag], q[lag:])


def tokens(pc):
    n = len(pc)//TOKEN
    t = pc[:n*TOKEN].reshape(n, TOKEN, 12).mean(1)
    return t[t.sum(1) >= .5]  # voiced tokens only


def smith_waterman(a, b, match=.6, gap=.5):
    """Best local alignment under one shared cyclic shift; score normalised by the shorter voiced length."""
    if len(a) < 4 or len(b) < 4:
        return None, None
    an = a/np.linalg.norm(a, axis=1, keepdims=True)
    best, best_k = -1., 0
    for k in range(12):
        bn = np.roll(b, k, 1)
        bn = bn/np.linalg.norm(bn, axis=1, keepdims=True)
        s = an @ bn.T - match
        h = np.zeros((len(a)+1, len(b)+1))
        for i in range(1, len(a)+1):
            for j in range(1, len(b)+1):
                h[i, j] = max(0., h[i-1, j-1]+s[i-1, j-1], h[i-1, j]-gap, h[i, j-1]-gap)
        if h.max() > best:
            best, best_k = float(h.max()), k
    return best/((1-match)*min(len(a), len(b))), best_k


def describe(prob):
    pc = pc_frames(prob)
    return dict(profile=profile(pc), transitions=transitions(pc), tokens=tokens(pc))


def compare(da, db):
    out = {}
    out["profile_shiftmax"] = shift_max(da["profile"], db["profile"], lambda x, y: cos(x, y) or 0.)[0]
    out["transition_shiftmax"] = shift_max(da["transitions"], db["transitions"], lambda x, y: cos(x.ravel(), y.ravel()) or 0.)[0]
    out["profile_noshift"] = cos(da["profile"], db["profile"])
    sw, k = smith_waterman(da["tokens"], db["tokens"])
    out["tokens_smith_waterman"] = sw
    out["sw_shift"] = k
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="data/pop909_v2_subset300_20261121/manifest.json")
    p.add_argument("--checkpoint", default="checkpoints/full/heads.pt")
    p.add_argument("--cache", default="checkpoints/full/feature_cache_95b220b46c07b4de")
    p.add_argument("--split", default="validation")
    p.add_argument("--per-kind", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/full/melody_stage_check.json")
    args = p.parse_args()
    torch.set_num_threads(4)
    m = json.loads(Path(args.manifest).read_text())
    rng = random.Random(args.seed)
    by = collections.defaultdict(list)
    for q in m["pairs"]:
        if q["split"] == args.split:
            by[q["kind"]].append(q)
    pairs = [q for k in sorted(by) for q in rng.sample(by[k], min(args.per_kind, len(by[k])))]
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = FactorModel(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    cache = Path(args.cache)
    memo = {}

    def window(item, start):
        _, fk = feature_key(item, start)
        if fk not in memo:
            x = torch.load(cache/(fk+".pt"), weights_only=True)
            lab = torch.load(cache/(fk+".labels.pt"), weights_only=True)
            valid = lab["valid"].numpy()
            layers = None
            if model.mix_layers:
                layers = torch.load(cache/(fk+".L"+"-".join(map(str, model.mix_layers))+".pt"), weights_only=True)[None].float()
            with torch.no_grad():
                out = model(x[None].float(), lab["valid"][None], layers)
            logits = out["pitch_intervals"]["predictions"]["melody_pitch"][0]
            prob = torch.softmax(logits, -1).numpy()
            prob[~valid] = 0
            y = lab["labels"]["melody_pitch"].numpy()
            ym = lab["labels"]["melody_pitch_mask"].numpy() & valid
            memo[fk] = dict(prob=prob, y=y, ym=ym, emb=out["pitch_intervals"]["embedding"][0].numpy(),
                            pred=describe(prob), truth=describe(one_hot(y, ym)) if ym.any() else None)
        return memo[fk]

    rows = []
    for q in pairs:
        spec = next(iter(alignment_specs(q)), None)
        if spec is None:
            continue
        wa, wb = window(q["a"], spec[0]), window(q["b"], spec[1])
        row = dict(kind=q["kind"], target=q["targets"].get("pitch_intervals"),
                   oracle=(q.get("oracle") or {}).get("factors", {}).get("pitch_intervals", {}).get("score"),
                   heads_embedding=float((wa["emb"]*wb["emb"]).sum()))
        row.update({f"pred_{k}": v for k, v in compare(wa["pred"], wb["pred"]).items()})
        if wa["truth"] and wb["truth"]:
            row.update({f"truth_{k}": v for k, v in compare(wa["truth"], wb["truth"]).items()})
        rows.append(row)

    # Stage 0: frame accuracy of the melody-pitch head over unique windows
    voiced_ok = pitch_ok = chroma_ok = voiced_n = unvoiced_n = false_alarm = 0
    for w in memo.values():
        if not w["ym"].any():
            continue
        pred = w["prob"].argmax(1)
        y, mk = w["y"].astype(int), w["ym"]
        v = mk & (y < UNVOICED)
        u = mk & (y == UNVOICED)
        voiced_n += v.sum()
        unvoiced_n += u.sum()
        voiced_ok += (v & (pred < UNVOICED)).sum()
        false_alarm += (u & (pred < UNVOICED)).sum()
        pitch_ok += (v & (pred == y)).sum()
        chroma_ok += (v & (pred < UNVOICED) & (pred % 12 == y % 12)).sum()
    stage0 = dict(windows=sum(w["ym"].any() for w in memo.values()), voiced_frames=int(voiced_n),
                  raw_pitch_accuracy=pitch_ok/voiced_n, raw_chroma_accuracy=chroma_ok/voiced_n,
                  voicing_recall=voiced_ok/voiced_n, voicing_false_alarm=false_alarm/max(unvoiced_n, 1))

    methods = ["heads_embedding", "oracle"]+[f"{s}_{k}" for s in ("pred", "truth")
                                            for k in ("profile_noshift", "profile_shiftmax", "transition_shiftmax", "tokens_smith_waterman")]
    summary = {}
    for meth in methods:
        val = lambda r: r.get(meth)
        pos = [val(r) for r in rows if r["target"] == 1 and val(r) is not None]
        neg = [val(r) for r in rows if r["target"] == 0 and val(r) is not None]
        tp = [val(r) for r in rows if r["kind"] == "transpose" and val(r) is not None]
        hn = [val(r) for r in rows if r["kind"] == "hard_negative" and val(r) is not None]
        kinds = collections.defaultdict(list)
        for r in rows:
            if val(r) is not None:
                kinds[r["kind"]].append(val(r))
        summary[meth] = dict(pitch_auc=auc(pos, neg), transpose_vs_hard_negative_auc=auc(tp, hn), n=len(pos)+len(neg),
                             kind_mean={k: round(float(np.mean(v)), 3) for k, v in sorted(kinds.items())})
    result = dict(status="validation_design_check_not_test", split=args.split, pairs=len(rows), seed=args.seed,
                  checkpoint=args.checkpoint, stage0=stage0, summary=summary, rows=rows)
    Path(args.out).write_text(json.dumps(result, indent=1, default=float)+"\n")
    print(json.dumps(dict(stage0=stage0, **{k: {kk: vv for kk, vv in v.items() if kk != "kind_mean"} for k, v in summary.items()}), indent=1, default=float))


if __name__ == "__main__":
    main()
