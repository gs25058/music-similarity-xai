"""Transposition-invariant melody comparison without training, on validation pairs.

Compares the learned melody embedding with pitch-class profiles, pitch-class transitions and token alignment
under the best of 12 shifts. Each is computed from predicted and from annotated melodies, which separates
transcription error from representation error.
"""

import argparse
import collections
import json
import random
from pathlib import Path

import numpy as np
import torch

from src.models.factor_model import load_factor_model
from src.models.melody_encoder import UNVOICED_BIN
from src.train import alignment_specs, feature_key
from src.utils import auc, save_json

TOKEN = 5  # frames per 0.25 s token
LAG = 5


def fold(prob):
    pc = np.zeros((len(prob), 12))
    for c in range(12):
        pc[:, c] = prob[:, c:UNVOICED_BIN:12].sum(1)
    return pc


def one_hot(labels, mask):
    p = np.zeros((len(labels), 85))
    p[np.arange(len(labels)), labels.astype(int)] = 1
    p[~mask] = 0
    return p


def cosine(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a * b).sum() / norm) if norm > 1e-8 else 0.0


def transitions(pc):
    q = pc / np.clip(pc.sum(1, keepdims=True), 1e-8, None)
    q[pc.sum(1) < 0.5] = 0
    return np.einsum("ti,tj->ij", q[:-LAG], q[LAG:])


def tokens(pc):
    n = len(pc) // TOKEN
    t = pc[: n * TOKEN].reshape(n, TOKEN, 12).mean(1)
    return t[t.sum(1) >= 0.5]


def token_alignment(a, b, match=0.6, gap=0.5):
    """Smith-Waterman score under one shared shift, normalised by the shorter voiced length."""
    if len(a) < 4 or len(b) < 4:
        return None
    an = a / np.linalg.norm(a, axis=1, keepdims=True)
    bn = b / np.linalg.norm(b, axis=1, keepdims=True)
    best = -1.0
    for k in range(12):
        s = an @ np.roll(bn, k, 1).T - match
        h = np.zeros((len(a) + 1, len(b) + 1))
        for i in range(1, len(a) + 1):
            for j in range(1, len(b) + 1):
                h[i, j] = max(0.0, h[i - 1, j - 1] + s[i - 1, j - 1], h[i - 1, j] - gap, h[i, j - 1] - gap)
        best = max(best, float(h.max()))
    return best / ((1 - match) * min(len(a), len(b)))


def describe(prob):
    pc = fold(prob)
    return dict(profile=pc.sum(0), transitions=transitions(pc), tokens=tokens(pc))


def compare(a, b):
    voiced = a["profile"].any() and b["profile"].any()
    return dict(
        profile_noshift=cosine(a["profile"], b["profile"]) if voiced else None,
        profile_shiftmax=max(cosine(a["profile"], np.roll(b["profile"], k)) for k in range(12)),
        transition_shiftmax=max(cosine(a["transitions"], np.roll(b["transitions"], (k, k), (0, 1))) for k in range(12)),
        tokens_smith_waterman=token_alignment(a["tokens"], b["tokens"]),
    )


def frame_accuracy(windows):
    """Raw pitch accuracy, raw chroma accuracy and voicing of the melody-pitch head."""
    count = collections.Counter()
    for w in windows:
        pred, y, mask = w["prob"].argmax(1), w["y"].astype(int), w["mask"]
        voiced, unvoiced = mask & (y < UNVOICED_BIN), mask & (y == UNVOICED_BIN)
        count.update(
            windows=int(mask.any()),
            voiced=voiced.sum(),
            unvoiced=unvoiced.sum(),
            recall=(voiced & (pred < UNVOICED_BIN)).sum(),
            false_alarm=(unvoiced & (pred < UNVOICED_BIN)).sum(),
            pitch=(voiced & (pred == y)).sum(),
            chroma=(voiced & (pred < UNVOICED_BIN) & (pred % 12 == y % 12)).sum(),
        )
    return dict(
        windows=count["windows"],
        voiced_frames=int(count["voiced"]),
        raw_pitch_accuracy=count["pitch"] / count["voiced"],
        raw_chroma_accuracy=count["chroma"] / count["voiced"],
        voicing_recall=count["recall"] / count["voiced"],
        voicing_false_alarm=count["false_alarm"] / max(count["unvoiced"], 1),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default="data/pop909_v2_subset300_20261121/manifest.json")
    p.add_argument("--checkpoint", default="checkpoints/full/heads.pt")
    p.add_argument("--cache", default="checkpoints/full/feature_cache_95b220b46c07b4de")
    p.add_argument("--split", default="validation")
    p.add_argument("--per-kind", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/full/melody_stage_check.json")
    args = p.parse_args()
    torch.set_num_threads(4)
    rng = random.Random(args.seed)
    by_kind = collections.defaultdict(list)
    for pair in json.loads(Path(args.manifest).read_text())["pairs"]:
        if pair["split"] == args.split:
            by_kind[pair["kind"]].append(pair)
    pairs = [pair for k in sorted(by_kind) for pair in rng.sample(by_kind[k], min(args.per_kind, len(by_kind[k])))]
    model = load_factor_model(args.checkpoint)
    cache, windows = Path(args.cache), {}

    def window(item, start):
        key = feature_key(item, start)
        if key not in windows:
            x = torch.load(cache / f"{key}.pt", weights_only=True)
            stored = torch.load(cache / f"{key}.labels.pt", weights_only=True)
            valid = stored["valid"]
            layers = None
            if model.mix_layers:
                name = f"{key}.L{'-'.join(map(str, model.mix_layers))}.pt"
                layers = torch.load(cache / name, weights_only=True)[None].float()
            with torch.no_grad():
                out = model(x[None].float(), valid[None], layers)["pitch_intervals"]
            prob = torch.softmax(out["predictions"]["melody_pitch"][0], -1).numpy()
            prob[~valid.numpy()] = 0
            y = stored["labels"]["melody_pitch"].numpy()
            mask = stored["labels"]["melody_pitch_mask"].numpy() & valid.numpy()
            windows[key] = dict(
                prob=prob,
                y=y,
                mask=mask,
                embedding=out["embedding"][0].numpy(),
                pred=describe(prob),
                truth=describe(one_hot(y, mask)) if mask.any() else None,
            )
        return windows[key]

    rows = []
    for pair in pairs:
        spec = next(iter(alignment_specs(pair)), None)
        if spec is None:
            continue
        a, b = window(pair["a"], spec[0]), window(pair["b"], spec[1])
        row = dict(
            kind=pair["kind"],
            target=pair["targets"].get("pitch_intervals"),
            oracle=(pair.get("oracle") or {}).get("factors", {}).get("pitch_intervals", {}).get("score"),
            heads_embedding=float((a["embedding"] * b["embedding"]).sum()),
        )
        for source in ("pred", "truth"):
            if a[source] and b[source]:
                row.update({f"{source}_{k}": v for k, v in compare(a[source], b[source]).items()})
        rows.append(row)

    def values(method, **match):
        return [r[method] for r in rows if r.get(method) is not None and all(r[k] == v for k, v in match.items())]

    methods = ["heads_embedding", "oracle"] + [
        f"{s}_{k}"
        for s in ("pred", "truth")
        for k in ("profile_noshift", "profile_shiftmax", "transition_shiftmax", "tokens_smith_waterman")
    ]
    summary = {
        m: dict(
            pitch_auc=auc(values(m, target=1), values(m, target=0)),
            transpose_vs_hard_negative_auc=auc(values(m, kind="transpose"), values(m, kind="hard_negative")),
            kind_mean={k: round(float(np.mean(values(m, kind=k))), 3) for k in sorted(by_kind) if values(m, kind=k)},
        )
        for m in methods
    }
    result = dict(
        split=args.split,
        pairs=len(rows),
        seed=args.seed,
        checkpoint=args.checkpoint,
        frame_accuracy=frame_accuracy(windows.values()),
        summary=summary,
    )
    save_json(args.out, dict(result, rows=rows))
    print(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main()
