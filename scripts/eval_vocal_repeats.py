"""Score melody encoders on the same FMA-validation repeated-section pairs (scripts/mine_repeats.py).

AUC of repeat positives against same-song hard negatives, best of 12 cyclic shifts, with a song-level
bootstrap of the difference to the first encoder. Validation data only (no SMP).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch


def auc(pos, neg):
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg).sum()+.5*(pos == neg).sum())/(pos.size*neg.size)) if pos.size and neg.size else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoders", nargs="+", required=True)
    p.add_argument("--repeats", nargs="+", required=True)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    from src.melody_encoder import EquivariantMelodyEncoder
    torch.set_num_threads(8)
    encs = {}
    for path in args.encoders:
        e = torch.load(path, map_location="cpu", weights_only=True)
        enc = EquivariantMelodyEncoder(**e["config"]).eval()
        enc.load_state_dict(e["state_dict"])
        encs[Path(path).stem] = enc
    rng = np.random.default_rng(0)
    report = {}
    for rd in args.repeats:
        d = Path(rd)
        pc = torch.from_numpy(np.load(d/"pc.npy")).float()
        valid = torch.from_numpy(np.load(d/"valid.npy"))
        ex = json.loads((d/"examples.json").read_text())["examples"]["validation"]
        rows = [(e["song"], e["a"], b, t) for e in ex for b, t in [(x, 1) for x in e["pos"]]+[(x, 0) for x in e["neg"]]]
        ids = sorted({r[1] for r in rows} | {r[2] for r in rows})
        where = {w: i for i, w in enumerate(ids)}
        scores = {}
        for name, enc in encs.items():
            with torch.no_grad():
                z = torch.cat([enc(pc[ids[o:o+512]], valid[ids[o:o+512]]) for o in range(0, len(ids), 512)])
            za, zb = z[[where[r[1]] for r in rows]], z[[where[r[2]] for r in rows]]
            scores[name] = torch.stack([(za*torch.roll(zb, k, -1)).sum((1, 2)) for k in range(12)]).max(0).values.numpy()
        t = np.array([r[3] for r in rows])
        song = np.array([r[0] for r in rows])
        songs = sorted(set(song))
        res = {name: dict(auc=auc(s[t == 1], s[t == 0])) for name, s in scores.items()}
        ref = list(scores)[0]
        for name in list(scores)[1:]:
            diffs = []
            for _ in range(args.bootstrap):
                pick = rng.choice(songs, len(songs))
                m = np.concatenate([np.flatnonzero(song == s) for s in pick])
                tt = t[m]
                diffs.append(auc(scores[name][m][tt == 1], scores[name][m][tt == 0])-auc(scores[ref][m][tt == 1], scores[ref][m][tt == 0]))
            res[name]["minus_"+ref] = dict(mean=float(np.mean(diffs)), ci95=[float(x) for x in np.percentile(diffs, [2.5, 97.5])])
        report[d.name] = dict(pairs=len(rows), songs=len(songs), **res)
        print(d.name, json.dumps(report[d.name], indent=1), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1)+"\n")


if __name__ == "__main__":
    main()
