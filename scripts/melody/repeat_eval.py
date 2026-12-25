"""Compare melody encoders on repeated sections of FMA validation songs (scripts/data/mine_repeats.py).

AUC of repeats against hard negatives of the same song, with a song-level bootstrap of the difference to the
first encoder.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.models.melody_encoder import load_melody_encoder, paired_shift_similarity
from src.utils import auc, save_json


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoders", nargs="+", required=True)
    p.add_argument("--repeats", nargs="+", required=True)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    torch.set_num_threads(8)
    encoders = {Path(path).stem: load_melody_encoder(path) for path in args.encoders}
    reference, *others = encoders
    rng = np.random.default_rng(0)
    report = {}
    for directory in map(Path, args.repeats):
        pc = torch.from_numpy(np.load(directory / "pc.npy")).float()
        valid = torch.from_numpy(np.load(directory / "valid.npy"))
        examples = json.loads((directory / "examples.json").read_text())["examples"]["validation"]
        rows = [(e["a"], b, target) for e in examples for target, side in ((1, "pos"), (0, "neg")) for b in e[side]]
        song = np.array([e["song"] for e in examples for _ in e["pos"] + e["neg"]])
        a, b, target = (np.array(x) for x in zip(*rows))
        scores = {}
        for name, encoder in encoders.items():
            with torch.no_grad():
                z = torch.cat([encoder(pc[o : o + 512], valid[o : o + 512]) for o in range(0, len(pc), 512)])
            scores[name] = paired_shift_similarity(z[a], z[b]).numpy()

        def subset_auc(name, index):
            s, t = scores[name][index], target[index]
            return auc(s[t == 1], s[t == 0])

        result = {name: dict(auc=subset_auc(name, slice(None))) for name in encoders}
        songs = sorted(set(song))
        for name in others:
            differences = []
            for _ in range(args.bootstrap):
                index = np.concatenate([np.flatnonzero(song == s) for s in rng.choice(songs, len(songs))])
                differences.append(subset_auc(name, index) - subset_auc(reference, index))
            result[name]["minus_" + reference] = dict(
                mean=float(np.mean(differences)), ci95=[float(x) for x in np.percentile(differences, [2.5, 97.5])]
            )
        report[directory.name] = dict(pairs=len(rows), songs=len(songs), **result)
        print(directory.name, json.dumps(report[directory.name], indent=1), flush=True)
    save_json(args.out, report)


if __name__ == "__main__":
    main()
