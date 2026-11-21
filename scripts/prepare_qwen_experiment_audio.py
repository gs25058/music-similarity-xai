"""Independent procedural source groups for the Qwen evidence experiment.

No human similarity labels are invented. Original/derived audio is split before
rendering; pairs only connect the two originals in their assigned source group.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import soundfile as sf

from src.data import materialize_record, render, save_json, transform
from src.features import FACTORS
from src.synthetic import compose, hard_negative_legacy as hard_negative, pair_entry  # frozen 2026-11-06 generator
from src.train import audit_manifest


def prepare(out, train_groups=12, validation_groups=4, test_groups=8,
            first_original=1000, seed=20261106):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new output directory; existing experiments are immutable")
    sizes = dict(train=train_groups, validation=validation_groups, test=test_groups)
    if min(sizes.values()) < 1 or first_original < 1000:
        raise ValueError("Need nonempty splits and fresh original IDs >= 1000")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(np.arange(first_original, first_original+2*sum(sizes.values())))
    cursor = 0
    membership, pairs, insertions, groups = {}, [], [], {}
    for split, count in sizes.items():
        for g in range(count):
            records = []
            ids = []
            for index in indices[cursor:cursor+2]:
                r = compose(int(index)); sid = r["original_id"]
                r["split"] = split
                membership[sid] = split
                ids.append(sid)
                base = materialize_record(r, out/"audio", sid+"_base")
                records.append((r, base))
                for kind, variant, targets in [
                    ("transpose", transform(r, transpose=3), [1, 1, None, 1]),
                    ("tempo", transform(r, tempo=1.15), [1, 1, 1, 1]),
                    ("instrument", transform(r, instrument=True), [1, 1, 1, 1]),
                    ("hard_negative", hard_negative(r), [0, 1, 1, 1]),
                ]:
                    item = materialize_record(variant, out/"audio", sid+"_"+kind)
                    pairs.append(pair_entry(base, item, split, kind, targets, [sid]))
            cursor += 2
            group_id = f"{split}_group_{g:03}"
            groups[group_id] = ids
            (source, a), (background, b) = records
            pairs.append(pair_entry(a, b, split, "different_original", [0, 0, 0, 0], ids))
            motif = render(source)
            left = np.r_[render(hard_negative(source)), motif, render(background)[:24000*7]]
            right = np.r_[render(hard_negative(background)), render(background)[:24000*5], motif,
                          render(hard_negative(background))[:24000*9]]
            folder = out/"insertion"/group_id
            folder.mkdir(parents=True, exist_ok=True)
            sf.write(folder/"song_a.wav", left, 24000)
            sf.write(folder/"song_b.wav", right, 24000)
            insertions.append(dict(a=str((folder/"song_a.wav").resolve()),
                b=str((folder/"song_b.wav").resolve()), split=split, kind="insertion", original_ids=ids,
                truth=dict(a=dict(start=10., end=20.), b=dict(start=15., end=25.),
                           factors={f:1 for f in FACTORS})))
    manifest = dict(schema_version=1, seed=seed, split_originals=membership, factors=list(FACTORS),
        pairs=pairs, insertion_cases=insertions, declared_source_groups=groups,
        renderer="deterministic_oscillator_24000Hz", dataset_scope="procedural_not_real_music_or_human_gold",
        pair_label_semantics="controlled factor transformations; not global human similarity verdicts")
    audit_manifest(manifest)
    save_json(out/"manifest.json", manifest)
    return dict(originals=len(membership), groups=sizes, pairs=len(pairs), insertions=len(insertions),
                manifest=str(out/"manifest.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--train-groups", type=int, default=12)
    p.add_argument("--validation-groups", type=int, default=4)
    p.add_argument("--test-groups", type=int, default=8)
    p.add_argument("--first-original", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261106)
    print(json.dumps(prepare(**vars(p.parse_args()))))
