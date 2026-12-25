"""Window-level melody evaluation on FMA and POP909 pairs.

Every pair becomes aligned 10 s windows whose label is known by construction. `extract` stores the windows
and melody-head posteriors (GPU); `score` compares front ends (mix, separated vocal, transcribed notes) and
encoders, with thresholds at the 95th percentile of validation negatives.
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from src.models.backends import LearnedBackend
from src.models.melody_encoder import load_melody_encoder
from src.models.melody_input import (
    FRAMES,
    WINDOW,
    best_shift_cosine,
    encode_window,
    notes_window,
    pad_window,
    read_window,
    vocal_activity,
)
from src.utils import auc, save_json

HOP = 5.0
FMA_A_STEMS = Path("data/fma_stems_20261121")
FMA_B_STEMS = Path("data/fma_eval_b_stems_20261123")
FMA_A_NOTES = Path("data/fma_silver_notes_20261123")
FMA_B_NOTES = Path("data/fma_silver_notes_b_20261123")
FRONTS = ("mix", "vocal", "notes")


def fma_side(mix, name, stems, notes):
    return dict(
        mix=mix,
        vocal=str(stems / f"{name}_vocals.flac"),
        accompaniment=str(stems / f"{name}_accompaniment.flac"),
        notes=str(notes / f"{name}_vocals.notes.json"),
    )


def centred(span):
    return max(0.0, (span["start"] + span["end"]) / 2 - WINDOW / 2)


def fma_windows(manifest, split, per_pair):
    pairs = [p for p in manifest["pairs"] if p["split"] == split]
    insertion_a = {p["original_ids"][0]: p["truth"]["a"] for p in pairs if p["kind"] == "insertion"}
    out = []
    for p in pairs:
        song, kind = p["original_ids"][0], p["kind"]
        b_name = Path(p["b"]["audio"]).stem
        a = fma_side(p["a"]["audio"], f"{int(song.removeprefix('fma_')):06d}", FMA_A_STEMS, FMA_A_NOTES)
        b = fma_side(p["b"]["audio"], b_name, FMA_B_STEMS, FMA_B_NOTES)
        inserted = kind in ("insertion", "insertion_control")
        if inserted:
            # A control keeps the A window of the insertion and moves B to the unrelated segment.
            span = insertion_a[song] if kind == "insertion_control" else p["truth"]["a"]
            starts = [(centred(span), centred(p["truth"]["b"]))]
        else:
            duration_a, duration_b = sf.info(a["mix"]).duration, sf.info(b["mix"]).duration
            scale = p["truth"].get("time_map_a_to_b", {}).get("scale", 1.0) if kind == "melody_borrow" else 1.0
            starts = [
                (t, t * scale) for t in np.arange(0, duration_a - WINDOW, HOP) if t * scale + WINDOW <= duration_b
            ]
        kept = []
        for sa, sb in starts:
            activity = [
                vocal_activity(read_window(side["vocal"], t), read_window(side["accompaniment"], t))
                for side, t in ((a, sa), (b, sb))
            ]
            if min(activity) >= 0.5:
                kept.append((float(sa), float(sb), activity))
        if not inserted and len(kept) > per_pair:
            kept = [kept[i] for i in np.linspace(0, len(kept) - 1, per_pair).round().astype(int)]
        out += [
            dict(
                dataset="fma",
                split=split,
                kind=kind,
                target=p["targets"].get("pitch_intervals"),
                pair=b_name,
                a=dict(a, start=sa),
                b=dict(b, start=sb),
                vocal_activity=activity,
            )
            for sa, sb, activity in kept
        ]
    return out


def pop909_windows(manifest, split, per_kind, seed=0):
    pairs = [p for p in manifest["pairs"] if p["split"] == split]
    rng = np.random.default_rng(seed)  # same sample as src.evaluate --pairs-per-kind
    kept = []
    for kind in sorted({p["kind"] for p in pairs}):
        idx = [i for i, p in enumerate(pairs) if p["kind"] == kind]
        kept += sorted(rng.choice(idx, size=min(per_kind, len(idx)), replace=False).tolist())
    return [
        dict(
            dataset="pop909",
            split=split,
            kind=p["kind"],
            target=p["targets"]["pitch_intervals"],
            pair=Path(p["b"]["audio"]).stem,
            a=dict(mix=p["a"]["audio"], start=0.0),
            b=dict(mix=p["b"]["audio"], start=0.0),
        )
        for p in (pairs[i] for i in sorted(kept))
        if p["targets"].get("pitch_intervals") is not None
    ]


def extract(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fma = json.loads(Path(args.fma_manifest).read_text())
    pop = json.loads(Path(args.pop909_manifest).read_text())
    windows = []
    for split in ("validation", "test"):
        windows += fma_windows(fma, split, args.per_pair)
        windows += pop909_windows(pop, split, args.per_kind)
    print(json.dumps(collections.Counter(f"{w['dataset']}/{w['split']}/{w['kind']}" for w in windows)), flush=True)
    backend = LearnedBackend(args.checkpoint, args.device)
    posteriors, index = [], {}

    def posterior(path, start):
        key = f"{path}@{start:.3f}"
        if key not in index:
            x = read_window(path, start)
            silent = len(x) < 800 or np.max(np.abs(x)) < 1e-6
            pc = np.zeros((FRAMES, 12)) if silent else backend.melody_posterior(pad_window(x), len(x))[0]
            index[key] = len(posteriors)
            posteriors.append(pc.astype(np.float16))
        return index[key]

    for i, w in enumerate(windows, 1):
        for side in (w["a"], w["b"]):
            side["post_mix"] = posterior(side["mix"], side["start"])
            if w["dataset"] == "fma":
                side["post_vocal"] = posterior(side["vocal"], side["start"])
        if i % 200 == 0:
            print(f"{i}/{len(windows)} windows, {len(posteriors)} posteriors", flush=True)
    np.save(out / "posteriors.npy", np.stack(posteriors))
    save_json(out / "windows.json", dict(source_checkpoint=args.checkpoint, windows=windows))
    clips = sorted({w[s]["mix"] for w in windows if w["dataset"] == "pop909" for s in ("a", "b")})
    (out / "pop909_audio.txt").write_text("\n".join(clips) + "\n")
    print(f"{len(windows)} window pairs, {len(posteriors)} posteriors, {len(clips)} POP909 clips to transcribe")


def score_rows(windows, posteriors, encoders, pop909_notes):
    def side_input(w, side, front):
        if front == "mix":
            return posteriors[side["post_mix"]]
        if front == "vocal":
            return posteriors[side["post_vocal"]] if "post_vocal" in side else None
        if w["dataset"] == "fma":
            return notes_window(side["notes"], side["start"])
        return notes_window(pop909_notes / (Path(side["mix"]).stem + ".notes.json"), 0.0)

    def profile(x):
        v = x.sum(0)
        return v / (np.linalg.norm(v) + 1e-9)

    rows = []
    for w in windows:
        for front in FRONTS:
            a, b = side_input(w, w["a"], front), side_input(w, w["b"], front)
            if a is None or b is None or a.sum() < 1 or b.sum() < 1:
                continue
            rows.append(
                dict(
                    dataset=w["dataset"],
                    split=w["split"],
                    kind=w["kind"],
                    target=w["target"],
                    front=front,
                    profile_shift=best_shift_cosine(profile(a), profile(b)),
                    **{
                        name: best_shift_cosine(encode_window(encoder, a), encode_window(encoder, b))
                        for name, encoder in encoders.items()
                    },
                )
            )
    return rows


def summarise(rows, method):
    def values(dataset, split, **match):
        return [
            r[method]
            for r in rows
            if r["dataset"] == dataset and r["split"] == split and all(r[k] == v for k, v in match.items())
        ]

    thresholds = {}
    for dataset in ("pop909", "fma"):
        negatives = values(dataset, "validation", target=0)
        thresholds[dataset] = float(np.percentile(negatives, 95)) if len(negatives) >= 20 else None
    entry = dict(thresholds=thresholds)
    for dataset in ("pop909", "fma"):
        pos, neg = values(dataset, "test", target=1), values(dataset, "test", target=0)
        if not pos and not neg:
            continue
        kinds = sorted({r["kind"] for r in rows if r["dataset"] == dataset and r["split"] == "test"})
        result = dict(
            n_pos=len(pos),
            n_neg=len(neg),
            auc=auc(pos, neg),
            kind_mean={k: round(float(np.mean(values(dataset, "test", kind=k))), 3) for k in kinds},
        )
        for source, t in thresholds.items():
            if t is not None:
                result[f"at_{source}_threshold"] = dict(
                    threshold=round(t, 4),
                    tpr=float(np.mean(np.array(pos) >= t)) if pos else None,
                    fpr=float(np.mean(np.array(neg) >= t)) if neg else None,
                )
        if dataset == "fma":
            result["insertion_vs_control_auc"] = auc(
                values("fma", "test", kind="insertion"), values("fma", "test", kind="insertion_control")
            )
            result["borrow_vs_hard_negative_auc"] = auc(
                values("fma", "test", kind="melody_borrow"), values("fma", "test", kind="hard_negative")
            )
        entry[dataset] = result
    return entry


def score(args):
    out = Path(args.out)
    meta = json.loads((out / "windows.json").read_text())
    encoders = {Path(path).stem: load_melody_encoder(path) for path in args.encoders}
    rows = score_rows(
        meta["windows"], np.load(out / "posteriors.npy").astype(np.float32), encoders, Path(args.pop909_notes)
    )
    report = {
        f"{front}/{method}": summarise([r for r in rows if r["front"] == front], method)
        for front in FRONTS
        for method in ("profile_shift", *encoders)
    }
    save_json(
        args.report,
        dict(
            source_checkpoint=meta["source_checkpoint"],
            encoders=args.encoders,
            counts=collections.Counter(f"{r['dataset']}/{r['split']}/{r['front']}" for r in rows),
            report=report,
        ),
    )
    for name, entry in report.items():
        print(
            name,
            json.dumps(
                {d: {k: v for k, v in entry[d].items() if k != "kind_mean"} for d in ("pop909", "fma") if d in entry}
            ),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["extract", "score"])
    p.add_argument("--fma-manifest", default="data/fma_eval_20261121/manifest.json")
    p.add_argument("--pop909-manifest", default="data/pop909_v2_subset300_20261121/manifest.json")
    p.add_argument("--checkpoint", default="checkpoints/full/heads_mix.pt")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="results/full/window_eval")
    p.add_argument("--per-pair", type=int, default=4)
    p.add_argument("--per-kind", type=int, default=100)
    p.add_argument("--pop909-notes", default="results/full/window_eval/pop909_notes")
    p.add_argument("--encoders", nargs="*", default=["checkpoints/full/melody_equivariant.pt"])
    p.add_argument("--report", default="results/full/window_eval/report.json")
    args = p.parse_args()
    torch.set_num_threads(4)
    {"extract": extract, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
