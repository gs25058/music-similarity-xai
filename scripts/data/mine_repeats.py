"""Mine repeated sections of songs as vocal positive pairs for the melody encoder.

Repeats are found as diagonal stripes in the self-similarity of the accompaniment chroma, so that sections sung
differently still form pairs. Hard negatives come from the same song with dissimilar accompaniment. Writes one-hot
vocal windows, the example lists and a listening sheet.
"""

import argparse
import collections
import concurrent.futures
import csv
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from src.audio import SAMPLE_RATE
from src.features import FPS
from src.models.melody_input import FRAMES, WINDOW, one_hot_track, vocal_frames
from src.utils import save_json

CHROMA_FPS = 2
STACK = 4  # chroma frames per similarity vector
MIN_LAG = 10.0  # seconds between the two sections
MIN_LENGTH = 10.0  # seconds
QUANTILE = 90  # similarity threshold within a song
MIN_Z = 2.5  # stripe contrast against other lags
STEP = 5.0
CONFIDENCE = 0.5
COPY_AGREEMENT = 0.95  # pitch-class agreement above which a pair counts as a copy
COPY_KEEP = 0.2


def chroma(accompaniment):
    c = librosa.feature.chroma_stft(y=accompaniment, sr=SAMPLE_RATE, hop_length=SAMPLE_RATE // 10, n_fft=8192)
    n = c.shape[1] // 5
    c = c[:, : n * 5].reshape(12, n, 5).mean(-1).T
    stacked = np.concatenate([np.roll(c, -k, 0) for k in range(STACK)], 1)[: max(0, n - STACK + 1)]
    return stacked / (np.linalg.norm(stacked, axis=1, keepdims=True) + 1e-8)


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return zip(edges[::2].tolist(), edges[1::2].tolist())


def stripes(similarity, min_z):
    n = len(similarity)
    first_lag, need = int(MIN_LAG * CHROMA_FPS), int(MIN_LENGTH * CHROMA_FPS)
    if n < first_lag + need:
        return []
    threshold = np.percentile(similarity[np.triu_indices(n, first_lag)], QUANTILE)
    found = []
    for lag in range(first_lag, n - need + 1):
        diagonal = np.diagonal(similarity, lag)
        for start, end in runs(diagonal >= threshold):
            if end - start < need:
                continue
            rows = np.arange(start, end)
            others = [
                float(similarity[rows, rows + l].mean())
                for l in range(-start, n - end + 1)
                if abs(l - lag) > 2 and abs(l) > 2
            ]
            if len(others) <= 5:
                continue
            z = (float(diagonal[start:end].mean()) - np.mean(others)) / (np.std(others) + 1e-8)
            if z >= min_z:
                found.append(
                    dict(
                        t1=start / CHROMA_FPS,
                        t2=(start + lag) / CHROMA_FPS,
                        length=(end - start) / CHROMA_FPS,
                        z=float(z),
                    )
                )
    kept = []
    for s in sorted(found, key=lambda s: -s["z"]):
        if not any(
            abs((s["t2"] - s["t1"]) - (k["t2"] - k["t1"])) <= 2
            and s["t1"] < k["t1"] + k["length"]
            and k["t1"] < s["t1"] + s["length"]
            for k in kept
        ):
            kept.append(s)
    return kept


def pitch_window(midi, confidence, start):
    a = int(start * FPS)
    midi, confidence = midi[a : a + FRAMES], confidence[a : a + FRAMES]
    return one_hot_track(midi, confidence, CONFIDENCE, dtype=np.float16), np.arange(FRAMES) < len(midi)


def mine_song(job):
    rng = np.random.default_rng(job["seed"])
    try:
        vocal = sf.read(job["vocal"], dtype="float32")[0]
        accompaniment = sf.read(job["accompaniment"], dtype="float32")[0]
    except sf.LibsndfileError as error:
        return dict(id=job["id"], error=str(error), windows=[])
    with np.load(job["track"]) as track:
        midi, confidence = track["midi"], track["confidence"]
    active = vocal_frames(vocal, accompaniment)
    features = chroma(accompaniment)
    if len(features) < 60:
        return dict(id=job["id"], stripes=0, windows=[])
    similarity = features @ features.T
    seconds = len(vocal) / SAMPLE_RATE

    def sung(start):
        return (
            start >= 0
            and start + WINDOW <= seconds
            and active[int(start * 2) : int((start + WINDOW) * 2)].mean() >= 0.5
        )

    found, windows, copies = stripes(similarity, job["min_z"]), [], 0
    for stripe in found:
        for offset in np.arange(0, stripe["length"] - WINDOW + 1e-6, STEP).tolist():
            a, b = stripe["t1"] + offset, stripe["t2"] + offset
            if not (sung(a) and sung(b)):
                continue
            pa, pb = pitch_window(midi, confidence, a)[0], pitch_window(midi, confidence, b)[0]
            both = (pa.sum(1) > 0) & (pb.sum(1) > 0)
            agreement = float((pa[both].argmax(1) == pb[both].argmax(1)).mean()) if both.sum() >= 20 else None
            copy = agreement is not None and agreement >= COPY_AGREEMENT
            copies += copy
            if copy and rng.random() > COPY_KEEP:
                continue
            row = similarity[min(int(a * CHROMA_FPS), len(similarity) - 1)]
            median = np.median(row)
            times = np.arange(len(similarity)) / CHROMA_FPS
            candidates = [
                t
                for t, s in zip(times.tolist(), row)
                if abs(t - a) >= WINDOW and abs(t - b) >= WINDOW and s < median and sung(t)
            ]
            negatives = (
                rng.choice(candidates, size=min(2, len(candidates)), replace=False).tolist() if candidates else []
            )
            windows.append(dict(a=a, b=b, negatives=negatives, stripe_z=stripe["z"], agree=agreement, copy=copy))
    arrays = {t: pitch_window(midi, confidence, t) for w in windows for t in [w["a"], w["b"], *w["negatives"]]}
    return dict(id=job["id"], stripes=len(found), copies_seen=copies, seconds=seconds, windows=windows, arrays=arrays)


def make_jobs(args):
    train = sorted({t["track_id"] for t in json.loads(Path(args.selection).read_text())["tracks"]})
    validation = [
        s["track_id"] for s in json.loads(Path(args.val_manifest).read_text())["songs"] if s["split"] == "validation"
    ]
    jobs = []
    for split, ids, stems, tracks in (
        ("train", train, args.train_stems, args.train_tracks),
        ("validation", validation, args.val_stems, args.val_tracks),
    ):
        for track_id in ids:
            paths = dict(
                vocal=Path(stems) / f"{track_id:06d}_vocals.flac",
                accompaniment=Path(stems) / f"{track_id:06d}_accompaniment.flac",
                track=Path(tracks) / f"{track_id:06d}_vocals.npz",
            )
            if all(path.exists() for path in paths.values()):
                jobs.append(
                    dict(split=split, id=f"fma_{track_id}", seed=args.seed + track_id, min_z=args.z_min, **paths)
                )
    return jobs


def summarise(examples, songs):
    agreement = [e["agree"] for e in examples if e["agree"] is not None]
    return dict(
        songs=len(songs),
        songs_with_pairs=len({e["song"] for e in examples}),
        pairs=len(examples),
        with_hard_negative=sum(bool(e["neg"]) for e in examples),
        copies_kept=sum(e["copy"] for e in examples),
        copies_seen=sum(s.get("copies_seen", 0) for s in songs),
        agree_median=float(np.median(agreement)) if agreement else None,
        agree_quartiles=[float(x) for x in np.percentile(agreement, [25, 75])] if agreement else None,
    )


def write_listening_sheet(examples, stems, out, count, seed):
    """Random training pairs as clips of section A, 1 s of silence and section B."""
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    chosen = rng.choice(len(examples), size=min(count, len(examples)), replace=False) if examples else []
    fields = ["clip", "track_id", "ta", "tb", "stripe_z", "pitch_class_agreement", "same_melody", "note"]
    size = int(WINDOW * SAMPLE_RATE)
    with open(out / "sheet.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for k, e in enumerate((examples[i] for i in chosen), 1):
            track_id = int(e["song"].removeprefix("fma_"))
            vocal = sf.read(Path(stems) / f"{track_id:06d}_vocals.flac", dtype="float32")[0]
            a, b = int(e["ta"] * SAMPLE_RATE), int(e["tb"] * SAMPLE_RATE)
            clip = out / f"{k:02d}_fma{track_id}_{e['ta']:.0f}s_{e['tb']:.0f}s.flac"
            sf.write(
                clip,
                np.concatenate([vocal[a : a + size], np.zeros(SAMPLE_RATE, np.float32), vocal[b : b + size]]),
                SAMPLE_RATE,
                subtype="PCM_16",
            )
            writer.writerow(
                dict(
                    clip=str(clip),
                    track_id=track_id,
                    ta=e["ta"],
                    tb=e["tb"],
                    stripe_z=round(e["stripe_z"], 2),
                    pitch_class_agreement=e["agree"],
                    same_melody="",
                    note="",
                )
            )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-stems", default="data/fma_train_20261209/stems")
    p.add_argument("--train-tracks", default="data/fma_train_20261209/pitch_tracks/crepe")
    p.add_argument("--val-manifest", default="data/fma_eval_20261121/manifest.json")
    p.add_argument("--val-stems", default="data/fma_stems_20261121")
    p.add_argument("--val-tracks", default="results/full/window_eval/pitch_tracks/crepe")
    p.add_argument("--selection", default="results/fma_train_20261209/selection.json")
    p.add_argument("--out", default="data/fma_train_20261209/repeats")
    p.add_argument("--listen-out", default="results/fma_train_20261209/listen")
    p.add_argument("--listen", type=int, default=20, help="Pairs on the listening sheet")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--z-min", type=float, default=MIN_Z, help="Minimum stripe contrast")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs(args)
    print(json.dumps(collections.Counter(job["split"] for job in jobs)), flush=True)
    arrays, index, songs = [], {}, []
    examples = {"train": [], "validation": []}
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        for job, result in zip(jobs, pool.map(mine_song, jobs)):
            stored, windows = result.pop("arrays", {}), result.pop("windows")
            songs.append(dict(split=job["split"], **result, windows=len(windows)))

            def add(start):
                key = job["id"], round(start, 2)
                if key not in index:
                    index[key] = len(arrays)
                    arrays.append(stored[start])
                return index[key]

            for w in windows:
                examples[job["split"]].append(
                    dict(
                        song=job["id"],
                        a=add(w["a"]),
                        pos=[add(w["b"])],
                        neg=[add(t) for t in w["negatives"]],
                        ta=w["a"],
                        tb=w["b"],
                        negatives_t=w["negatives"],
                        stripe_z=w["stripe_z"],
                        agree=w["agree"],
                        copy=w["copy"],
                    )
                )
    np.save(out / "pc.npy", np.stack([pc for pc, _ in arrays]))
    np.save(out / "valid.npy", np.stack([valid for _, valid in arrays]))
    summary = {split: summarise(rows, [s for s in songs if s["split"] == split]) for split, rows in examples.items()}
    save_json(out / "examples.json", dict(z_min=args.z_min, summary=summary, songs=songs, examples=examples))
    print(json.dumps(summary, indent=1), flush=True)
    write_listening_sheet(examples["train"], args.train_stems, Path(args.listen_out), args.listen, args.seed)


if __name__ == "__main__":
    main()
