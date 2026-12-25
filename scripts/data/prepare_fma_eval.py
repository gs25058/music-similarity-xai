"""Build the FMA evaluation set from selected candidates, their downloads and Demucs stems."""

import argparse
import collections
import json
import time
from pathlib import Path

import soundfile as sf

from src.data import fma_pairs as fp
from src.data.fma import audit_artist_split
from src.data.pop909 import parallel_map
from src.utils import save_json


def analyse(song):
    acc = sf.read(song["stems"]["accompaniment"], dtype="float32")[0]
    return song["track_id"], fp.estimate_tempo(acc)[0], fp.estimate_key(acc)


def resynth(song):
    return song["track_id"], fp.resynthesize(song, fp._CTX["out"])


def write_silver_labels(song):
    labels = fp.silver_labels(song)
    path = fp._CTX["out"] / "silver" / f"fma_{song['track_id']}.json"
    path.write_text(json.dumps(labels) + "\n")
    return song["track_id"], str(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", required=True)
    p.add_argument("--fetch-manifest", required=True)
    p.add_argument("--stems", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261121)
    p.add_argument("--min-vocal-activity", type=float, default=fp.VOCAL_MIN_ACTIVITY)
    p.add_argument("--skip-silver", action="store_true")
    args = p.parse_args()
    started = time.perf_counter()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit("Use a new output directory")
    (out / "audio").mkdir(parents=True)
    (out / "silver").mkdir()
    cand = json.loads(Path(args.candidates).read_text())
    fetched = {f["track_id"]: f for f in json.loads(Path(args.fetch_manifest).read_text())["files"]}
    stems = Path(args.stems)
    separator = json.loads((stems / "separator.json").read_text())
    songs, dropped = [], collections.Counter()
    for c in cand["candidates"]:
        tid = c["track_id"]
        meta_path = stems / f"{tid:06d}.json"
        if tid not in fetched or not meta_path.exists():
            dropped["not_fetched_or_not_separated"] += 1
            continue
        meta = json.loads(meta_path.read_text())
        if meta["source_sha256"] != fetched[tid]["sha256"]:
            raise SystemExit(f"Stem/source hash mismatch for {tid}")
        if meta["vocal_activity"] < args.min_vocal_activity:
            dropped["vocal_activity_below_min"] += 1
            continue
        if meta["seconds"] < 60:
            dropped["shorter_than_60s"] += 1
            continue
        songs.append(
            {
                **c,
                "source_sha256": meta["source_sha256"],
                "vocal_activity": meta["vocal_activity"],
                "stems": dict(
                    vocals=str(stems / f"{tid:06d}_vocals.flac"),
                    accompaniment=str(stems / f"{tid:06d}_accompaniment.flac"),
                ),
            }
        )
    audit_artist_split(songs)
    for split in ("train", "validation", "test"):
        if sum(s["split"] == split for s in songs) < 4:
            raise SystemExit(f"Too few songs in {split} after filtering")
    fp._CTX.update(out=out, songs=songs, seed=args.seed)
    tempo, key = {}, {}
    for tid, bpm, k in parallel_map(analyse, songs, args.workers):
        tempo[tid], key[tid] = bpm, k
    fp._CTX.update(tempo=tempo, key=key)
    fp._CTX["resynth"] = dict(parallel_map(resynth, songs, args.workers))
    pairs, cases, excluded = [], [], 0
    for song_pairs, song_cases, n_excluded in parallel_map(fp.build_song_pairs, songs, args.workers):
        pairs += song_pairs
        cases += song_cases
        excluded += n_excluded
    silver = {} if args.skip_silver else dict(parallel_map(write_silver_labels, songs, args.workers))
    manifest = dict(
        schema_version=1,
        usage="evaluation_only",
        pair_version=fp.PAIR_VERSION,
        seed=args.seed,
        factors=list(fp.FACTORS),
        split_originals={f"fma_{s['track_id']}": s["split"] for s in songs},
        pairs=pairs,
        insertion_cases=cases,
        songs=[
            dict(
                original_id=f"fma_{s['track_id']}",
                track_id=s["track_id"],
                artist=s["artist"],
                artist_id=s["artist_id"],
                album_id=s["album_id"],
                title=s["title"],
                genre_top=s["genre_top"],
                license=s["license"],
                license_url=s["license_url"],
                license_title=s["license_title"],
                source_sha256=s["source_sha256"],
                split=s["split"],
                vocal_activity=s["vocal_activity"],
                estimated_tempo_bpm=round(tempo[s["track_id"]], 3),
                estimated_key=dict(tonic=key[s["track_id"]][0], mode=key[s["track_id"]][1]),
                silver_labels=silver.get(s["track_id"]),
            )
            for s in songs
        ],
        selection=dict(
            filters=cand["filters"],
            eligible_tracks=cand["eligible"],
            candidates=len(cand["candidates"]),
            dropped=dict(dropped),
            kept=len(songs),
            min_vocal_activity=args.min_vocal_activity,
            partner_candidates_excluded_same_album_or_similar_title=excluded,
        ),
        separator=separator,
        sample_rate=fp.SR,
        label_policy="Targets only for factors fixed by construction; others null (masked). Silver labels are automatic estimates.",
        distribution="Audio and derived audio are not distributed; publish scripts and track lists only.",
        build_seconds=round(time.perf_counter() - started, 1),
    )
    save_json(out / "manifest.json", manifest)
    print(
        json.dumps(
            dict(
                songs=len(songs),
                pairs=len(pairs),
                insertion_cases=len(cases),
                dropped=dict(dropped),
                by_kind=collections.Counter(p["kind"] for p in pairs),
                by_split=collections.Counter(p["split"] for p in pairs),
            )
        )
    )


if __name__ == "__main__":
    main()
