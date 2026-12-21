"""Select FMA tracks for training the melody encoder on repeated sections (chorus 1 vs chorus 2).

Same licence / genre / duration / title filters as the evaluation set (src/fma.eligible_tracks).
Artists of the FMA evaluation splits (validation, test) are excluded; one track per artist;
deterministic sample. Audio stays out of Git; this writes only the list and the reasons.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from src.fma import eligible_tracks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metadata", default="data/external/fma_metadata_20261121/fma_metadata")
    p.add_argument("--index", default="results/fma_eval_20261121/fma_full_index.json")
    p.add_argument("--eval-manifest", default="data/fma_eval_20261121/manifest.json")
    p.add_argument("--count", type=int, default=800)
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--out", default="results/fma_train_20261209/selection.json")
    args = p.parse_args()
    raw = pd.read_csv(Path(args.metadata)/"raw_tracks.csv")
    tracks = pd.read_csv(Path(args.metadata)/"tracks.csv", index_col=0, header=[0, 1])
    genre_top = {int(k): v for k, v in tracks[("track", "genre_top")].dropna().items()}
    available = set(json.load(open(args.index))["track_ids"])
    keep, reasons = eligible_tracks(raw, genre_top, available)
    ev = json.load(open(args.eval_manifest))["songs"]
    eval_artists = {s["artist_id"] for s in ev if s["split"] in ("validation", "test")}
    eval_tracks = {s["track_id"] for s in ev if s["split"] in ("validation", "test")}
    pool = [t for t in keep if t["artist_id"] not in eval_artists and t["track_id"] not in eval_tracks]
    by_artist = {}
    for t in sorted(pool, key=lambda t: t["track_id"]):
        by_artist.setdefault(t["artist_id"], []).append(t)
    rng = np.random.default_rng(args.seed)
    artists = sorted(by_artist)
    rng.shuffle(artists)
    chosen = sorted((by_artist[a][int(rng.integers(len(by_artist[a])))] for a in artists[:args.count]), key=lambda t: t["track_id"])
    assert not {t["artist_id"] for t in chosen} & eval_artists
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dict(
        usage="training (melody encoder, repeated-section positives); evaluation artists excluded",
        filters=dict(reasons=reasons, eligible=len(keep), excluded_eval_artists=len(eval_artists), pool=len(pool), pool_artists=len(by_artist)),
        seed=args.seed, tracks=chosen), indent=1)+"\n")
    Path(args.out).with_name("track_ids.json").write_text(json.dumps([t["track_id"] for t in chosen])+"\n")
    print(f"eligible {len(keep)}, pool {len(pool)} tracks / {len(by_artist)} artists, chosen {len(chosen)}")


if __name__ == "__main__":
    main()
