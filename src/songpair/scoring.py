"""Factor-wise song-pair scores, SMP pairs and the unrelated-pair null distribution."""

import csv
import json
import re
from pathlib import Path

import numpy as np
import torch

from src.models.factor_model import load_factor_model
from src.models.melody_encoder import load_melody_encoder
from src.songpair.alignment import (
    SCALES,
    Songs,
    batched,
    cut_windows,
    multi_scale_melody,
    normalise,
    route_matrix,
    smith_waterman,
    window_mask,
)

FACTORS = ("melody", "harmony", "accompaniment_bass")
SMP_CSV = "data/external/smp_dataset/smp_dataset.csv"
SONG_LIST = "results/full/songpair/songs.json"
SMP_TRACKS = Path("results/full/smp/pitch_tracks/crepe")


class FactorScorer:
    """Smith-Waterman scores of the melody, harmony and accompaniment matrices of a song pair."""

    def __init__(self, songs, heads, features, device):
        self.songs, self.heads, self.fd, self.dev, self.cache = songs, heads, Path(features), device, {}

    def embs(self, song):
        if song not in self.cache:
            starts = self.songs.get(song)["starts"]
            with np.load(self.fd / f"{song}.npz") as d:
                frames = d["mert_last"]
            self.cache[song] = {
                f: {
                    L: batched(
                        lambda x, v: self.heads[f](x, v)["embedding"],
                        cut_windows(frames, starts, L),
                        window_mask(len(frames), starts, L),
                        self.dev,
                    )
                    for L in SCALES
                }
                for f in FACTORS[1:]
            }
        return self.cache[song]

    def matrices(self, a, b):
        A, B = self.songs.get(a), self.songs.get(b)
        _, shift, _ = route_matrix(A, B, 10.0)
        mats = dict(melody=(multi_scale_melody(A, B), shift))
        EA, EB = self.embs(a), self.embs(b)
        for f in FACTORS[1:]:
            mats[f] = (np.mean([normalise(EA[f][L] @ EB[f][L].T) for L in SCALES], 0), np.zeros_like(shift))
        return mats

    def scores(self, a, b, mats=None):
        A, B = self.songs.get(a), self.songs.get(b)
        mats = mats or self.matrices(a, b)
        n = min(mats["melody"][0].shape)
        out = {}
        for f, (m, sh) in mats.items():
            sc, path = smith_waterman(m, sh)
            span = None
            if path:
                (i0, j0), (i1, j1) = path[0], path[-1]
                span = dict(
                    a=[float(A["starts"][i0]), float(A["starts"][i1] + 10)],
                    b=[float(B["starts"][j0]), float(B["starts"][j1] + 10)],
                )
            out[f] = dict(sw_norm=sc / max(1, n), path_cells=len(path), span=span)
        return out


def load_scorer(encoder, heads, features):
    """(songs, scorer) for a melody encoder checkpoint, a factor model checkpoint and a feature directory."""
    torch.set_num_threads(8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_factor_model(heads, device)
    songs = Songs(features, load_melody_encoder(encoder, device), model.heads["rhythm"], device)
    return songs, FactorScorer(songs, model.heads, features, device)


def available_songs(features):
    return {f.stem for f in Path(features).glob("*.npz")}


def video_id(url):
    return re.search(r"(?:v=|youtu\.be/)([\w-]{11})", url).group(1)


def smp_pairs(path, have):
    """SMP song pairs by number and their annotated segments, limited to songs with features."""
    pairs, segments = {}, []
    with open(path, encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            a, b = f"smp_{video_id(r['ori_link'])}", f"smp_{video_id(r['comp_link'])}"
            if a not in have or b not in have:
                continue
            key = int(r["pair_number"])
            pair = pairs.setdefault(
                key,
                dict(a=a, b=b, relation=r["relation"], title_a=r["ori_title"], title_b=r["comp_title"], annotations=[]),
            )
            for ta, tb in zip(json.loads(r["ori_times"]), json.loads(r["comp_times"])):
                pair["annotations"].append((float(ta), float(tb)))
                segments.append(dict(pair=key, a=a, b=b, ta=float(ta), tb=float(tb), relation=r["relation"]))
    return pairs, segments


def smp_track(song):
    return SMP_TRACKS / f"{song.removeprefix('smp_')}_vocals.npz"


def song_artists(path=SONG_LIST):
    return {s["id"]: s.get("artist") for s in json.loads(Path(path).read_text())}


def unrelated_pairs(have, count=None, rng=None):
    """FMA song pairs by different artists; a random subset when ``count`` is given."""
    artists = song_artists()
    fma = sorted(x for x in have if x.startswith("fma_"))
    pairs = [(x, y) for i, x in enumerate(fma) for y in fma[i + 1 :] if artists.get(x) != artists.get(y)]
    if count is None:
        return pairs
    return [pairs[i] for i in rng.choice(len(pairs), size=min(count, len(pairs)), replace=False)]
