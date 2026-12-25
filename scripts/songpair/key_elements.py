"""Salience, rarity and above-threshold factors of every annotated SMP segment."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.models.factor_model import load_factor_model
from src.models.melody_encoder import load_melody_encoder
from src.songpair.alignment import FPS, WIN, Songs, batched, cut_windows, normalise, route_matrix, window_mask
from src.songpair.key_elements import NgramCorpus, combination, describe_ko, pop909_corpus, salience, track_to_notes
from src.songpair.scoring import SMP_CSV, available_songs, smp_pairs, smp_track, song_artists
from src.utils import save_json


class Scores:
    """Melody matrices and rhythm/harmony cosines of 10 s windows."""

    def __init__(self, features, encoder, heads, device):
        model = load_factor_model(heads, device)
        self.features, self.harmony, self.device = Path(features), model.heads["harmony"], device
        self.songs = Songs(features, load_melody_encoder(encoder, device), model.heads["rhythm"], device)
        self.matrices, self.embeddings = {}, {}

    def matrix(self, a, b):
        if (a, b) not in self.matrices:
            self.matrices[a, b] = route_matrix(self.songs.get(a), self.songs.get(b), WIN)[0]
        return self.matrices[a, b]

    def harmony_embedding(self, song):
        if song not in self.embeddings:
            with np.load(self.features / f"{song}.npz") as d:
                frames = d["mert_last"]
            starts = self.songs.get(song)["starts"]
            self.embeddings[song] = batched(
                lambda x, v: self.harmony(x, v)["embedding"],
                cut_windows(frames, starts, WIN),
                window_mask(len(frames), starts, WIN),
                self.device,
            )
        return self.embeddings[song]

    def at(self, a, b, i, j):
        rhythm = self.songs.get(a)["rhythm"][WIN][i] @ self.songs.get(b)["rhythm"][WIN][j]
        return dict(
            melody=float(self.matrix(a, b)[i, j]),
            rhythm=float(rhythm),
            harmony=float(self.harmony_embedding(a)[i] @ self.harmony_embedding(b)[j]),
        )


def unrelated_thresholds(scores, names, count):
    """95th percentile per factor over random windows of FMA songs by different artists."""
    artists, rng, null = song_artists(), np.random.default_rng(0), []
    while len(null) < count:
        x, y = rng.choice(names, 2, replace=False)
        if artists[x] == artists[y]:
            continue
        i, j = rng.integers(len(scores.songs.get(x)["starts"])), rng.integers(len(scores.songs.get(y)["starts"]))
        null.append(scores.at(x, y, i, j))
    return {f: float(np.percentile([x[f] for x in null], 95)) for f in ("melody", "rhythm", "harmony")}


def describe(segment, scores, corpus, thresholds):
    a, b = segment["a"], segment["b"]
    starts_a, starts_b = scores.songs.get(a)["starts"], scores.songs.get(b)["starts"]
    i, j = int(np.argmin(np.abs(starts_a - segment["ta"]))), int(np.argmin(np.abs(starts_b - segment["tb"])))
    with np.load(smp_track(a)) as d:
        s = int(starts_a[i] * FPS)
        notes = track_to_notes(d["midi"][s : s + 200], d["confidence"][s : s + 200])
    value = scores.at(a, b, i, j)
    out = dict(
        relation=segment["relation"],
        pair=segment["pair"],
        a=a,
        b=b,
        ta=segment["ta"],
        tb=segment["tb"],
        **{f"{f}_score": x for f, x in value.items()},
        salience=salience(
            normalise(scores.matrix(a, a)), i, starts_a, WIN, threshold=1.5, song_seconds=float(starts_a[-1] + WIN)
        ),
        rarity=corpus.rarity(notes),
        combination=combination(value, thresholds),
    )
    return dict(out, description_ko=describe_ko(out))


def aggregate(rows):
    bits = [x["rarity"]["mean_surprise_bits"] for x in rows if x["rarity"]["status"] == "available"]
    return dict(
        n=len(rows),
        repetitions_median=float(np.median([x["salience"]["repetitions"] for x in rows])),
        song_share_median=float(np.median([x["salience"]["song_share"] for x in rows])),
        rarity_bits_median=float(np.median(bits or [0])),
        rarity_available=len(bits) / max(1, len(rows)),
        factors_count_mean=float(np.mean([x["combination"]["count"] for x in rows])),
        factor_rates={
            k: float(np.mean([k in x["combination"]["factors_above_unrelated_q95"] for x in rows]))
            for k in ("melody", "rhythm", "harmony")
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", default="results/full/songpair/features")
    p.add_argument("--encoder", default="checkpoints/full/melody_equivariant.pt")
    p.add_argument("--heads", default="checkpoints/full/heads_mix.pt")
    p.add_argument("--csv", default=SMP_CSV)
    p.add_argument("--pop909", default="data/pop909_v2_subset300_20261121/manifest.json")
    p.add_argument("--null", type=int, default=2000)
    p.add_argument("--out", default="results/full/songpair/key_elements.json")
    args = p.parse_args()
    scores = Scores(args.features, args.encoder, args.heads, "cuda" if torch.cuda.is_available() else "cpu")
    corpus = pop909_corpus(args.pop909, NgramCorpus())
    print(f"rarity corpus: {corpus.documents} POP909 training melodies, {len(corpus.df)} distinct n-grams", flush=True)
    have = available_songs(args.features)
    thresholds = unrelated_thresholds(scores, sorted(x for x in have if x.startswith("fma_")), args.null)
    rows = [describe(s, scores, corpus, thresholds) for s in smp_pairs(args.csv, have)[1]]
    report = dict(
        thresholds=thresholds,
        corpus_melodies=corpus.documents,
        **{rel: aggregate([r for r in rows if rel in ("all", r["relation"])]) for rel in ("all", "plag", "remake")},
    )
    save_json(args.out, dict(report, segments=rows))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
