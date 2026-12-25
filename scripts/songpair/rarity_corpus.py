"""Interval rarity against a CREPE-transcribed FMA corpus versus POP909 annotation notes."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from src.songpair.alignment import FPS, WIN
from src.songpair.key_elements import NgramCorpus, pop909_corpus, track_to_notes
from src.utils import save_json

VARIANTS = {"interval4": (4, "interval"), "interval3": (3, "interval"), "contour4": (4, "contour")}


def load(track):
    with np.load(track) as d:
        return d["midi"], d["confidence"]


def window(midi, conf, start):
    a, b = int(start * FPS), int((start + WIN) * FPS)
    m, c = midi[a:b], conf[a:b]
    voiced = np.isfinite(m) & (c >= 0.5)
    return dict(
        notes=track_to_notes(m, c),
        conf=float(c[voiced].mean()) if voiced.any() else 0.0,
        voiced=float(voiced.mean()) if len(m) else 0.0,
    )


def spearman(x, y):
    if len(x) < 3:
        return None
    return float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])


def summarize(corpus, queries):
    scored = [(corpus.rarity(q["notes"]), q["conf"]) for q in queries]
    scored = [(r, c) for r, c in scored if r["status"] == "available"]
    bits = np.asarray([r["mean_surprise_bits"] for r, _ in scored])
    out = dict(n=len(bits))
    if len(bits):
        cap = -math.log2(0.5 / (corpus.documents + 1))
        out.update(
            median_bits=float(np.median(bits)),
            iqr_bits=float(np.subtract(*np.percentile(bits, [75, 25]))),
            max_bits=cap,
            saturated=float(np.mean(bits >= cap - 0.5)),
            unseen_share_median=float(np.median([r["unseen_share"] for r, _ in scored])),
        )
    return dict(
        out, available=len(scored) / max(1, len(queries)), spearman_vs_confidence=spearman(bits, [c for _, c in scored])
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="data/fma_eval_20261121/manifest.json")
    p.add_argument("--corpus-tracks", default="results/full/rarity_corpus/pitch_tracks/crepe")
    p.add_argument("--heldout-tracks", default="results/full/window_eval/pitch_tracks/crepe")
    p.add_argument("--pop909", default="data/pop909_v2_subset300_20261121/manifest.json")
    p.add_argument("--key-elements", default="results/full/songpair/key_elements.json")
    p.add_argument("--smp-tracks", default="results/full/smp/pitch_tracks/crepe")
    p.add_argument("--out", default="results/full/rarity_corpus/report.json")
    args = p.parse_args()
    songs = json.loads(Path(args.manifest).read_text())["songs"]
    train = [s for s in songs if s["split"] == "train"]
    heldout = [s for s in songs if s["split"] in ("validation", "test")]
    if {s["artist_id"] for s in train} & {s["artist_id"] for s in heldout}:
        raise ValueError("Artist leakage between the corpus and the held-out songs")

    def tracks(directory, chosen):
        paths = [Path(directory) / f"{s['track_id']:06d}_vocals.npz" for s in chosen]
        return [load(t) for t in paths if t.exists()]

    corpus_tracks = tracks(args.corpus_tracks, train)
    held = [
        window(midi, conf, s)
        for midi, conf in tracks(args.heldout_tracks, heldout)
        for s in np.arange(0, len(midi) / FPS - WIN, WIN)
    ]
    held = [q for q in held if q["voiced"] >= 0.3]
    smp = []
    for x in json.loads(Path(args.key_elements).read_text())["segments"]:
        midi, conf = load(Path(args.smp_tracks) / f"{x['a'].removeprefix('smp_')}_vocals.npz")
        smp.append(dict(window(midi, conf, float(np.round(x["ta"]))), relation=x["relation"]))
    print(
        f"{len(corpus_tracks)} corpus songs; queries: {len(smp)} SMP segments, {len(held)} held-out FMA windows",
        flush=True,
    )

    queries = dict(
        smp_all=smp,
        smp_plag=[q for q in smp if q["relation"] == "plag"],
        smp_remake=[q for q in smp if q["relation"] == "remake"],
        fma_heldout=held,
    )
    report = dict(corpus_songs=len(corpus_tracks), heldout_windows=len(held), smp_segments=len(smp), variants={})
    for name, spec in VARIANTS.items():
        fma = NgramCorpus(*spec)
        for midi, conf in corpus_tracks:
            fma.add(track_to_notes(midi, conf))
        corpora = dict(fma_crepe=fma, pop909_notes=pop909_corpus(args.pop909, NgramCorpus(*spec)))
        report["variants"][name] = {
            c: {q: summarize(corpus, qs) for q, qs in queries.items()} for c, corpus in corpora.items()
        }
        print(name, json.dumps(report["variants"][name], indent=1, default=float), flush=True)
    save_json(args.out, report)


if __name__ == "__main__":
    main()
