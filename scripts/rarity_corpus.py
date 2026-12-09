"""Rarity corpus built with the same front end as the queries (Demucs vocal + CREPE), versus POP909 notes.

The 12/3 rarity measure compared CREPE notes of SMP vocals with POP909 annotation notes, so
transcription errors looked like unseen intervals and almost every passage came out "very rare".
Here the corpus is the CREPE transcription of the FMA *train* split vocals (107 songs; FMA validation
and test are evaluation data and stay out). Variants: interval 4-gram (12/3 setting), interval 3-gram,
contour 4-gram (direction and step/leap only).

Checks (no labels needed):
- saturation: share of windows whose mean surprise is within 0.5 bit of the maximum (unseen n-grams)
- held-out real songs: FMA validation + test vocal windows should look like the corpus, not "rare"
- error dependence: Spearman correlation between rarity and the window's mean CREPE confidence
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from src.key_elements import NgramCorpus, track_to_notes

FPS, WIN = 20, 10.
VARIANTS = {"interval4": (4, "interval"), "interval3": (3, "interval"), "contour4": (4, "contour")}


def load(track):
    with np.load(track) as d:
        return d["midi"], d["confidence"]


def windows(midi, conf, starts):
    for s in starts:
        a, b = int(s*FPS), int((s+WIN)*FPS)
        m, c = midi[a:b], conf[a:b]
        voiced = np.isfinite(m) & (c >= .5)
        yield s, track_to_notes(m, c), float(c[voiced].mean()) if voiced.any() else 0., float(voiced.mean()) if len(m) else 0.


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def summarise(values, cap):
    v = np.asarray([x["mean_surprise_bits"] for x in values])
    if not len(v):
        return dict(n=0)
    return dict(n=len(v), median_bits=float(np.median(v)), iqr_bits=float(np.subtract(*np.percentile(v, [75, 25]))),
                max_bits=cap, saturated=float(np.mean(v >= cap-.5)), unseen_share_median=float(np.median([x["unseen_share"] for x in values])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="data/fma_eval_20261121/manifest.json")
    p.add_argument("--corpus-tracks", default="results/full/rarity_corpus/pitch_tracks/crepe")
    p.add_argument("--heldout-tracks", default="results/full/window_eval/pitch_tracks/crepe")
    p.add_argument("--pop909", default="data/pop909_v2_subset300_20261121/manifest.json")
    p.add_argument("--key-elements", default="results/full/songpair/key_elements.json")
    p.add_argument("--smp-tracks", default="results/full/smp/pitch_tracks/crepe")
    p.add_argument("--out", default="results/full/rarity_corpus/report.json")
    args = p.parse_args()
    songs = json.load(open(args.manifest))["songs"]
    split = {s["track_id"]: s["split"] for s in songs}
    train = [s for s in songs if s["split"] == "train"]
    heldout = [s for s in songs if s["split"] in ("validation", "test")]
    train_artists = {s["artist_id"] for s in train}
    assert not train_artists & {s["artist_id"] for s in heldout}, "artist split leaked"

    corpora = {}
    for name, (n, alphabet) in VARIANTS.items():
        fma = NgramCorpus(n, alphabet)
        used = 0
        for s in train:
            t = Path(args.corpus_tracks)/f"{s['track_id']:06d}_vocals.npz"
            if not t.exists():
                continue
            midi, conf = load(t)
            fma.add(track_to_notes(midi, conf))
            used += 1
        pop = NgramCorpus(n, alphabet)
        m = json.load(open(args.pop909))
        seen = set()
        for q in m["pairs"]:
            if q["split"] != "train" or q["a"]["annotation"] in seen:
                continue
            seen.add(q["a"]["annotation"])
            pop.add(json.loads(Path(q["a"]["annotation"]).read_text()).get("melody", []))
        corpora[name] = dict(fma_crepe=fma, pop909_notes=pop)
        print(f"{name}: FMA train CREPE {fma.documents} songs ({len(fma.df)} n-grams), POP909 notes {pop.documents} ({len(pop.df)})", flush=True)

    # query windows: SMP annotated A segments, and held-out FMA validation/test vocal windows (every 10 s)
    smp = []
    for x in json.load(open(args.key_elements))["segments"]:
        midi, conf = load(Path(args.smp_tracks)/f"{x['a'].removeprefix('smp_')}_vocals.npz")
        s = float(np.round(x["ta"]))
        for _, notes, c, v in windows(midi, conf, [s]):
            smp.append(dict(relation=x["relation"], notes=notes, conf=c, voiced=v))
    held = []
    for s in heldout:
        t = Path(args.heldout_tracks)/f"{s['track_id']:06d}_vocals.npz"
        if not t.exists():
            continue
        midi, conf = load(t)
        for _, notes, c, v in windows(midi, conf, np.arange(0, len(midi)/FPS-WIN, WIN)):
            if v >= .3:
                held.append(dict(notes=notes, conf=c, voiced=v))
    print(f"queries: {len(smp)} SMP segments, {len(held)} voiced held-out FMA windows", flush=True)

    report = dict(status="rarity_corpus_front_end_matched", corpus_songs=sum(1 for s in train if (Path(args.corpus_tracks)/f"{s['track_id']:06d}_vocals.npz").exists()),
                  heldout_windows=len(held), smp_segments=len(smp), variants={})
    for name, cs in corpora.items():
        res = {}
        for cname, corpus in cs.items():
            cap = -math.log2(.5/(corpus.documents+1))
            def rar(q):
                r = corpus.rarity(q["notes"])
                return r if r["status"] == "available" else None
            out = {}
            for qname, qs in (("smp_all", smp), ("smp_plag", [q for q in smp if q["relation"] == "plag"]),
                              ("smp_remake", [q for q in smp if q["relation"] == "remake"]), ("fma_heldout", held)):
                vals = [(rar(q), q) for q in qs]
                ok = [(r, q) for r, q in vals if r]
                out[qname] = dict(summarise([r for r, _ in ok], cap), available=len(ok)/max(1, len(qs)),
                                  spearman_vs_confidence=spearman([r["mean_surprise_bits"] for r, _ in ok], [q["conf"] for _, q in ok]))
            res[cname] = out
        report["variants"][name] = res
        print(name, json.dumps(res, indent=1, default=float), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1, default=float)+"\n")


if __name__ == "__main__":
    main()
