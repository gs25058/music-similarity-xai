"""Salience, rarity and element combination for every annotated SMP segment (inputs for task 4).

Corpus for rarity: melodies of POP909 train base crops (annotation notes). Notes of SMP segments:
CREPE track of the separated vocal. Factor thresholds: 95th percentile of rhythm / harmony head cosine
and melody score over unrelated FMA validation windows (different artists). Descriptive only;
the 40 court cases needed to evaluate the 'key element' judgement are not available yet.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

from songpair_eval import HOP, SCALES, Songs, route_matrix, normalise
from src.key_elements import NgramCorpus, combination, describe_ko, salience, track_to_notes

WIN = 10.


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="results/full/songpair/features")
    p.add_argument("--encoder", default="checkpoints/full/melody_equivariant.pt")
    p.add_argument("--heads", default="checkpoints/full/heads_mix.pt")
    p.add_argument("--pop909", default="data/pop909_v2_subset300_20261121/manifest.json")
    p.add_argument("--null", type=int, default=2000)
    p.add_argument("--out", default="results/full/songpair/key_elements.json")
    args = p.parse_args()
    from src.melody_encoder import EquivariantMelodyEncoder
    from src.model import FactorModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    e = torch.load(args.encoder, map_location=dev, weights_only=True)
    enc = EquivariantMelodyEncoder(**e["config"]).to(dev).eval()
    enc.load_state_dict(e["state_dict"])
    ck = torch.load(args.heads, map_location="cpu", weights_only=True)
    model = FactorModel(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    rhythm, harmony = model.heads["rhythm"].to(dev).eval(), model.heads["harmony"].to(dev).eval()
    songs = Songs(args.features, enc, rhythm, dev)
    # harmony embeddings of 10 s windows, same start grid as Songs
    def harmony_emb(song):
        d = np.load(Path(args.features)/f"{song}.npz")
        starts = songs.get(song)["starts"]
        n = int(WIN*20)
        last = d["mert_last"]  # decompress once: every d[...] access re-reads the npz member
        cut = [last[int(s*20):int(s*20)+n] for s in starts]
        h = torch.tensor(np.stack([np.pad(c, ((0, n-len(c)), (0, 0))) for c in cut]).astype(np.float32), device=dev)
        v = torch.tensor(np.stack([np.arange(n) < (len(last)-int(s*20)) for s in starts]), device=dev)
        with torch.no_grad():
            z = torch.cat([harmony(h[o:o+256], v[o:o+256])["embedding"] for o in range(0, len(h), 256)]).cpu().numpy()
        return z
    cache = {}
    def emb(s):
        if s not in cache:
            cache[s] = harmony_emb(s)
        return cache[s]
    matrices = {}
    def matrix(x, y):
        if (x, y) not in matrices:
            matrices[(x, y)] = route_matrix(songs.get(x), songs.get(y), WIN)[0]
        return matrices[(x, y)]
    # corpus
    m = json.load(open(args.pop909))
    seen, corpus = set(), NgramCorpus()
    for q in m["pairs"]:
        if q["split"] != "train" or q["a"]["annotation"] in seen:
            continue
        seen.add(q["a"]["annotation"])
        corpus.add(json.loads(Path(q["a"]["annotation"]).read_text()).get("melody", []))
    print(f"rarity corpus: {corpus.documents} POP909 train melodies, {len(corpus.df)} distinct n-grams", flush=True)
    # unrelated windows for thresholds: FMA validation songs, different artists
    artists = {s["id"]: s.get("artist") for s in json.load(open("results/full/songpair/songs.json"))}
    fma = sorted(f.stem for f in Path(args.features).glob("fma_*.npz"))
    rng = np.random.default_rng(0)
    mel, rhy, har = [], [], []
    while len(mel) < args.null:
        x, y = rng.choice(fma, 2, replace=False)
        if artists[x] == artists[y]:
            continue
        X, Y = songs.get(x), songs.get(y)
        M = matrix(x, y)
        i, j = rng.integers(len(X["starts"])), rng.integers(len(Y["starts"]))
        mel.append(float(M[i, j]))
        rhy.append(float(X["rhythm"][WIN][i] @ Y["rhythm"][WIN][j]))
        har.append(float(emb(x)[i] @ emb(y)[j]))
    thresholds = dict(melody=float(np.percentile(mel, 95)), rhythm=float(np.percentile(rhy, 95)), harmony=float(np.percentile(har, 95)))
    import csv, re
    vid = lambda u: re.search(r"(?:v=|youtu\.be/)([\w-]{11})", u).group(1)
    have = {f.stem for f in Path(args.features).glob("*.npz")}
    rows = []
    for r in csv.DictReader(open("data/external/smp_dataset/smp_dataset.csv", encoding="utf-8")):
        a, b = f"smp_{vid(r['ori_link'])}", f"smp_{vid(r['comp_link'])}"
        if a not in have or b not in have:
            continue
        A, B = songs.get(a), songs.get(b)
        S_a = normalise(matrix(a, a))
        M = matrix(a, b)
        with np.load(f"results/full/smp/pitch_tracks/crepe/{a.removeprefix('smp_')}_vocals.npz") as d:
            midi, conf = d["midi"], d["confidence"]
        for ta, tb in zip(json.loads(r["ori_times"]), json.loads(r["comp_times"])):
            i, j = int(np.argmin(np.abs(A["starts"]-ta))), int(np.argmin(np.abs(B["starts"]-tb)))
            s = int(A["starts"][i]*20)
            notes = track_to_notes(midi[s:s+200], conf[s:s+200])
            seg = dict(relation=r["relation"], pair=int(r["pair_number"]), a=a, b=b, ta=float(ta), tb=float(tb),
                       melody_score=float(M[i, j]), rhythm_score=float(A["rhythm"][WIN][i] @ B["rhythm"][WIN][j]),
                       harmony_score=float(emb(a)[i] @ emb(b)[j]),
                       salience=salience(S_a, i, A["starts"], WIN, threshold=1.5, song_seconds=float(A["starts"][-1]+WIN)),
                       rarity=corpus.rarity(notes))
            seg["combination"] = combination(dict(melody=seg["melody_score"], rhythm=seg["rhythm_score"], harmony=seg["harmony_score"]), thresholds)
            seg["description_ko"] = describe_ko(seg)
            rows.append(seg)
    def agg(sel):
        f = lambda k: [x[k] for x in sel]
        return dict(n=len(sel), repetitions_median=float(np.median([x["salience"]["repetitions"] for x in sel])),
                    song_share_median=float(np.median([x["salience"]["song_share"] for x in sel])),
                    rarity_bits_median=float(np.median([x["rarity"]["mean_surprise_bits"] for x in sel if x["rarity"]["status"] == "available"] or [0])),
                    rarity_available=float(np.mean([x["rarity"]["status"] == "available" for x in sel])),
                    factors_count_mean=float(np.mean([x["combination"]["count"] for x in sel])),
                    factor_rates={k: float(np.mean([k in x["combination"]["factors_above_unrelated_q95"] for x in sel])) for k in ("melody", "rhythm", "harmony")})
    report = dict(status="descriptive_inputs_for_key_element_judgement", thresholds=thresholds, corpus_melodies=corpus.documents,
                  all=agg(rows), plag=agg([r for r in rows if r["relation"] == "plag"]), remake=agg([r for r in rows if r["relation"] == "remake"]))
    Path(args.out).write_text(json.dumps(dict(report, segments=rows), indent=1, ensure_ascii=False, default=float)+"\n")
    print(json.dumps(report, indent=1))
    for r in rows[:3]:
        print(r["relation"], r["description_ko"])


if __name__ == "__main__":
    main()
