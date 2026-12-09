"""Mine repeated sections (chorus 1 / chorus 2) from the accompaniment, as vocal positive pairs.

Positives are chosen by the *accompaniment* (not by melody), so pairs the current melody encoder
finds dissimilar still enter: re-sung repeats with ornaments, lyric-driven rhythm and transcription
errors. Inputs per song: Demucs stems and the CREPE track of the vocal (same front end as inference).

Constants (fixed before any evaluation):
- accompaniment chroma at 2 Hz, 4-frame (2 s) stacking, cosine self-similarity
- stripe: lag >= 10 s, similarity >= the song's q90 (lags >= 10 s) for >= 10 s
- specificity: stripe mean >= 2.5 sd above the same rows at every other lag (drops loop-based songs)
- windows: 10 s, both with vocal activity on >= half of the 0.5 s frames; 5 s step along the stripe
- near-copies (pitch-class agreement >= 0.95 on co-voiced frames) kept with probability 0.2
- hard negatives: same song, >= 10 s from both windows, accompaniment similarity to the anchor
  below the song median, vocally active; up to 2 per anchor
Outputs: pc.npy (N, 200, 12) one-hot pitch class of the CREPE vocal, valid.npy, examples.json
(groups of anchor / positives / negatives per split) and a listening sheet with clips.
"""
import argparse
import concurrent.futures
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import soundfile as sf

SR, FPS, CH_FPS, WIN = 24000, 20, 2, 10.
STACK, MIN_LAG, MIN_LEN, Q, Z_MIN, STEP = 4, 10., 10., 90, 2.5, 5.
COPY_AGREE, COPY_KEEP, CONF = .95, .2, .5


def chroma(acc):
    import librosa
    c = librosa.feature.chroma_stft(y=acc, sr=SR, hop_length=SR//10, n_fft=8192)  # 10 Hz
    n = c.shape[1]//5
    c = c[:, :n*5].reshape(12, n, 5).mean(-1).T  # 2 Hz
    st = np.concatenate([np.roll(c, -k, 0) for k in range(STACK)], 1)[:max(0, n-STACK+1)]
    return st/(np.linalg.norm(st, axis=1, keepdims=True)+1e-8)


def activity(vocal, acc, frame=SR//2):
    n = min(len(vocal), len(acc))//frame
    v = np.sqrt(np.mean(vocal[:n*frame].reshape(n, frame)**2, 1))
    a = np.sqrt(np.mean(acc[:n*frame].reshape(n, frame)**2, 1))+1e-8
    return v > .1*a


def stripes(S):
    n = len(S)
    lag0, need = int(MIN_LAG*CH_FPS), int(MIN_LEN*CH_FPS)
    if n < lag0+need:
        return []
    iu = np.triu_indices(n, lag0)
    thr = np.percentile(S[iu], Q)
    found = []
    for lag in range(lag0, n-need+1):
        d = np.diagonal(S, lag) >= thr
        t = 0
        while t < len(d):
            if not d[t]:
                t += 1
                continue
            e = t
            while e < len(d) and d[e]:
                e += 1
            if e-t >= need:
                rows = np.arange(t, e)
                mean = float(np.diagonal(S, lag)[t:e].mean())
                others = [float(S[rows, rows+l].mean()) for l in range(-rows[0], n-rows[-1]) if abs(l-lag) > 2 and abs(l) > 2]
                if len(others) > 5:
                    z = (mean-np.mean(others))/(np.std(others)+1e-8)
                    if z >= Z_MIN:
                        found.append(dict(t1=t/CH_FPS, t2=(t+lag)/CH_FPS, length=(e-t)/CH_FPS, mean=mean, z=float(z)))
            t = e
    # non-maximum suppression: overlapping stripes of nearby lags keep the strongest
    found.sort(key=lambda s: -s["z"])
    kept = []
    for s in found:
        if any(abs((s["t2"]-s["t1"])-(k["t2"]-k["t1"])) <= 2 and s["t1"] < k["t1"]+k["length"] and k["t1"] < s["t1"]+s["length"] for k in kept):
            continue
        kept.append(s)
    return kept


def pc_window(midi, conf, start):
    a = int(start*FPS)
    m, c = midi[a:a+int(WIN*FPS)], conf[a:a+int(WIN*FPS)]
    x = np.zeros((int(WIN*FPS), 12), np.float16)
    ok = np.flatnonzero(np.isfinite(m) & (c >= CONF))
    x[ok, np.round(m[ok]).astype(int) % 12] = 1
    valid = np.zeros(int(WIN*FPS), bool)
    valid[:len(m)] = True
    return x, valid


def song(job):
    sid, vocal_path, acc_path, track_path, seed, z_min = job
    global Z_MIN
    Z_MIN = z_min  # worker processes do not see main()'s global
    rng = np.random.default_rng(seed)
    try:
        vocal = sf.read(vocal_path, dtype="float32")[0]
        acc = sf.read(acc_path, dtype="float32")[0]
        with np.load(track_path) as d:
            midi, conf = d["midi"], d["confidence"]
    except Exception as exc:  # unreadable stem
        return dict(id=sid, error=str(exc))
    act = activity(vocal, acc)
    C = chroma(acc)
    if len(C) < 60:
        return dict(id=sid, stripes=0, windows=[])
    S = C @ C.T
    found = stripes(S)
    seconds = len(vocal)/SR
    vocal_ok = lambda s: s >= 0 and s+WIN <= seconds and act[int(s*2):int((s+WIN)*2)].mean() >= .5
    groups, copies = [], 0
    for st in found:
        k = 0.
        while k+WIN <= st["length"]+1e-6:
            a, b = st["t1"]+k, st["t2"]+k
            k += STEP
            if not (vocal_ok(a) and vocal_ok(b)) or b-a < MIN_LAG:
                continue
            xa, va = pc_window(midi, conf, a)
            xb, vb = pc_window(midi, conf, b)
            both = (xa.sum(1) > 0) & (xb.sum(1) > 0)
            agree = float((xa[both].argmax(1) == xb[both].argmax(1)).mean()) if both.sum() >= 20 else None
            copy = agree is not None and agree >= COPY_AGREE
            if copy:
                copies += 1
                if rng.random() > COPY_KEEP:
                    continue
            # hard negatives: same song, away from both windows, dissimilar accompaniment, vocally active
            ia = min(int(a*CH_FPS), len(S)-1)
            row = S[ia]
            med = np.median(row)
            cand = [t/CH_FPS for t in range(0, len(S)) if abs(t/CH_FPS-a) >= WIN and abs(t/CH_FPS-b) >= WIN
                    and row[t] < med and vocal_ok(t/CH_FPS)]
            negs = [float(x) for x in rng.choice(cand, size=min(2, len(cand)), replace=False)] if cand else []
            groups.append(dict(a=a, b=b, negatives=negs, stripe_z=st["z"], stripe_len=st["length"], agree=agree, copy=copy))
    return dict(id=sid, stripes=len(found), copies_seen=copies, windows=groups, seconds=seconds,
                arrays={t: pc_window(midi, conf, t) for g in groups for t in [g["a"], g["b"], *g["negatives"]]})


def main():
    global Z_MIN
    p = argparse.ArgumentParser()
    p.add_argument("--train-stems", default="data/fma_train_20261209/stems")
    p.add_argument("--train-tracks", default="data/fma_train_20261209/pitch_tracks/crepe")
    p.add_argument("--val-manifest", default="data/fma_eval_20261121/manifest.json")
    p.add_argument("--val-stems", default="data/fma_stems_20261121")
    p.add_argument("--val-tracks", default="results/full/window_eval/pitch_tracks/crepe")
    p.add_argument("--selection", default="results/fma_train_20261209/selection.json")
    p.add_argument("--out", default="data/fma_train_20261209/repeats")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--listen", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--z-min", type=float, default=Z_MIN, help="Stripe specificity threshold")
    args = p.parse_args()
    Z_MIN = args.z_min
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    train_ids = {t["track_id"] for t in json.load(open(args.selection))["tracks"]}
    for tid in sorted(train_ids):
        v, a, t = Path(args.train_stems)/f"{tid:06d}_vocals.flac", Path(args.train_stems)/f"{tid:06d}_accompaniment.flac", Path(args.train_tracks)/f"{tid:06d}_vocals.npz"
        if v.exists() and a.exists() and t.exists():
            jobs.append(("train", (f"fma_{tid}", str(v), str(a), str(t), args.seed+tid, args.z_min)))
    for s in json.load(open(args.val_manifest))["songs"]:
        if s["split"] != "validation":
            continue
        tid = s["track_id"]
        v, a, t = Path(args.val_stems)/f"{tid:06d}_vocals.flac", Path(args.val_stems)/f"{tid:06d}_accompaniment.flac", Path(args.val_tracks)/f"{tid:06d}_vocals.npz"
        if v.exists() and a.exists() and t.exists():
            jobs.append(("validation", (f"fma_{tid}", str(v), str(a), str(t), args.seed+tid, args.z_min)))
    print(f"{sum(j[0] == 'train' for j in jobs)} train songs, {sum(j[0] == 'validation' for j in jobs)} validation songs", flush=True)
    pcs, valids, index = [], [], {}
    examples = {"train": [], "validation": []}
    songs_info = []

    def add(sid, t, arr):
        key = (sid, round(t, 2))
        if key not in index:
            index[key] = len(pcs)
            pcs.append(arr[0])
            valids.append(arr[1])
        return index[key]
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        for (split, job), res in zip(jobs, pool.map(song, [j[1] for j in jobs])):
            songs_info.append(dict(split=split, **{k: v for k, v in res.items() if k not in ("arrays", "windows")},
                                   windows=len(res.get("windows", []))))
            for g in res.get("windows", []):
                arr = res["arrays"]
                examples[split].append(dict(song=res["id"], a=add(res["id"], g["a"], arr[g["a"]]), pos=[add(res["id"], g["b"], arr[g["b"]])],
                                            neg=[add(res["id"], t, arr[t]) for t in g["negatives"]], ta=g["a"], tb=g["b"],
                                            negatives_t=g["negatives"], stripe_z=g["stripe_z"], agree=g["agree"], copy=g["copy"]))
    np.save(out/"pc.npy", np.stack(pcs).astype(np.float16))
    np.save(out/"valid.npy", np.stack(valids))
    summary = {}
    for split in examples:
        ex = examples[split]
        si = [s for s in songs_info if s["split"] == split]
        ag = [e["agree"] for e in ex if e["agree"] is not None]
        summary[split] = dict(songs=len(si), songs_with_pairs=len({e["song"] for e in ex}), pairs=len(ex),
                              with_hard_negative=sum(bool(e["neg"]) for e in ex), copies_kept=sum(e["copy"] for e in ex),
                              copies_seen=sum(s.get("copies_seen", 0) for s in si),
                              agree_median=float(np.median(ag)) if ag else None,
                              agree_quartiles=[float(x) for x in np.percentile(ag, [25, 75])] if ag else None)
    (out/"examples.json").write_text(json.dumps(dict(constants=dict(stack=STACK, min_lag=MIN_LAG, min_len=MIN_LEN, q=Q, z_min=Z_MIN, step=STEP,
                                                                     copy_agree=COPY_AGREE, copy_keep=COPY_KEEP, confidence=CONF),
                                                      summary=summary, songs=songs_info, examples=examples), indent=1, default=float)+"\n")
    print(json.dumps(summary, indent=1), flush=True)
    # listening sheet: random train pairs, vocal clips A | 1 s silence | B
    rng = np.random.default_rng(args.seed)
    ex = examples["train"]
    pick = [ex[i] for i in rng.choice(len(ex), size=min(args.listen, len(ex)), replace=False)] if ex else []
    ld = Path("results/fma_train_20261209/listen")
    ld.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, e in enumerate(pick, 1):
        tid = int(e["song"].removeprefix("fma_"))
        v = sf.read(Path(args.train_stems)/f"{tid:06d}_vocals.flac", dtype="float32")[0]
        a, b = int(e["ta"]*SR), int(e["tb"]*SR)
        clip = np.concatenate([v[a:a+int(WIN*SR)], np.zeros(SR, np.float32), v[b:b+int(WIN*SR)]])
        name = f"{k:02d}_fma{tid}_{e['ta']:.0f}s_{e['tb']:.0f}s.flac"
        sf.write(ld/name, clip, SR, subtype="PCM_16")
        rows.append(dict(clip=str(ld/name), track_id=tid, ta=e["ta"], tb=e["tb"], stripe_z=round(e["stripe_z"], 2),
                         pitch_class_agreement=e["agree"], same_melody="", note=""))
    import csv
    with open(ld/"sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["clip", "track_id", "ta", "tb", "stripe_z", "pitch_class_agreement", "same_melody", "note"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} and {len(rows)} listening clips in {ld}")


if __name__ == "__main__":
    main()
