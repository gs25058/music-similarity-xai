"""Evaluation on SMP (re-performed real plagiarism / remake pairs with segment times on both sides).

Nothing is tuned here: the gated front-end (Demucs vocal activity -> CREPE@0.5 on the vocal stem,
else the melody head on the mixture), the frozen equivariant encoder, and the label-free
thresholds (q95/q99 of unrelated cross-song validation pairs, scripts/window_eval_gated.py) are
taken as they are.

Positives: each annotated segment pair, 10 s windows from the annotated start times (SMP gives
start times only). Negatives, one of each per positive (seeded):
  within_pair  the same original segment vs a comparison-song window >= 20 s from every
               annotated comparison segment of that song pair
  cross_pair   the original segment vs an annotated segment of a different song pair
Localization: for each annotated original segment, scan the comparison song (hop 2.5 s) and
count a hit when the best window starts within +-5 s of the annotation (hit@1, hit@3).
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import soundfile as sf
import torch

from window_eval import FRAMES, FPS, SR, WIN, activity, auc

STEMS = Path("data/smp_stems_20261202")
TRACKS = Path("results/full/smp/pitch_tracks")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/external/smp_dataset/smp_dataset.csv")
    p.add_argument("--manifest", default="data/smp_audio_20261202/manifest.json")
    p.add_argument("--checkpoint", default="checkpoints/full/heads_mix.pt")
    p.add_argument("--encoder", default="checkpoints/full/melody_equivariant.pt")
    p.add_argument("--gated-report", default="results/full/window_eval/gated_report.json")
    p.add_argument("--tracker", default="crepe")
    p.add_argument("--confidence", type=float, default=.5)
    p.add_argument("--gate", type=float, default=.5)
    p.add_argument("--hop", type=float, default=2.5)
    p.add_argument("--merit", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/full/smp/report.json")
    args = p.parse_args()
    from src.features import frame_features
    from src.melody_encoder import EquivariantMelodyEncoder, fold_pitch_classes
    from src.model import LearnedBackend
    videos = json.loads(Path(args.manifest).read_text())["videos"]
    audio = {v: e["audio"] for v, e in videos.items() if e["status"] == "ok"
             and (STEMS/f"{v}_vocals.flac").exists() and (TRACKS/"crepe"/f"{v}_vocals.npz").exists()}
    duration = {v: e["duration"] for v, e in videos.items() if e["status"] == "ok"}
    vid = lambda url: __import__("re").search(r"(?:v=|youtu\.be/)([\w-]{11})", url).group(1)
    segments, skipped = [], collections.Counter()
    for r in csv.DictReader(open(args.csv, encoding="utf-8")):
        a, b = vid(r["ori_link"]), vid(r["comp_link"])
        for ta, tb in zip(json.loads(r["ori_times"]), json.loads(r["comp_times"])):
            if a not in audio or b not in audio:
                skipped["audio_unavailable_or_not_separated"] += 1
                continue
            if ta+1 > duration[a] or tb+1 > duration[b]:
                skipped["time_beyond_audio"] += 1
                continue
            segments.append(dict(pair=int(r["pair_number"]), relation=r["relation"], acoustic_idx=int(r["acoustic_idx"]),
                                 a=a, b=b, ta=float(ta), tb=float(tb)))
    print(f"{len(segments)} annotated segment pairs usable; skipped {dict(skipped)}", flush=True)
    backend = LearnedBackend(args.checkpoint, "cuda")
    ck = torch.load(args.encoder, map_location="cpu", weights_only=True)
    enc = EquivariantMelodyEncoder(**ck["config"]).eval()
    enc.load_state_dict(ck["state_dict"])
    null = json.loads(Path(args.gated_report).read_text())["null_thresholds"]
    merit = None
    if args.merit:
        from src.backends import MeritBackend
        merit = MeritBackend("cuda")

    def read(path, t):
        n = sf.info(path).frames
        a = max(0, int(round(t*SR)))
        return sf.read(path, start=min(a, n), stop=min(a+int(WIN*SR), n), dtype="float32")[0]

    cache = {}

    def act(v, t):
        key = ("act", v, round(t, 2))
        if key not in cache:
            cache[key] = activity(read(STEMS/f"{v}_vocals.flac", t), read(STEMS/f"{v}_accompaniment.flac", t))
        return cache[key]

    def vocal_pc(v, t):
        key = ("voc", v, round(t, 2))
        if key not in cache:
            d = np.load(TRACKS/args.tracker/f"{v}_vocals.npz")
            a = int(round(t*FPS))
            midi, conf = d["midi"][a:a+FRAMES], d["confidence"][a:a+FRAMES]
            pc = np.zeros((FRAMES, 12), np.float32)
            idx = np.flatnonzero(np.isfinite(midi) & (conf >= args.confidence))
            pc[idx, np.round(midi[idx]).astype(int) % 12] = 1
            cache[key] = pc
        return cache[key]

    def mix_pc(v, t):
        key = ("mix", v, round(t, 2))
        if key not in cache:
            x = read(audio[v], t)
            valid_samples = len(x)
            x = np.pad(x, (0, int(WIN*SR)-len(x)))
            frames, valid, _ = frame_features(x, valid_samples)
            with torch.no_grad():
                h, layers = backend.encoder(x, valid_samples, len(frames), layers=backend.model.mix_layers)
                vt = torch.tensor(valid[None], device="cuda")
                logits = backend.model(h, vt, layers)["pitch_intervals"]["predictions"]["melody_pitch"]
                cache[key] = (fold_pitch_classes(torch.softmax(logits, -1))*vt[..., None])[0].cpu().numpy()
        return cache[key]

    def z(pc):
        with torch.no_grad():
            return enc(torch.tensor(pc)[None], torch.ones(1, FRAMES, dtype=torch.bool))[0].numpy()

    def sim(x, y):
        if x.sum() < 1 or y.sum() < 1:
            return None
        za, zb = z(x), z(y)
        return float(max((za*np.roll(zb, k, -1)).sum() for k in range(12)))

    def score(a, ta, b, tb):
        route = "vocal" if min(act(a, ta), act(b, tb)) >= args.gate else "mix"
        g = sim(vocal_pc(a, ta), vocal_pc(b, tb)) if route == "vocal" else sim(mix_pc(a, ta), mix_pc(b, tb))
        out = dict(route=route, gated=g, mix_only=sim(mix_pc(a, ta), mix_pc(b, tb)), vocal_only=sim(vocal_pc(a, ta), vocal_pc(b, tb)))
        if merit is not None:
            from src.audio import Window
            emb = []
            for v, t in ((a, ta), (b, tb)):
                x = read(audio[v], t)
                e, _ = merit.encode(Window(0, t, t+len(x)/SR, np.pad(x, (0, int(WIN*SR)-len(x))), len(x)))
                emb.append(e.get("melody"))
            out["merit"] = None if any(e is None for e in emb) else float(emb[0] @ emb[1]/np.linalg.norm(emb[0])/np.linalg.norm(emb[1]))
        return out

    rng = np.random.default_rng(args.seed)
    annotated_b = collections.defaultdict(list)
    for s in segments:
        annotated_b[(s["pair"], s["b"])].append(s["tb"])
    rows = []
    for i, s in enumerate(segments):
        rows.append(dict(s, kind="positive", target=1, **score(s["a"], s["ta"], s["b"], s["tb"])))
        far = [t for t in np.arange(0, duration[s["b"]]-WIN, args.hop) if all(abs(t-u) >= 20 for u in annotated_b[(s["pair"], s["b"])])]
        if far:
            t = float(rng.choice(far))
            rows.append(dict(s, kind="within_pair", target=0, tb=t, **score(s["a"], s["ta"], s["b"], t)))
        others = [o for o in segments if o["pair"] != s["pair"] and o["b"] not in (s["a"], s["b"]) and o["a"] not in (s["a"], s["b"])]
        if others:
            o = others[rng.integers(len(others))]
            rows.append(dict(s, kind="cross_pair", target=0, b=o["b"], tb=o["tb"], **score(s["a"], s["ta"], o["b"], o["tb"])))
        if (i+1) % 20 == 0:
            print(f"{i+1}/{len(segments)} segments scored", flush=True)

    # localization within the song pair
    loc = []
    for s in segments:
        cands = np.arange(0, max(duration[s["b"]]-WIN, 0)+1e-6, args.hop)
        sc = []
        for t in cands:
            r = score(s["a"], s["ta"], s["b"], float(t))
            sc.append(-1 if r["gated"] is None else r["gated"])
        order = np.argsort(sc)[::-1]
        hit = [abs(cands[k]-s["tb"]) <= 5 for k in order[:3]]
        loc.append(dict(pair=s["pair"], relation=s["relation"], hit1=bool(hit[0]), hit3=bool(any(hit)), candidates=len(cands),
                        chance1=float(min(1., 11/args.hop/len(cands)))))

    def metrics(sel, method):
        pos = [r[method] for r in sel if r["kind"] == "positive" and r[method] is not None]
        out = {}
        for neg_kind in ("within_pair", "cross_pair"):
            neg = [r[method] for r in sel if r["kind"] == neg_kind and r[method] is not None]
            out[f"auc_vs_{neg_kind}"] = auc(pos, neg)
        out["n_pos"] = len(pos)
        return out

    report = dict(status="smp_evaluation_only_frozen_method", segments=len(segments), skipped=dict(skipped),
                  method=dict(tracker=f"{args.tracker}@{args.confidence}", gate=args.gate, encoder=args.encoder,
                              thresholds=null, window_seconds=WIN, note="SMP gives start times only; 10 s windows from them"),
                  routes=dict(collections.Counter(r["route"] for r in rows)), results={})
    for rel in ("all", "plag", "remake"):
        sel = [r for r in rows if rel == "all" or r["relation"] == rel]
        e = {m: metrics(sel, m) for m in ("gated", "vocal_only", "mix_only")+(("merit",) if merit else ())}
        def hit(r, q):
            return r["gated"] is not None and r["route"] in null and r["gated"] >= null[r["route"]][q]
        for q in ("q95", "q99"):
            e[f"gated_{q}"] = {k: float(np.mean([hit(r, q) for r in sel if r["kind"] == k])) for k in ("positive", "within_pair", "cross_pair")}
        L = [l for l in loc if rel == "all" or l["relation"] == rel]
        e["localization"] = dict(n=len(L), hit1=float(np.mean([l["hit1"] for l in L])), hit3=float(np.mean([l["hit3"] for l in L])),
                                 chance_hit1=float(np.mean([l["chance1"] for l in L])))
        report["results"][rel] = e
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dict(report, rows=rows, localization=loc), indent=1, ensure_ascii=False, default=float)+"\n")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
