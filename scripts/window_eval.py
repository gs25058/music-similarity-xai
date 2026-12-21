"""Window-level melody evaluation with recalibrated thresholds and melody front-ends.

Full-song evaluation takes the maximum over all window pairs, which saturates on real songs.
Here every FMA pair is turned into explicitly aligned 10 s window pairs whose label is fixed by
construction:
  melody_borrow   A window t  <->  B window t / rate (X's vocal was time-stretched into Y)  -> 1
  hard_negative   A window t  <->  B window t (X's accompaniment kept, Y's vocal)            -> 0
  unrelated       A window t  <->  B window t                                                -> 0
  insertion       10 s windows centred on the truth intervals                                -> 1
  insertion_control  the same A window vs the window centred on Z's segment in B             -> 0
Only window pairs where the separated vocal is active on both sides are kept (melody undefined
otherwise). POP909 pairs are ~10 s clips: one window pair each.

Melody front-ends (all without new training):
  mix    the pair's audio -> melody head -> pitch-class posterior
  vocal  Demucs vocal stem -> melody head -> pitch-class posterior (FMA only)
  notes  basic-pitch melody line -> one-hot pitch classes (FMA: vocal stem; POP909: the mixture)
Methods: pitch-class profile under the best of 12 shifts, and equivariant encoders.
Thresholds: 95th percentile of validation negatives (5 % FPR), from POP909 validation and from
FMA validation, applied to the test splits.

extract (GPU): window list + posteriors.  score (CPU): any set of encoder checkpoints.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import soundfile as sf
import torch

SR, WIN, HOP, FPS = 24000, 10., 5., 20
FRAMES = int(WIN*FPS)
FMA_A_STEMS = Path("data/fma_stems_20261121")
FMA_B_STEMS = Path("data/fma_eval_b_stems_20261123")
FMA_A_NOTES = Path("data/fma_silver_notes_20261123")
FMA_B_NOTES = Path("data/fma_silver_notes_b_20261123")


def segment(path, start, seconds=WIN):
    n = sf.info(path).frames
    a = max(0, int(round(start*SR)))
    x = sf.read(path, start=min(a, n), stop=min(a+int(seconds*SR), n), dtype="float32")[0]
    return x


def activity(vocal, accompaniment, frame=SR//2):
    n = min(len(vocal), len(accompaniment))//frame
    if n == 0:
        return 0.
    v = np.sqrt(np.mean(vocal[:n*frame].reshape(n, frame)**2, 1))
    a = np.sqrt(np.mean(accompaniment[:n*frame].reshape(n, frame)**2, 1))+1e-8
    return float(np.mean(v > .1*a))


def fma_windows(manifest, split, per_pair):
    pairs = [p for p in manifest["pairs"] if p["split"] == split]
    insertion_a = {p["original_ids"][0]: p["truth"]["a"] for p in pairs if p["kind"] == "insertion"}
    out = []
    for p in pairs:
        tid = int(p["original_ids"][0].removeprefix("fma_"))
        bstem = Path(p["b"]["audio"]).stem
        side = dict(a=dict(mix=p["a"]["audio"], vocal=str(FMA_A_STEMS/f"{tid:06d}_vocals.flac"),
                           accompaniment=str(FMA_A_STEMS/f"{tid:06d}_accompaniment.flac"),
                           notes=str(FMA_A_NOTES/f"{tid:06d}_vocals.notes.json")),
                    b=dict(mix=p["b"]["audio"], vocal=str(FMA_B_STEMS/f"{bstem}_vocals.flac"),
                           accompaniment=str(FMA_B_STEMS/f"{bstem}_accompaniment.flac"),
                           notes=str(FMA_B_NOTES/f"{bstem}_vocals.notes.json")))
        da, db = sf.info(side["a"]["mix"]).duration, sf.info(side["b"]["mix"]).duration
        target = p["targets"].get("pitch_intervals")
        if p["kind"] in ("insertion", "insertion_control"):
            ta = insertion_a[p["original_ids"][0]] if p["kind"] == "insertion_control" else p["truth"]["a"]
            tb = p["truth"]["b"]
            starts = [(max(0., (ta["start"]+ta["end"])/2-WIN/2), max(0., (tb["start"]+tb["end"])/2-WIN/2))]
        else:
            scale = p["truth"].get("time_map_a_to_b", {}).get("scale", 1.) if p["kind"] == "melody_borrow" else 1.
            starts = [(t, t*scale) for t in np.arange(0, da-WIN, HOP) if t*scale+WIN <= db]
        kept = []
        for sa, sb in starts:
            act = [activity(segment(side[s]["vocal"], t), segment(side[s]["accompaniment"], t)) for s, t in (("a", sa), ("b", sb))]
            if min(act) >= .5:
                kept.append((float(sa), float(sb), act))
        if p["kind"] not in ("insertion", "insertion_control") and len(kept) > per_pair:
            kept = [kept[i] for i in np.linspace(0, len(kept)-1, per_pair).round().astype(int)]
        for sa, sb, act in kept:
            out.append(dict(dataset="fma", split=split, kind=p["kind"], target=target, pair=bstem,
                            a=dict(side["a"], start=sa), b=dict(side["b"], start=sb), vocal_activity=act))
    return out


def pop909_windows(manifest, split, per_kind, seed=0):
    pairs = [p for p in manifest["pairs"] if p["split"] == split]
    rng = np.random.default_rng(seed)  # same sampling as src.evaluate (pairs_per_kind, sample_seed)
    kept = []
    for kind in sorted({p["kind"] for p in pairs}):
        idx = [i for i, p in enumerate(pairs) if p["kind"] == kind]
        kept += sorted(rng.choice(idx, size=min(per_kind, len(idx)), replace=False).tolist())
    out = []
    for i in sorted(kept):
        p = pairs[i]
        if p["targets"].get("pitch_intervals") is None:
            continue
        out.append(dict(dataset="pop909", split=split, kind=p["kind"], target=p["targets"]["pitch_intervals"],
                        pair=Path(p["b"]["audio"]).stem,
                        a=dict(mix=p["a"]["audio"], start=0., notes_mix=None),
                        b=dict(mix=p["b"]["audio"], start=0., notes_mix=None)))
    return out


def extract(args):
    from src.features import frame_features
    from src.melody_encoder import fold_pitch_classes
    from src.model import LearnedBackend
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fma = json.loads(Path(args.fma_manifest).read_text())
    pop = json.loads(Path(args.pop909_manifest).read_text())
    windows = []
    for split in ("validation", "test"):
        windows += fma_windows(fma, split, args.per_pair)
        windows += pop909_windows(pop, split, args.per_kind)
    print(json.dumps(collections.Counter(f"{w['dataset']}/{w['split']}/{w['kind']}" for w in windows)), flush=True)
    backend = LearnedBackend(args.checkpoint, "cuda")
    posts, index = [], {}

    def posterior(path, start):
        key = f"{path}@{start:.3f}"
        if key in index:
            return index[key]
        x = segment(path, start)
        valid_samples = len(x)
        x = np.pad(x, (0, FRAMES*SR//FPS-len(x)))
        frames, valid, _ = frame_features(x, valid_samples)
        if valid_samples < 800 or np.max(np.abs(x)) < 1e-6:
            pc = np.zeros((FRAMES, 12), np.float32)
        else:
            with torch.no_grad():
                if backend.model.mix_layers:
                    h, layers = backend.encoder(x, valid_samples, len(frames), layers=backend.model.mix_layers)
                else:
                    h, layers = backend.encoder(x, valid_samples, len(frames)), None
                v = torch.tensor(valid[None], device="cuda")
                logits = backend.model(h, v, layers)["pitch_intervals"]["predictions"]["melody_pitch"]
                pc = (fold_pitch_classes(torch.softmax(logits, -1))*v[..., None])[0].cpu().numpy()
        index[key] = len(posts)
        posts.append(pc.astype(np.float16))
        return index[key]

    for i, w in enumerate(windows):
        for s in ("a", "b"):
            w[s]["post_mix"] = posterior(w[s]["mix"], w[s]["start"])
            if w["dataset"] == "fma":
                w[s]["post_vocal"] = posterior(w[s]["vocal"], w[s]["start"])
        if (i+1) % 200 == 0:
            print(f"{i+1}/{len(windows)} windows, {len(posts)} posteriors", flush=True)
    np.save(out/"posteriors.npy", np.stack(posts))
    (out/"windows.json").write_text(json.dumps(dict(source_checkpoint=args.checkpoint, windows=windows))+"\n")
    pop_audio = sorted({w[s]["mix"] for w in windows if w["dataset"] == "pop909" for s in ("a", "b")})
    (out/"pop909_audio.txt").write_text("\n".join(pop_audio)+"\n")
    print(f"done: {len(windows)} window pairs, {len(posts)} posteriors; {len(pop_audio)} POP909 clips to transcribe")


def notes_pc(path, start, duration=WIN):
    """basic-pitch melody line -> (FRAMES, 12) one-hot pitch classes (highest active note per frame)."""
    pc = np.zeros((FRAMES, 12), np.float32)
    if not path or not Path(path).exists():
        return None
    line = json.loads(Path(path).read_text())["melody_line"]
    pitch = np.full(FRAMES, -1)
    for n in sorted(line, key=lambda n: n["pitch"]):
        a, b = int(round((n["start"]-start)*FPS)), int(round((n["end"]-start)*FPS))
        if b > 0 and a < FRAMES:
            pitch[max(a, 0):min(b, FRAMES)] = n["pitch"]
    pc[pitch >= 0, pitch[pitch >= 0] % 12] = 1
    return pc


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg).sum()+.5*(pos == neg).sum())/(pos.size*neg.size))


def score(args):
    from src.melody_encoder import EquivariantMelodyEncoder
    d = Path(args.out)
    meta = json.loads((d/"windows.json").read_text())
    windows, posts = meta["windows"], np.load(d/"posteriors.npy").astype(np.float32)
    pop_notes = Path(args.pop909_notes)
    encoders = {}
    for path in args.encoders:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        enc = EquivariantMelodyEncoder(**ck["config"]).eval()
        enc.load_state_dict(ck["state_dict"])
        encoders[Path(path).stem] = enc

    def inputs(w, s, front):
        side = w[s]
        if front == "mix":
            return posts[side["post_mix"]]
        if front == "vocal":
            return posts[side["post_vocal"]] if "post_vocal" in side else None
        if front == "notes":
            if w["dataset"] == "fma":
                return notes_pc(side["notes"], side["start"])
            return notes_pc(str(pop_notes/(Path(side["mix"]).stem+".notes.json")), 0.)

    def profile(x):
        v = x.sum(0)
        return v/(np.linalg.norm(v)+1e-9)

    rows = []
    for w in windows:
        for front in ("mix", "vocal", "notes"):
            xa, xb = inputs(w, "a", front), inputs(w, "b", front)
            if xa is None or xb is None or xa.sum() < 1 or xb.sum() < 1:
                continue
            pa, pb = profile(xa), profile(xb)
            r = dict(dataset=w["dataset"], split=w["split"], kind=w["kind"], target=w["target"], front=front,
                     profile_shift=float(max(pa @ np.roll(pb, k) for k in range(12))))
            with torch.no_grad():
                for name, enc in encoders.items():
                    z = enc(torch.tensor(np.stack([xa, xb]))[:, :, :], torch.ones(2, FRAMES, dtype=torch.bool))
                    r[name] = float(max((z[0]*torch.roll(z[1], k, -1)).sum() for k in range(12)))
            rows.append(r)
    methods = ["profile_shift"]+list(encoders)
    report = collections.OrderedDict()
    for front in ("mix", "vocal", "notes"):
        for m in methods:
            sel = lambda ds, sp, kinds=None: [r for r in rows if r["front"] == front and r["dataset"] == ds and r["split"] == sp
                                              and (kinds is None or r["kind"] in kinds)]
            thresholds = {}
            for ds in ("pop909", "fma"):
                neg = [r[m] for r in sel(ds, "validation") if r["target"] == 0]
                thresholds[ds] = float(np.percentile(neg, 95)) if len(neg) >= 20 else None
            entry = dict(thresholds_from_validation_negatives_q95=thresholds)
            for ds in ("pop909", "fma"):
                test = sel(ds, "test")
                if not test:
                    continue
                pos = [r[m] for r in test if r["target"] == 1]
                neg = [r[m] for r in test if r["target"] == 0]
                e = dict(n_pos=len(pos), n_neg=len(neg), auc=auc(pos, neg),
                         kind_mean={k: round(float(np.mean([r[m] for r in test if r["kind"] == k])), 3)
                                    for k in sorted({r["kind"] for r in test})})
                for src, t in thresholds.items():
                    if t is not None:
                        e[f"at_{src}_threshold"] = dict(threshold=round(t, 4), tpr=float(np.mean(np.array(pos) >= t)) if pos else None,
                                                        fpr=float(np.mean(np.array(neg) >= t)) if neg else None)
                if ds == "fma":
                    ins = [r[m] for r in test if r["kind"] == "insertion"]
                    ctl = [r[m] for r in test if r["kind"] == "insertion_control"]
                    borrow = [r[m] for r in test if r["kind"] == "melody_borrow"]
                    hard = [r[m] for r in test if r["kind"] == "hard_negative"]
                    e["insertion_vs_control_auc"] = auc(ins, ctl)
                    e["borrow_vs_hard_negative_auc"] = auc(borrow, hard)
                entry[ds] = e
            report[f"{front}/{m}"] = entry
    result = dict(status="window_level_test_with_validation_thresholds", source_checkpoint=meta["source_checkpoint"],
                  encoders=args.encoders, counts=collections.Counter(f"{r['dataset']}/{r['split']}/{r['front']}" for r in rows),
                  report=report)
    Path(args.report).write_text(json.dumps(result, indent=1)+"\n")
    for k, v in report.items():
        line = [k]
        for ds in ("pop909", "fma"):
            if ds in v:
                e = v[ds]
                line.append(f"{ds} auc={e['auc']:.3f}" if e["auc"] is not None else f"{ds} auc=-")
                for src in ("pop909", "fma"):
                    t = e.get(f"at_{src}_threshold")
                    if t:
                        line.append(f"[{src}-thr {t['threshold']:.2f}: tpr {t['tpr']:.2f} fpr {t['fpr']:.2f}]")
                if ds == "fma":
                    line.append(f"borrow/hard {e['borrow_vs_hard_negative_auc']:.3f} ins/ctl {e['insertion_vs_control_auc'] or float('nan'):.3f}")
        print("  ".join(line))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["extract", "score"])
    p.add_argument("--fma-manifest", default="data/fma_eval_20261121/manifest.json")
    p.add_argument("--pop909-manifest", default="data/pop909_v2_subset300_20261121/manifest.json")
    p.add_argument("--checkpoint", default="checkpoints/full/heads_mix.pt")
    p.add_argument("--out", default="results/full/window_eval")
    p.add_argument("--per-pair", type=int, default=4)
    p.add_argument("--per-kind", type=int, default=100)
    p.add_argument("--pop909-notes", default="results/full/window_eval/pop909_notes")
    p.add_argument("--encoders", nargs="*", default=["checkpoints/full/melody_equivariant.pt"])
    p.add_argument("--report", default="results/full/window_eval/report.json")
    args = p.parse_args()
    torch.set_num_threads(4)
    (extract if args.command == "extract" else score)(args)


if __name__ == "__main__":
    main()
