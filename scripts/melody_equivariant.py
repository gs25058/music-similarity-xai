"""Stage 3 of the melody plan: equivariant pitch-class encoder trained with InfoNCE.

dump:  run a trained FactorModel (frozen) over every train/validation window from the training
       cache and store the folded pitch-class posterior (T, 12) of its melody-pitch head.
train: train EquivariantMelodyEncoder. Each anchor A is contrasted against one positive B
       (pitch target 1: transposed / tempo / instrument / disguised copies of the same crop) and
       its hard negatives (pitch target 0: same accompaniment or same progression, different
       melody), plus every other candidate in the batch. Similarity is the best of 12 cyclic
       shifts, so transposition invariance is structural, not learned. The checkpoint with the
       best validation pitch AUC is kept. Validation numbers only; test goes through evaluate.
"""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.nn import functional as F

from src.melody_encoder import EquivariantMelodyEncoder, fold_pitch_classes, shift_similarity
from src.model import FactorModel
from src.train import alignment_specs, window_key

FRAMES = 200


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg).sum()+.5*(pos == neg).sum())/(pos.size*neg.size))


def plain(obj):
    """JSON-only metadata, so the checkpoint loads with torch.load(weights_only=True)."""
    return json.loads(json.dumps(obj, default=float))


def feature_key(item, start):
    key = window_key(item, start)
    stat = Path(item["audio"]).stat()
    return hashlib.sha256(repr((key, stat.st_size, stat.st_mtime_ns)).encode()).hexdigest()


def dump(args):
    m = json.loads(Path(args.manifest).read_text())
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = FactorModel(**ck["config"]).to("cuda").eval()
    model.load_state_dict(ck["state_dict"])
    cache, out = Path(args.cache), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keys, index, examples = [], {}, collections.defaultdict(list)
    for pair in m["pairs"]:
        if pair["split"] not in ("train", "validation") or pair["targets"].get("pitch_intervals") is None:
            continue
        for spec in alignment_specs(pair):
            ids = []
            for side, item in ((0, pair["a"]), (1, pair["b"])):
                fk = feature_key(item, spec[side])
                if fk not in index:
                    index[fk] = len(keys)
                    keys.append(fk)
                ids.append(index[fk])
            examples[pair["split"]].append(dict(a=ids[0], b=ids[1], anchor=pair["a"]["audio"], kind=pair["kind"],
                                                target=pair["targets"]["pitch_intervals"]))
    print(f"{len(keys)} windows; " + ", ".join(f"{k} {len(v)} examples" for k, v in examples.items()), flush=True)
    suffix = ".L"+"-".join(map(str, model.mix_layers))+".pt" if model.mix_layers else None

    def load(fk):
        x = torch.load(cache/(fk+".pt"), weights_only=True)
        lab = torch.load(cache/(fk+".labels.pt"), weights_only=True)
        mix = torch.load(cache/(fk+suffix), weights_only=True) if suffix else None
        return x, mix, lab["valid"]

    pc = np.zeros((len(keys), FRAMES, 12), np.float16)
    valid = np.zeros((len(keys), FRAMES), bool)
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for o in range(0, len(keys), 64):
            batch = list(pool.map(load, keys[o:o+64]))
            x = torch.stack([b[0] for b in batch]).cuda().float()
            v = torch.stack([b[2] for b in batch]).cuda()
            mix = torch.stack([b[1] for b in batch]).cuda().float() if suffix else None
            with torch.no_grad():
                logits = model(x, v, mix)["pitch_intervals"]["predictions"]["melody_pitch"]
                p = fold_pitch_classes(torch.softmax(logits, -1))*v[..., None]
            pc[o:o+len(batch)] = p.cpu().numpy().astype(np.float16)
            valid[o:o+len(batch)] = v.cpu().numpy()
            if (o//64) % 100 == 0:
                print(f"{o+len(batch)}/{len(keys)} {time.perf_counter()-started:.0f}s", flush=True)
    np.save(out/"pc.npy", pc)
    np.save(out/"valid.npy", valid)
    (out/"examples.json").write_text(json.dumps(dict(source_checkpoint=args.checkpoint, examples=examples))+"\n")


def spans(n, frames, fraction, max_len, gen, device):
    """Boolean (n, frames) mask of random contiguous spans covering about ``fraction`` of the frames."""
    mask = torch.zeros(n, frames, dtype=torch.bool, device=device)
    if fraction <= 0:
        return mask
    count = max(1, int(fraction*frames/(max_len/2)))
    starts = torch.randint(0, frames, (n, count), generator=gen, device=device)
    lengths = torch.randint(1, max_len+1, (n, count), generator=gen, device=device)
    t = torch.arange(frames, device=device)[None, None]
    return ((t >= starts[..., None]) & (t < (starts+lengths)[..., None])).any(1)


def transcription_noise(x, valid, pool, gen, args):
    """Corrupt (n, T, 12) pitch-class posteriors the way automatic transcription does.

    one-hot sharpening (basic-pitch-like input), missed voicing, false voicing, wrong notes
    (+-1 semitone, a fourth or a fifth) and leakage of another window's posterior (accompaniment).
    """
    n, frames, _ = x.shape
    dev = x.device
    voiced = x.sum(-1, keepdim=True)
    hard = torch.rand(n, 1, 1, generator=gen, device=dev) < args.noise_onehot
    onehot = torch.nn.functional.one_hot(x.argmax(-1), 12).float()*(voiced > .5)
    x = torch.where(hard, onehot, x)
    drop = spans(n, frames, args.noise_drop, 10, gen, dev)
    x = x.masked_fill(drop[..., None], 0)
    shift_choices = torch.tensor([1, 11, 5, 7], device=dev)
    wrong = spans(n, frames, args.noise_wrong, 6, gen, dev)
    shift = shift_choices[torch.randint(0, 4, (n, frames), generator=gen, device=dev)]
    idx = (torch.arange(12, device=dev)[None, None]-shift[..., None]) % 12
    x = torch.where(wrong[..., None], torch.gather(x, -1, idx), x)
    false = spans(n, frames, args.noise_false, 6, gen, dev) & (x.sum(-1) < .5)
    fake = torch.nn.functional.one_hot(torch.randint(0, 12, (n, frames), generator=gen, device=dev), 12).float()
    x = torch.where(false[..., None], fake, x)
    leak = (torch.rand(n, 1, 1, generator=gen, device=dev) < args.noise_leak_p)*torch.rand(n, 1, 1, generator=gen, device=dev)*args.noise_leak_max
    other = pool[torch.randint(0, len(pool), (n,), generator=gen, device=dev)].float()
    return ((1-leak)*x+leak*other)*valid[..., None]


def disguise(x, valid, gen, args):
    """Plagiarism-like edits of positive candidates on the pitch-class posterior (cf. src/plagiarism_ops.py).

    Note segments are runs of frames with the same top pitch class. pitch substitution: a fraction
    of segments moves by +-1 or +-2 semitones (neighbour tones; timing kept). rhythm variation: a
    fraction of segment boundaries moves by 1/4..3/4 of the neighbouring span (pitch order kept).
    """
    x = x.clone()
    n = x.shape[0]
    apply = torch.rand(n, generator=gen, device=x.device) < args.disguise_p
    strength = args.disguise_min+(args.disguise_max-args.disguise_min)*torch.rand(n, generator=gen, device=x.device)
    top = x.argmax(-1)
    voiced = x.sum(-1) > .5
    for i in torch.nonzero(apply).flatten().tolist():
        t = top[i].tolist()
        v = voiced[i].tolist()
        segs, start = [], None
        for f in range(len(t)+1):
            boundary = f == len(t) or not v[f] or (start is not None and t[f] != t[start])
            if start is not None and boundary:
                segs.append((start, f))
                start = None
            if f < len(t) and v[f] and start is None:
                start = f
        if len(segs) < 3:
            continue
        k = max(1, int(round(float(strength[i])*len(segs))))
        pick = torch.randperm(len(segs), generator=torch.Generator().manual_seed(int(torch.randint(0, 2**31, (1,), generator=gen, device=x.device))))
        for j in pick[:k].tolist():  # pitch substitution
            a, b = segs[j]
            step = [1, -1, 2, -2][j % 4]
            x[i, a:b] = torch.roll(x[i, a:b], step, -1)
        for j in pick[k:2*k].tolist():  # rhythm variation: move the start of segment j
            if 0 < j < len(segs)-1:
                (pa, pb), (a, b) = segs[j-1], segs[j]
                frac = [.25, .5, .75][j % 3]
                new = pa+max(1, int(frac*(b-pa)))
                if new < a:  # earlier: segment j takes frames from the previous one
                    x[i, new:a] = x[i, a]
                elif new > a and new < b:  # later: previous note is held longer
                    x[i, a:new] = x[i, pa]
    return x*valid[..., None]


def train(args):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    d = Path(args.out)
    meta = json.loads((d/"examples.json").read_text())
    pc = torch.from_numpy(np.load(d/"pc.npy")).cuda()
    valid = torch.from_numpy(np.load(d/"valid.npy")).cuda()
    groups = collections.defaultdict(lambda: dict(a=None, pos=[], neg=[]))
    for e in meta["examples"]["train"]:
        g = groups[e["anchor"]]
        g["a"] = e["a"]
        g["pos" if e["target"] == 1 else "neg"].append(e["b"])
    anchors = [g for g in groups.values() if g["pos"]]
    val = meta["examples"]["validation"]
    print(f"{len(anchors)} train anchors ({sum(bool(g['neg']) for g in anchors)} with hard negatives), {len(val)} val pairs", flush=True)
    vocal_val = []
    if args.vocal_dir:
        # repeated sections of real songs (scripts/mine_repeats.py): CREPE one-hot vocal windows
        vd = Path(args.vocal_dir)
        vmeta = json.loads((vd/"examples.json").read_text())
        off = len(pc)
        pc = torch.cat([pc, torch.from_numpy(np.load(vd/"pc.npy")).cuda().to(pc.dtype)])
        valid = torch.cat([valid, torch.from_numpy(np.load(vd/"valid.npy")).cuda()])
        vocal = [dict(a=e["a"]+off, pos=[x+off for x in e["pos"]], neg=[x+off for x in e["neg"]]) for e in vmeta["examples"]["train"]]
        reps = max(1, round(args.vocal_fraction*len(anchors)/(max(1, len(vocal))*(1-args.vocal_fraction))))
        anchors = anchors+vocal*reps
        vocal_val = [dict(a=e["a"]+off, b=b+off, target=t) for e in vmeta["examples"]["validation"]
                     for b, t in [(x, 1) for x in e["pos"]]+[(x, 0) for x in e["neg"]]]
        print(f"vocal repeats: {len(vocal)} train anchors x{reps}, {len(vocal_val)} validation pairs", flush=True)
    enc = EquivariantMelodyEncoder(args.channels, args.out_channels).cuda()
    if args.init:
        init = torch.load(args.init, map_location="cuda", weights_only=True)
        enc = EquivariantMelodyEncoder(**init["config"]).cuda()
        enc.load_state_dict(init["state_dict"])
    opt = torch.optim.AdamW(enc.parameters(), lr=args.lr, weight_decay=1e-4)

    gen = torch.Generator(device="cuda").manual_seed(args.seed)

    def encode(ids, noisy=False, positive=None):
        ids = torch.as_tensor(ids, device="cuda")
        x = pc[ids].float()
        if noisy and args.noise:
            x = transcription_noise(x, valid[ids], pc, gen, args)
        if positive is not None and args.disguise_p > 0:
            mask = torch.as_tensor(positive, device="cuda")
            x[mask] = disguise(x[mask], valid[ids][mask], gen, args)
        return enc(x, valid[ids])

    def validate(val=val):
        enc.eval()
        ids = sorted({e[s] for e in val for s in ("a", "b")})
        pos_of = {w: i for i, w in enumerate(ids)}
        with torch.no_grad():
            z = torch.cat([encode(ids[o:o+512]) for o in range(0, len(ids), 512)])
            za = z[[pos_of[e["a"]] for e in val]]
            zb = z[[pos_of[e["b"]] for e in val]]
            score = torch.stack([(za*torch.roll(zb, k, -1)).sum((1, 2)) for k in range(12)]).max(0).values.cpu().numpy()
        enc.train()
        return score

    def baseline():
        prof = pc.float().sum(1)
        prof = F.normalize(prof, dim=-1)
        a = prof[[e["a"] for e in val]]
        b = prof[[e["b"] for e in val]]
        return torch.stack([(a*torch.roll(b, k, -1)).sum(-1) for k in range(12)]).max(0).values.cpu().numpy()

    def metrics(score):
        t = np.array([e["target"] for e in val])
        kinds = np.array([e["kind"] for e in val])
        out = dict(pitch_auc=auc(score[t == 1], score[t == 0]),
                   transpose_vs_hard_negative_auc=auc(score[kinds == "transpose"], score[kinds == "hard_negative"]),
                   kind_mean={k: round(float(score[kinds == k].mean()), 3) for k in sorted(set(kinds))})
        if vocal_val:
            vs = validate(vocal_val)
            vt = np.array([e["target"] for e in vocal_val])
            out["vocal_repeat_auc"] = auc(vs[vt == 1], vs[vt == 0])
        return out

    def better(row, best, start):
        """Selection fixed in advance: with vocal repeats, the best FMA-validation repeat AUC among
        epochs whose POP909 validation AUC stays within 0.02 of the starting model; else pitch AUC."""
        if not vocal_val:
            return best is None or row["pitch_auc"] > best["pitch_auc"]
        if row["pitch_auc"] < start["pitch_auc"]-.02:
            return False
        return best is None or row["vocal_repeat_auc"] > best["vocal_repeat_auc"]

    base = metrics(baseline()) if not vocal_val else None
    start = metrics(validate())
    print(json.dumps(dict(baseline_profile_shiftmax=base, start=start)), flush=True)
    history, best = [], None
    for epoch in range(args.epochs):
        rng.shuffle(anchors)
        losses = []
        for o in range(0, len(anchors), args.batch_size):
            batch = anchors[o:o+args.batch_size]
            cand, labels = [], []
            for g in batch:
                labels.append(len(cand))
                cand.append(rng.choice(g["pos"]))
            for g in batch:
                cand.extend(rng.sample(g["neg"], min(args.hard_negatives, len(g["neg"]))))
            za = encode([g["a"] for g in batch], True)
            zc = encode(cand, True, positive=[k < len(batch) for k in range(len(cand))])
            sims, _ = shift_similarity(za, zc)
            loss = F.cross_entropy(sims/args.temperature, torch.as_tensor(labels, device="cuda"))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
        row = dict(epoch=epoch+1, train_loss=float(np.mean(losses)), **metrics(validate()))
        history.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "kind_mean"}), flush=True)
        if better(row, best, start):
            best = row
            torch.save(dict(config=enc.config, state_dict=enc.state_dict(), metadata=plain(dict(
                source_checkpoint=meta["source_checkpoint"], epoch=epoch+1, validation=row, baseline=base,
                init=args.init, vocal_dir=args.vocal_dir, vocal_fraction=args.vocal_fraction, start=start,
                temperature=args.temperature, hard_negatives=args.hard_negatives, batch_size=args.batch_size,
                lr=args.lr, seed=args.seed, noise=dict(enabled=args.noise, onehot=args.noise_onehot, drop=args.noise_drop,
                wrong=args.noise_wrong, false=args.noise_false, leak_p=args.noise_leak_p, leak_max=args.noise_leak_max),
                disguise=dict(p=args.disguise_p, strength=[args.disguise_min, args.disguise_max],
                              ops=["pitch_substitution_neighbour_1_2", "rhythm_variation_boundary_shift"]), input="folded melody-pitch posterior of the frozen source model"))),
                args.checkpoint_out)
    Path(args.checkpoint_out).with_suffix(".history.json").write_text(json.dumps(dict(
        status="validation_selection_not_test", baseline_profile_shiftmax=base, best=best, history=history), indent=1)+"\n")
    if best is None:
        print("no epoch met the selection rule; no checkpoint written", flush=True)
    else:
        print(json.dumps(dict(best_epoch=best["epoch"], best=best, baseline=base)), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["dump", "train"])
    p.add_argument("--manifest", default="data/pop909_v2_subset300_20261121/manifest.json")
    p.add_argument("--checkpoint", default="checkpoints/full/heads_mix.pt")
    p.add_argument("--cache", default="checkpoints/full/feature_cache_95b220b46c07b4de")
    p.add_argument("--out", default="checkpoints/melody_equivariant_20261201")
    p.add_argument("--checkpoint-out", default="checkpoints/full/melody_equivariant.pt")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--hard-negatives", type=int, default=2)
    p.add_argument("--temperature", type=float, default=.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--channels", type=int, default=32)
    p.add_argument("--out-channels", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init", default=None, help="Start from this encoder checkpoint")
    p.add_argument("--vocal-dir", default=None, help="Repeated-section vocal pairs from scripts/mine_repeats.py")
    p.add_argument("--vocal-fraction", type=float, default=.5, help="Share of vocal anchors per epoch")
    p.add_argument("--noise", action="store_true", help="Corrupt training inputs like automatic transcription does")
    p.add_argument("--disguise-p", type=float, default=0., help="Probability a positive candidate gets plagiarism-like edits")
    p.add_argument("--disguise-min", type=float, default=.2)
    p.add_argument("--disguise-max", type=float, default=.4)
    p.add_argument("--noise-onehot", type=float, default=.3, help="Probability an input is sharpened to one-hot")
    p.add_argument("--noise-drop", type=float, default=.15, help="Fraction of frames whose melody is dropped")
    p.add_argument("--noise-wrong", type=float, default=.15, help="Fraction of frames moved by +-1, 5 or 7 semitones")
    p.add_argument("--noise-false", type=float, default=.1, help="Fraction of unvoiced frames given a random note")
    p.add_argument("--noise-leak-p", type=float, default=.5, help="Probability of mixing in another window's posterior")
    p.add_argument("--noise-leak-max", type=float, default=.5, help="Maximum weight of that leakage")
    args = p.parse_args()
    torch.set_num_threads(4)
    (dump if args.command == "dump" else train)(args)


if __name__ == "__main__":
    main()
