"""Layer-wise probe of frozen MERT-95M: which hidden layer suits each factor?

1. extract: for a kind-stratified subset of train/validation pairs, store every
   hidden layer (embedding output + 12 blocks) as one fp16 memmap per layer,
   on the same 20 Hz grid and windows as training. Labels and validity come
   from the training label cache (same keys), so no audio is re-labelled.
2. probe: for each layer, train the unchanged FactorModel (same losses) on
   that layer alone and report, per factor, validation prediction loss, pair
   AUC, and for pitch the transpose-vs-hard_negative AUC.
Results guide which layers a learned per-factor layer mix should use; they are
not test-set results.
"""
import argparse
import collections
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

from src.features import FACTORS, FPS
from src.model import OUTPUTS, FactorModel, masked_prediction_loss, pair_loss
from src.train import alignment_specs, read_training_window, window_key

LAYERS = 13
FRAMES = 200  # 10 s at 20 Hz


def feature_key(item, start):
    key = window_key(item, start)
    stat = Path(item["audio"]).stat()
    return key, hashlib.sha256(repr((key, stat.st_size, stat.st_mtime_ns)).encode()).hexdigest()


def select_pairs(manifest, per_kind, seed):
    rng = random.Random(seed)
    chosen = {}
    for split, n in (("train", per_kind[0]), ("validation", per_kind[1])):
        by = collections.defaultdict(list)
        for p in manifest["pairs"]:
            if p["split"] == split:
                by[p["kind"]].append(p)
        chosen[split] = [p for kind in sorted(by) for p in rng.sample(by[kind], min(n, len(by[kind])))]
    return chosen


def extract(args):
    from src.backends import MertEncoder
    manifest = json.loads(Path(args.manifest).read_text())
    chosen = select_pairs(manifest, (args.train_per_kind, args.val_per_kind), args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    label_cache = Path(args.label_cache)
    windows, index, examples = [], {}, {}
    for split, pairs in chosen.items():
        examples[split] = []
        for p in pairs:
            for spec in alignment_specs(p):
                ids = []
                for side, item in ((0, p["a"]), (1, p["b"])):
                    key, fk = feature_key(item, spec[side])
                    if fk not in index:
                        index[fk] = len(windows)
                        windows.append(dict(audio=item["audio"], start=spec[side], feature_key=fk))
                    ids.append(index[fk])
                examples[split].append(dict(a=ids[0], b=ids[1], kind=p["kind"],
                                            targets=[p["targets"].get(f) for f in FACTORS]))
    print(f"{len(windows)} windows, train {len(examples['train'])}, val {len(examples['validation'])} examples", flush=True)
    maps = [np.lib.format.open_memmap(out/f"layer{l:02d}.npy", mode="w+", dtype=np.float16, shape=(len(windows), FRAMES, 768))
            for l in range(LAYERS)]
    valid = np.zeros((len(windows), FRAMES), bool)
    labels = {}
    encoder = MertEncoder("95", "cuda")
    encoder.eval()
    check, started = [], time.perf_counter()
    for i, w in enumerate(windows):
        stored = torch.load(label_cache/(w["feature_key"]+".labels.pt"), weights_only=True)
        n = int(stored["frames"])
        if n != FRAMES:
            raise ValueError(f"Expected {FRAMES} frames, got {n}")
        valid[i] = stored["valid"].numpy()
        for k, v in stored["labels"].items():
            if k not in labels:
                labels[k] = np.zeros((len(windows),)+tuple(v.shape), v.numpy().dtype)
            labels[k][i] = v.numpy()
        chunk = read_training_window(dict(audio=w["audio"]), w["start"])
        with torch.no_grad():
            hs = encoder.hidden_states(chunk.samples[:chunk.valid_samples])
            valid_frames = max(1, int(np.ceil(chunk.valid_samples/24000*FPS)))
            for l, h in enumerate(hs):
                h = F.interpolate(h.transpose(1, 2), size=valid_frames, mode="linear", align_corners=False).transpose(1, 2)[0]
                x = np.zeros((FRAMES, 768), np.float16)
                x[:valid_frames] = h.cpu().numpy().astype(np.float16)
                maps[l][i] = x
        if i < 20:  # last layer must match the frozen training cache
            cached = torch.load(Path(args.label_cache)/(w["feature_key"]+".pt"), weights_only=True).numpy()
            check.append(float(np.abs(cached-maps[LAYERS-1][i].astype(np.float32)).max()))
        if (i+1) % 500 == 0:
            print(f"{i+1}/{len(windows)} {time.perf_counter()-started:.0f}s", flush=True)
    for m in maps:
        m.flush()
    np.save(out/"valid.npy", valid)
    np.savez(out/"labels.npz", **labels)
    (out/"examples.json").write_text(json.dumps(dict(
        windows=windows, examples=examples, seed=args.seed, manifest=args.manifest,
        per_kind=[args.train_per_kind, args.val_per_kind],
        last_layer_vs_training_cache_max_abs_diff=max(check) if check else None))+"\n")
    print(json.dumps(dict(windows=len(windows), last_layer_check=max(check) if check else None,
                          seconds=round(time.perf_counter()-started))), flush=True)


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg).sum()+.5*(pos == neg).sum())/(pos.size*neg.size))


def probe_layer(layer, data, args, device):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    x = torch.from_numpy(np.load(Path(args.out)/f"layer{layer:02d}.npy")).to(device)
    valid, labels, ex = data["valid"], data["labels"], data["examples"]
    model = FactorModel(768).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    def batches(rows, shuffle):
        rows = list(rows)
        if shuffle:
            random.shuffle(rows)
        for o in range(0, len(rows), args.batch_size):
            yield rows[o:o+args.batch_size]

    def run(rows, train):
        model.train(train)
        totals, n = collections.Counter(), 0
        cos = {f: [] for f in FACTORS}
        for batch in batches(rows, train):
            ids = torch.tensor([[r["a"], r["b"]] for r in batch], device=device)
            with torch.set_grad_enabled(train):
                outs, pred = [], 0
                for side in (0, 1):
                    w = ids[:, side]
                    o = model(x[w].float(), valid[w])
                    lab = {k: v[w] for k, v in labels.items()}
                    pred = pred+masked_prediction_loss(o, lab, valid[w])/2
                    outs.append(o)
                t = torch.tensor([[v or 0 for v in r["targets"]] for r in batch], device=device).float()
                m = torch.tensor([[v is not None for v in r["targets"]] for r in batch], device=device)
                pl = pair_loss(outs[0], outs[1], t, m)
                loss = pred+pl
                if train:
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                    opt.step()
            totals["loss"] += float(loss)*len(batch)
            totals["pred"] += float(pred)*len(batch)
            totals["pair"] += float(pl)*len(batch)
            n += len(batch)
            if not train:
                for f in FACTORS:
                    cos[f].extend((outs[0][f]["embedding"]*outs[1][f]["embedding"]).sum(-1).tolist())
        return {k: v/n for k, v in totals.items()}, cos

    def task_losses(rows):
        """Validation prediction loss per factor (its own tasks only), over unique windows."""
        model.eval()
        ids = sorted({r[s] for r in rows for s in ("a", "b")})
        sums = collections.defaultdict(list)
        with torch.no_grad():
            for o in range(0, len(ids), 64):
                w = torch.tensor(ids[o:o+64], device=device)
                out = model(x[w].float(), valid[w])
                lab = {k: v[w] for k, v in labels.items()}
                for f in FACTORS:
                    sums[f].append(float(masked_prediction_loss({f: out[f]}, lab, valid[w])))
        return {f: float(np.mean(v)) for f, v in sums.items()}

    best, history = None, []
    for epoch in range(args.epochs):
        tr, _ = run(ex["train"], True)
        va, cos = run(ex["validation"], False)
        row = dict(epoch=epoch+1, train=tr, validation=va)
        history.append(row)
        if best is None or va["loss"] < best["validation"]["loss"]:
            rows = ex["validation"]
            factors = {}
            for i, f in enumerate(FACTORS):
                pos = [c for c, r in zip(cos[f], rows) if r["targets"][i] == 1]
                neg = [c for c, r in zip(cos[f], rows) if r["targets"][i] == 0]
                factors[f] = dict(pair_auc=auc(pos, neg), positives=len(pos), negatives=len(neg))
            i = FACTORS.index("pitch_intervals")
            tp = [c for c, r in zip(cos["pitch_intervals"], rows) if r["kind"] == "transpose" and r["targets"][i] == 1]
            hn = [c for c, r in zip(cos["pitch_intervals"], rows) if r["kind"] == "hard_negative"]
            factors["pitch_intervals"]["transpose_vs_hard_negative_auc"] = auc(tp, hn)
            for f, v in task_losses(rows).items():
                factors[f]["prediction_loss"] = v
            best = dict(row, factors=factors)
    return dict(layer=layer, best=best, history=history)


def probe(args):
    device = "cuda"
    out = Path(args.out)
    meta = json.loads((out/"examples.json").read_text())
    data = dict(valid=torch.from_numpy(np.load(out/"valid.npy")).to(device),
                labels={k: torch.from_numpy(v).to(device) for k, v in np.load(out/"labels.npz").items()},
                examples=meta["examples"])
    results = []
    for layer in (args.layers or range(LAYERS)):
        started = time.perf_counter()
        r = probe_layer(layer, data, args, device)
        r["seconds"] = round(time.perf_counter()-started, 1)
        results.append(r)
        f = r["best"]["factors"]
        print(json.dumps(dict(layer=layer, epoch=r["best"]["epoch"], val_loss=round(r["best"]["validation"]["loss"], 4),
                              **{k: dict(auc=None if v["pair_auc"] is None else round(v["pair_auc"], 3),
                                         pred=round(v["prediction_loss"], 3)) for k, v in f.items()},
                              tp_vs_hn=f["pitch_intervals"]["transpose_vs_hard_negative_auc"], seconds=r["seconds"])), flush=True)
    (out/"probe_results.json").write_text(json.dumps(dict(
        status="layer_probe_validation_subset_not_test", epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        seed=args.seed, results=results), indent=1)+"\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["extract", "probe"])
    p.add_argument("--manifest", default="data/pop909_v2_subset300_20261121/manifest.json")
    p.add_argument("--label-cache", default="checkpoints/full/feature_cache_95b220b46c07b4de")
    p.add_argument("--out", default="checkpoints/layer_probe_20261124")
    p.add_argument("--train-per-kind", type=int, default=250)
    p.add_argument("--val-per-kind", type=int, default=80)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--layers", type=int, nargs="*")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(4)
    (extract if args.command == "extract" else probe)(args)


if __name__ == "__main__":
    main()
