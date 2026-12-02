"""Small-scale MERT v1-95M vs MERT2 (m-a-p/MERT-v2-30s) comparison for melody transcription.

Uses the layer-probe subset (scripts/layer_probe.py: 5,174 POP909 train/validation windows with
labels). extract: MERT2 hidden layers on the same windows, interpolated to the same 20 Hz grid,
one fp16 memmap per layer. probe: for each (backbone, layer) train the same melody-pitch head
(TemporalHead: melody_pitch + melody_onset, masked loss as in training) on the train windows and
report on validation windows: frame RPA / RCA / voicing, and the downstream melody pair AUC with
(a) pitch-class profile under the best of 12 shifts and (b) the frozen equivariant encoder.
Validation subset only; not a test result.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.nn import functional as F

FRAMES, FPS, SR = 200, 20, 24000  # same grid as src.features / src.train
MERT2_DIR = "models/mert2_30s"


def extract(args):
    from transformers import AutoModel
    probe = Path(args.probe_dir)
    meta = json.loads((probe/"examples.json").read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = AutoModel.from_pretrained(MERT2_DIR, trust_remote_code=True, local_files_only=True).cuda().eval()
    layers = args.layers
    maps = {l: np.lib.format.open_memmap(out/f"mert2_layer{l:02d}.npy", mode="w+", dtype=np.float16,
                                         shape=(len(meta["windows"]), FRAMES, model.config.hidden_size)) for l in layers}
    started = time.perf_counter()
    import soundfile as sf
    for i, w in enumerate(meta["windows"]):
        # Same window as src.train.read_training_window (10 s from round(start*SR)), read here so this step
        # runs in the separate .venv-mert2 (transformers 4.53 + torchaudio) without the project package.
        begin = round(w["start"]*SR)
        samples = sf.read(w["audio"], start=begin, stop=begin+FRAMES*SR//FPS, dtype="float32")[0]
        x = torch.tensor(samples, device="cuda")[None]
        valid_frames = max(1, int(np.ceil(len(samples)/SR*FPS)))
        with torch.no_grad():
            states = model(x, output_hidden_states=True, return_dict=True).hidden_states
            for l in layers:
                h = F.interpolate(states[l-1].transpose(1, 2), size=valid_frames, mode="linear", align_corners=False)
                row = np.zeros((FRAMES, model.config.hidden_size), np.float16)
                row[:valid_frames] = h[0].transpose(0, 1).cpu().numpy().astype(np.float16)
                maps[l][i] = row
        if (i+1) % 500 == 0:
            print(f"{i+1}/{len(meta['windows'])} {time.perf_counter()-started:.0f}s", flush=True)
    for m in maps.values():
        m.flush()
    (out/"mert2_info.json").write_text(json.dumps(dict(model="m-a-p/MERT-v2-30s", revision=args.revision, layers=layers,
                                                       hidden_states="one per Conformer block (1-based layer index)",
                                                       native_frame_rate=25, grid_fps=FPS))+"\n")


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg).sum()+.5*(pos == neg).sum())/(pos.size*neg.size))


def probe_one(x, data, args, encoder):
    torch.manual_seed(args.seed)
    valid, labels, train_ids, val_ids, val_ex = data["valid"], data["labels"], data["train_ids"], data["val_ids"], data["val_ex"]
    head = TemporalHead(x.shape[-1], {"melody_pitch": PITCH_BINS, "melody_onset": 1}).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)

    def predict(ids):
        out = []
        with torch.no_grad():
            for o in range(0, len(ids), 128):
                w = torch.as_tensor(ids[o:o+128], device="cuda")
                out.append(head(x[w].float(), valid[w])["predictions"]["melody_pitch"])
        return torch.cat(out)

    def loss_of(ids):
        losses = []
        with torch.no_grad():
            for o in range(0, len(ids), 128):
                w = torch.as_tensor(ids[o:o+128], device="cuda")
                o_ = {"pitch_intervals": head(x[w].float(), valid[w])}
                losses.append(float(masked_prediction_loss(o_, {k: v[w] for k, v in labels.items()}, valid[w])))
        return float(np.mean(losses))

    best = None
    for epoch in range(args.epochs):
        head.train()
        perm = rng.permutation(train_ids)
        for o in range(0, len(perm), args.batch_size):
            w = torch.as_tensor(perm[o:o+args.batch_size], device="cuda")
            out = {"pitch_intervals": head(x[w].float(), valid[w])}
            loss = masked_prediction_loss(out, {k: v[w] for k, v in labels.items()}, valid[w])
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        vl = loss_of(val_ids)
        if best is None or vl < best["val_loss"]:
            logits = predict(val_ids)
            best = dict(epoch=epoch+1, val_loss=vl, **frame_metrics(logits, val_ids, data),
                        **pair_metrics(logits, val_ids, data, encoder))
    return best


def frame_metrics(logits, ids, data):
    w = torch.as_tensor(ids, device="cuda")
    y, mask = data["labels"]["melody_pitch"][w].long(), data["labels"]["melody_pitch_mask"][w].bool() & data["valid"][w]
    pred = logits.argmax(-1)
    voiced, unvoiced = mask & (y < 84), mask & (y == 84)
    return dict(rpa=float((voiced & (pred == y)).sum()/voiced.sum()),
                rca=float((voiced & (pred < 84) & (pred % 12 == y % 12)).sum()/voiced.sum()),
                voicing_recall=float((voiced & (pred < 84)).sum()/voiced.sum()),
                voicing_false_alarm=float((unvoiced & (pred < 84)).sum()/unvoiced.sum().clamp_min(1)))


def pair_metrics(logits, ids, data, encoder):
    pos_of = {w: i for i, w in enumerate(ids)}
    pc = fold_pitch_classes(torch.softmax(logits, -1))*data["valid"][torch.as_tensor(ids, device="cuda")][..., None]
    with torch.no_grad():
        z = torch.cat([encoder(pc[o:o+256], data["valid"][torch.as_tensor(ids[o:o+256], device="cuda")]) for o in range(0, len(ids), 256)])
    prof = F.normalize(pc.sum(1), dim=-1)
    ex = data["val_ex"]
    a = torch.as_tensor([pos_of[e["a"]] for e in ex], device="cuda")
    b = torch.as_tensor([pos_of[e["b"]] for e in ex], device="cuda")
    t = np.array([e["targets"][FACTORS.index("pitch_intervals")] for e in ex])
    kinds = np.array([e["kind"] for e in ex])
    s_prof = torch.stack([(prof[a]*torch.roll(prof[b], k, -1)).sum(-1) for k in range(12)]).max(0).values.cpu().numpy()
    s_enc = torch.stack([(z[a]*torch.roll(z[b], k, -1)).sum((1, 2)) for k in range(12)]).max(0).values.cpu().numpy()
    out = {}
    for name, s in (("profile_shift", s_prof), ("equivariant", s_enc)):
        out[f"{name}_auc"] = auc(s[t == 1], s[t == 0])
        out[f"{name}_transpose_vs_hard_negative"] = auc(s[kinds == "transpose"], s[kinds == "hard_negative"])
    return out


def probe(args):
    global FACTORS, PITCH_BINS, EquivariantMelodyEncoder, fold_pitch_classes, TemporalHead, masked_prediction_loss
    from src.features import FACTORS, PITCH_BINS
    from src.melody_encoder import EquivariantMelodyEncoder, fold_pitch_classes
    from src.model import TemporalHead, masked_prediction_loss
    pdir, out = Path(args.probe_dir), Path(args.out)
    meta = json.loads((pdir/"examples.json").read_text())
    data = dict(valid=torch.from_numpy(np.load(pdir/"valid.npy")).cuda(),
                labels={k: torch.from_numpy(v).cuda() for k, v in np.load(pdir/"labels.npz").items()})
    data["train_ids"] = sorted({e[s] for e in meta["examples"]["train"] for s in ("a", "b")})
    data["val_ids"] = sorted({e[s] for e in meta["examples"]["validation"] for s in ("a", "b")})
    data["val_ex"] = [e for e in meta["examples"]["validation"] if e["targets"][FACTORS.index("pitch_intervals")] is not None]
    ck = torch.load(args.encoder, map_location="cuda", weights_only=True)
    encoder = EquivariantMelodyEncoder(**ck["config"]).cuda().eval()
    encoder.load_state_dict(ck["state_dict"])
    runs = [("mert_v1_95m", l, pdir/f"layer{l:02d}.npy") for l in args.v1_layers]
    runs += [("mert2_30s", l, out/f"mert2_layer{l:02d}.npy") for l in args.mert2_layers]
    results = []
    for backbone, layer, path in runs:
        started = time.perf_counter()
        x = torch.from_numpy(np.load(path)).cuda()
        r = dict(backbone=backbone, layer=layer, dim=x.shape[-1], **probe_one(x, data, args, encoder),
                 seconds=round(time.perf_counter()-started, 1))
        del x
        torch.cuda.empty_cache()
        results.append(r)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    (out/"mert2_probe_results.json").write_text(json.dumps(dict(
        status="validation_subset_small_scale_comparison", encoder=args.encoder, epochs=args.epochs, lr=args.lr,
        train_windows=len(data["train_ids"]), val_windows=len(data["val_ids"]), val_pairs=len(data["val_ex"]),
        results=results), indent=1)+"\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["extract", "probe"])
    p.add_argument("--probe-dir", default="checkpoints/layer_probe_20261124")
    p.add_argument("--out", default="checkpoints/mert2_probe_20261202")
    p.add_argument("--revision", default="0c0c8c6f6e04dcc39d96f94e0be9978a74848906")
    p.add_argument("--layers", type=int, nargs="+", default=list(range(2, 25, 2)))
    p.add_argument("--v1-layers", type=int, nargs="*", default=[2, 3, 4, 6, 8, 12])
    p.add_argument("--mert2-layers", type=int, nargs="*", default=list(range(2, 25, 2)))
    p.add_argument("--encoder", default="checkpoints/full/melody_equivariant.pt")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(4)
    (extract if args.command == "extract" else probe)(args)


if __name__ == "__main__":
    main()
