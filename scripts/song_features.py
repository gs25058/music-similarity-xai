"""Frame-level features of whole songs for song-pair matrices (20 Hz grid, 10 s chunks).

For each song: melody-head pitch-class posterior of the mixture (pc_mix), the last MERT layer
(mert_last, for the rhythm head), the CREPE pitch class of the separated vocal (pc_vocal, one-hot
at confidence >= 0.5), and vocal activity per 0.5 s frame (vocal RMS > 0.1 x accompaniment RMS).
Any window can then be cut from these arrays without re-running MERT.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import soundfile as sf
import torch

SR, FPS, CHUNK = 24000, 20, 10.


def half_second_activity(vocal, accompaniment, frame=SR//2):
    n = min(len(vocal), len(accompaniment))//frame
    v = np.sqrt(np.mean(vocal[:n*frame].reshape(n, frame)**2, 1))
    a = np.sqrt(np.mean(accompaniment[:n*frame].reshape(n, frame)**2, 1))+1e-8
    return (v > .1*a).astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--songs", required=True, help="JSON list of {id, mix, vocal, accompaniment, track}")
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoint", default="checkpoints/full/heads_mix.pt")
    p.add_argument("--confidence", type=float, default=.5)
    args = p.parse_args()
    from src.features import frame_features
    from src.melody_encoder import fold_pitch_classes
    from src.model import LearnedBackend
    backend = LearnedBackend(args.checkpoint, "cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    songs = json.loads(Path(args.songs).read_text())
    for k, s in enumerate(songs, 1):
        target = out/f"{s['id']}.npz"
        if target.exists():
            continue
        x = sf.read(s["mix"], dtype="float32")[0]
        frames_total = int(np.ceil(len(x)/SR*FPS))
        pc_mix = np.zeros((frames_total, 12), np.float16)
        last = np.zeros((frames_total, 768), np.float16)
        for c in range(0, len(x), int(CHUNK*SR)):
            seg = x[c:c+int(CHUNK*SR)]
            if len(seg) < 800:
                continue
            valid_samples = len(seg)
            seg = np.pad(seg, (0, int(CHUNK*SR)-len(seg)))
            fr, valid, _ = frame_features(seg, valid_samples)
            with torch.no_grad():
                h, layers = backend.encoder(seg, valid_samples, len(fr), layers=backend.model.mix_layers)
                vt = torch.tensor(valid[None], device="cuda")
                logits = backend.model(h, vt, layers)["pitch_intervals"]["predictions"]["melody_pitch"]
                pc = (fold_pitch_classes(torch.softmax(logits, -1))*vt[..., None])[0].cpu().numpy()
            a = c*FPS//SR
            n = min(int(valid.sum()), frames_total-a)
            pc_mix[a:a+n] = pc[:n]
            last[a:a+n] = h[0, :n].cpu().numpy()
        d = np.load(s["track"])
        midi, conf = d["midi"][:frames_total], d["confidence"][:frames_total]
        pc_vocal = np.zeros((frames_total, 12), np.uint8)
        idx = np.flatnonzero(np.isfinite(midi) & (conf >= args.confidence))
        pc_vocal[idx, np.round(midi[idx]).astype(int) % 12] = 1
        act = half_second_activity(sf.read(s["vocal"], dtype="float32")[0], sf.read(s["accompaniment"], dtype="float32")[0])
        np.savez_compressed(target, pc_mix=pc_mix, mert_last=last, pc_vocal=pc_vocal, act_half=act,
                            seconds=np.float32(len(x)/SR))
        print(f"{k}/{len(songs)} {s['id']} {len(x)/SR:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
