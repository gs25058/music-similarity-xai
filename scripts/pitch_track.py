"""Monophonic pitch tracking of separated vocal stems (run in .venv-pitch: PESTO, torchcrepe).

basic-pitch is a polyphonic transcriber; a separated vocal is monophonic, so a monophonic f0
tracker may serve the melody encoder better. For each stem this writes <out>/<tracker>/<stem>.npz
with times (s, 20 Hz grid), midi (float, NaN where no estimate) and confidence (0-1):
PESTO's confidence or CREPE's periodicity. Voicing thresholds are chosen later on FMA validation.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

FPS = 20


def to_grid(times, hz, conf, duration):
    grid = np.arange(int(duration*FPS))/FPS
    midi = 69+12*np.log2(np.clip(hz, 1e-3, None)/440.)
    midi[(hz <= 0) | ~np.isfinite(hz)] = np.nan
    idx = np.clip(np.searchsorted(times, grid), 0, len(times)-1)
    return grid, midi[idx].astype(np.float32), conf[idx].astype(np.float32)


def track_pesto(x, sr, device):
    import pesto
    t, f0, conf, _ = pesto.predict(torch.tensor(x)[None], sr, step_size=1000/FPS, convert_to_freq=True)
    return t.cpu().numpy().ravel()/1000., f0.cpu().numpy().ravel(), conf.cpu().numpy().ravel()


def track_crepe(x, sr, device):
    import torchaudio
    import torchcrepe
    y = torchaudio.functional.resample(torch.tensor(x)[None], sr, 16000)
    f0, periodicity = torchcrepe.predict(y, 16000, hop_length=16000//FPS, fmin=65., fmax=1047., model="full",
                                         return_periodicity=True, batch_size=1024, device=device)
    f0, periodicity = f0[0].cpu().numpy(), periodicity[0].cpu().numpy()
    return np.arange(len(f0))/FPS, f0, periodicity


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--trackers", nargs="+", default=["pesto", "crepe"])
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fns = dict(pesto=track_pesto, crepe=track_crepe)
    for name in args.trackers:
        out = Path(args.out)/name
        out.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        for i, path in enumerate(args.inputs, 1):
            target = out/(Path(path).stem+".npz")
            if target.exists():
                continue
            x, sr = sf.read(path, dtype="float32")
            with torch.no_grad():
                t, hz, conf = fns[name](x, sr, device)
            grid, midi, c = to_grid(t, hz, conf, len(x)/sr)
            np.savez_compressed(target, times=grid, midi=midi, confidence=c)
            if i % 100 == 0:
                print(f"{name} {i}/{len(args.inputs)} {time.perf_counter()-started:.0f}s", flush=True)
        import importlib.metadata as md
        (out/"tracker.json").write_text(json.dumps(dict(
            tracker=name, version=md.version("pesto-pitch" if name == "pesto" else "torchcrepe"),
            settings=dict(step_s=1/FPS) if name == "pesto" else dict(model="full", sr=16000, hop=16000//FPS, fmin=65, fmax=1047),
            confidence="pesto confidence" if name == "pesto" else "crepe periodicity"), indent=1)+"\n")


if __name__ == "__main__":
    sys.exit(main())
