"""Separate songs into 24 kHz mono vocal and accompaniment stems with Demucs."""

import argparse
import json
import os
import time
from pathlib import Path

import demucs
import numpy as np
import soundfile as sf
import torch
import torchaudio
from demucs.apply import apply_model
from demucs.audio import AudioFile
from demucs.pretrained import get_model

from src.utils import file_digest

SR = 24000


def vocal_activity(vocals, accompaniment, frame=SR // 2):
    """Fraction of 0.5 s frames where the vocal stem is within 20 dB of the accompaniment."""
    n = min(len(vocals), len(accompaniment)) // frame
    if n == 0:
        return 0.0
    v = np.sqrt(np.mean(vocals[: n * frame].reshape(n, frame) ** 2, 1))
    a = np.sqrt(np.mean(accompaniment[: n * frame].reshape(n, frame) ** 2, 1)) + 1e-8
    return float(np.mean(v > 0.1 * a))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", required=True, help="Directory of <track_id>.mp3")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="htdemucs")
    p.add_argument("--device", default="cuda")
    p.add_argument("--pattern", default="*.mp3", help="Glob inside --inputs (e.g. '*_melody_borrow.flac')")
    args = p.parse_args()
    torch.set_num_threads(4)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = get_model(args.model).to(args.device).eval()
    sources = list(model.sources)
    hub = Path(torch.hub.get_dir()) / "checkpoints"
    weights = sorted(str(p) for p in hub.glob("*.th"))
    info = dict(
        model=args.model,
        sources=sources,
        samplerate=model.samplerate,
        weights={Path(w).name: file_digest(w) for w in weights},
        demucs_version=demucs.__version__,
        torch=torch.__version__,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
    (out / "separator.json").write_text(json.dumps(info, indent=1) + "\n")
    for mp3 in sorted(p for p in Path(args.inputs).glob(args.pattern) if not p.stem.endswith("_resynth")):
        tid = mp3.stem
        meta_path = out / f"{tid}.json"
        if meta_path.exists():
            continue
        started = time.perf_counter()
        wav = AudioFile(mp3).read(streams=0, samplerate=model.samplerate, channels=model.audio_channels)
        ref = wav.mean(0)
        wav = (wav - ref.mean()) / (ref.std() + 1e-8)
        with torch.no_grad():
            stems = apply_model(
                model, wav[None].to(args.device), device=args.device, shifts=1, split=True, overlap=0.25, progress=False
            )[0].cpu()
        stems = stems * (ref.std() + 1e-8) + ref.mean()
        mono = {
            name: torchaudio.functional.resample(stems[i].mean(0), model.samplerate, SR).numpy()
            for i, name in enumerate(sources)
        }
        vocals = mono["vocals"]
        accompaniment = sum(mono[s] for s in sources if s != "vocals")
        for name, x in (("vocals", vocals), ("accompaniment", accompaniment)):
            sf.write(out / f"{tid}_{name}.flac", np.clip(x, -1, 1).astype(np.float32), SR, subtype="PCM_16")
        meta = dict(
            track_id=int(tid) if tid.isdigit() else None,
            item=tid,
            source_sha256=file_digest(mp3),
            seconds=round(len(vocals) / SR, 3),
            vocal_activity=round(vocal_activity(vocals, accompaniment), 4),
            vocal_rms=float(np.sqrt(np.mean(vocals**2))),
            accompaniment_rms=float(np.sqrt(np.mean(accompaniment**2))),
            separation_seconds=round(time.perf_counter() - started, 2),
        )
        meta_path.write_text(json.dumps(meta) + "\n")
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
