"""Presentation-quality listening clips cut from the original files (not the 24 kHz analysis audio).

For each item (source file, start A, start B, length) this writes, at the source's own sample rate
and in stereo:
  <name>_mix.wav    original mix, A | 0.7 s silence | B
  <name>_vocal.wav  vocal only, re-separated from the original with htdemucs_ft (shifts=2) on a
                    padded excerpt, A | silence | B
Loudness is normalised to -16 LUFS (ffmpeg loudnorm) with 50 ms fades. Clips are for listening and
presentation only; data/ and results/ stay out of Git, and copyrighted sources (SMP) should only be
played as short excerpts with their source named.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

PAD, GAP, FADE = 4., .7, .05


def decode(path, start, seconds, sr):
    """Excerpt as float32 (n, 2) at ``sr`` via ffmpeg (no resampling when sr is the source rate)."""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(0., start):.3f}", "-t", f"{seconds:.3f}", "-i", str(path),
           "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy()


def source_rate(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate",
                          "-of", "csv=p=0", str(path)], check=True, capture_output=True, text=True).stdout
    return int(out.strip())


def fade(x, sr):
    n = int(FADE*sr)
    ramp = np.linspace(0, 1, n, dtype=np.float32)[:, None]
    x[:n] *= ramp
    x[-n:] *= ramp[::-1]
    return x


def loudnorm(x, sr, out):
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        sf.write(tmp.name, x, sr, subtype="FLOAT")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp.name, "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                        "-ar", str(sr), "-c:a", "pcm_s24le", str(out)], check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--items", required=True, help="JSON list of {name, source, [source_b], a, b, seconds}")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="htdemucs_ft")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    torch.set_num_threads(8)
    model = get_model(args.model).to(args.device).eval()
    vi = list(model.sources).index("vocals")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = []
    for it in json.loads(Path(args.items).read_text()):
        srcs = (it["source"], it.get("source_b", it["source"]))  # source_b: the other song of a pair
        sr = max(source_rate(s_) for s_ in srcs)
        mixes, vocals = [], []
        for src, t in zip(srcs, (it["a"], it["b"])):
            pad_l = min(PAD, t)
            x = decode(src, t-pad_l, it["seconds"]+pad_l+PAD, sr)
            # demucs runs at its own rate; resample in and out with ffmpeg-quality polyphase via torchaudio
            import torchaudio
            w = torch.from_numpy(x.T)
            wm = torchaudio.functional.resample(w, sr, model.samplerate)
            ref = wm.mean(0)
            wn = (wm-ref.mean())/(ref.std()+1e-8)
            with torch.no_grad():
                s = apply_model(model, wn[None].to(args.device), shifts=2, split=True, overlap=.25, progress=False)[0].cpu()
            v = s[vi]*(ref.std()+1e-8)+ref.mean()
            v = torchaudio.functional.resample(v, model.samplerate, sr).numpy().T
            a, n = int(pad_l*sr), int(it["seconds"]*sr)
            mixes.append(fade(x[a:a+n].copy(), sr))
            vocals.append(fade(np.ascontiguousarray(v[a:a+n]).astype(np.float32), sr))
        gap = np.zeros((int(GAP*sr), 2), np.float32)
        loudnorm(np.concatenate([mixes[0], gap, mixes[1]]), sr, out/f"{it['name']}_mix.wav")
        loudnorm(np.concatenate([vocals[0], gap, vocals[1]]), sr, out/f"{it['name']}_vocal.wav")
        meta.append(dict(it, sample_rate=sr, channels=2, separator=args.model, loudness_lufs=-16))
        print(it["name"], sr, flush=True)
    (out/"clips.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    sys.exit(main())
