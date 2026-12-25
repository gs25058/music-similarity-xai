"""Transcribe vocal stems into notes with basic-pitch, cross-checked against pyin.

Songs whose notes disagree with the pyin pitch contour are flagged as unreliable.
"""

import argparse
import json
import multiprocessing
import os
import time
from pathlib import Path

import basic_pitch
import librosa
import numpy as np
import soundfile as sf
from basic_pitch.inference import Model, predict

from src.utils import file_digest

SR, HOP = 24000, 1200  # 20 Hz frames
CHECK_THRESHOLDS = dict(pitch_agreement_min=0.7, coverage_min=0.5)


def note_line(notes):
    """Highest note of each onset group."""
    out = []
    for n in sorted(notes, key=lambda n: (n["start"], -n["pitch"])):
        if out and n["start"] - out[-1]["start"] < 0.03:
            continue
        out.append(n)
    return out


def frame_pitch(notes, frames):
    pitch = np.full(frames, np.nan)
    for n in sorted(notes, key=lambda n: n["pitch"]):
        a, b = int(round(n["start"] * SR / HOP)), int(round(n["end"] * SR / HOP))
        pitch[max(a, 0) : min(b, frames)] = n["pitch"]
    return pitch


def cross_check(note_pitch, pyin_midi):
    n = min(len(note_pitch), len(pyin_midi))
    a, b = note_pitch[:n], pyin_midi[:n]
    both = ~np.isnan(a) & ~np.isnan(b)
    d = np.abs(a[both] - b[both])
    pv, nv = ~np.isnan(b), ~np.isnan(a)
    out = dict(
        frames_both_voiced=int(both.sum()),
        pitch_agreement_1st=float(np.mean(d <= 1)) if both.any() else None,
        chroma_agreement_1st=float(np.mean(np.minimum(d % 12, 12 - d % 12) <= 1)) if both.any() else None,
        coverage_of_pyin_voiced=float(both.sum() / pv.sum()) if pv.any() else None,
        note_frames_voiced_by_pyin=float(both.sum() / nv.sum()) if nv.any() else None,
        thresholds=CHECK_THRESHOLDS,
    )
    out["reliable"] = bool(
        out["pitch_agreement_1st"] is not None
        and out["pitch_agreement_1st"] >= CHECK_THRESHOLDS["pitch_agreement_min"]
        and (out["coverage_of_pyin_voiced"] or 0) >= CHECK_THRESHOLDS["coverage_min"]
    )
    return out


_MODEL = None


def transcribe(job):
    global _MODEL
    path, out, model_path, check = job
    target = Path(out) / (Path(path).stem + ".notes.json")
    if target.exists():
        return str(target)
    if _MODEL is None:
        _MODEL = Model(model_path)
    started = time.perf_counter()
    _, _, events = predict(path, _MODEL)
    notes = [
        dict(
            start=round(float(s), 4),
            end=round(float(e), 4),
            pitch=int(p),
            velocity=int(min(127, max(1, round(a * 127)))),
        )
        for s, e, p, a, *_ in events
    ]
    line = note_line(notes)
    pyin_midi = np.array([])
    if check:
        y = sf.read(path, dtype="float32")[0]
        f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=1047, sr=SR, frame_length=2048, hop_length=HOP)
        pyin_midi = np.where(voiced, librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0)), np.nan)
        check = cross_check(frame_pitch(line, len(pyin_midi)), pyin_midi)
    else:
        check = dict(status="not_checked")
    target.write_text(
        json.dumps(
            dict(
                source_audio=str(path),
                notes=notes,
                melody_line=line,
                check_vs_pyin=check,
                pyin_f0_midi_20hz=[None if np.isnan(m) else round(float(m), 2) for m in pyin_midi],
                seconds=round(time.perf_counter() - started, 2),
            )
        )
        + "\n"
    )
    return str(target)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", nargs="+", required=True, help="Vocal-stem audio files")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-check", action="store_true", help="Notes only (skip the slower pyin cross-check)")
    args = p.parse_args()
    model = Path(basic_pitch.__file__).parent / "saved_models/icassp_2022/nmp.onnx"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "transcriber.json").write_text(
        json.dumps(
            dict(
                notes=dict(
                    tool="basic-pitch",
                    version=basic_pitch.__version__ if hasattr(basic_pitch, "__version__") else "0.4.0",
                    model=str(model.name),
                    model_sha256=file_digest(model),
                    backend="onnxruntime",
                ),
                check=dict(tool="librosa.pyin", version=librosa.__version__, fmin=65, fmax=1047, hop=HOP, sr=SR),
                thresholds=CHECK_THRESHOLDS,
            ),
            indent=1,
        )
        + "\n"
    )
    jobs = [(str(Path(x).resolve()), str(out), str(model), not args.no_check) for x in args.inputs]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for i, path in enumerate(pool.imap_unordered(transcribe, jobs), 1):
            print(f"{i}/{len(jobs)} {Path(path).name}", flush=True)


if __name__ == "__main__":
    main()
