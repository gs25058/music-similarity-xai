"""10 s windows and pitch-class inputs for the melody encoder."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from src.audio import SAMPLE_RATE
from src.features import FPS

WINDOW = 10.0
FRAMES = int(WINDOW * FPS)
VOCAL_RATIO = 0.1  # vocal RMS relative to the accompaniment


def read_window(path, start, seconds=WINDOW):
    n = sf.info(path).frames
    begin = max(0, int(round(start * SAMPLE_RATE)))
    return sf.read(path, start=min(begin, n), stop=min(begin + int(seconds * SAMPLE_RATE), n), dtype="float32")[0]


def pad_window(samples, seconds=WINDOW):
    return np.pad(samples, (0, int(seconds * SAMPLE_RATE) - len(samples)))


def vocal_frames(vocal, accompaniment, frame=SAMPLE_RATE // 2):
    """Vocal activity per 0.5 s frame."""
    n = min(len(vocal), len(accompaniment)) // frame
    v = np.sqrt(np.mean(vocal[: n * frame].reshape(n, frame) ** 2, 1))
    a = np.sqrt(np.mean(accompaniment[: n * frame].reshape(n, frame) ** 2, 1)) + 1e-8
    return v > VOCAL_RATIO * a


def vocal_activity(vocal, accompaniment):
    active = vocal_frames(vocal, accompaniment)
    return float(np.mean(active)) if len(active) else 0.0


def one_hot_track(midi, confidence, threshold, frames=FRAMES, dtype=np.float32):
    pc = np.zeros((frames, 12), dtype)
    voiced = np.flatnonzero(np.isfinite(midi) & (confidence >= threshold))
    pc[voiced, np.round(midi[voiced]).astype(int) % 12] = 1
    return pc


def track_window(path, start, threshold):
    """One-hot pitch classes of a stored pitch track (scripts/data/pitch_track.py)."""
    with np.load(path) as track:
        a = int(round(start * FPS))
        return one_hot_track(track["midi"][a : a + FRAMES], track["confidence"][a : a + FRAMES], threshold)


def notes_window(path, start):
    """One-hot pitch classes of a transcribed melody line; the highest active note wins."""
    if not Path(path).exists():
        return None
    pitch = np.full(FRAMES, -1)
    for n in sorted(json.loads(Path(path).read_text())["melody_line"], key=lambda n: n["pitch"]):
        a, b = int(round((n["start"] - start) * FPS)), int(round((n["end"] - start) * FPS))
        if b > 0 and a < FRAMES:
            pitch[max(a, 0) : min(b, FRAMES)] = n["pitch"]
    pc = np.zeros((FRAMES, 12), np.float32)
    pc[pitch >= 0, pitch[pitch >= 0] % 12] = 1
    return pc


@torch.no_grad()
def encode_window(encoder, pc):
    return encoder(torch.tensor(pc)[None], torch.ones(1, len(pc), dtype=torch.bool))[0].numpy()


def best_shift_cosine(a, b):
    """Highest dot product over the 12 cyclic pitch-class shifts of b."""
    return float(max((a * np.roll(b, k, -1)).sum() for k in range(12)))
