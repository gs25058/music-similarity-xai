"""Frame-level features of whole songs on the 20 Hz grid.

Stores the melody-head pitch-class posterior and last MERT layer of the mixture, the CREPE pitch classes of the
separated vocal and the vocal activity per 0.5 s, so that any window can be cut without running MERT again.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from src.audio import SAMPLE_RATE
from src.features import FPS
from src.models.backends import LearnedBackend
from src.models.melody_input import WINDOW, one_hot_track, pad_window, vocal_frames


def song_features(song, backend, confidence):
    x = sf.read(song["mix"], dtype="float32")[0]
    total = int(np.ceil(len(x) / SAMPLE_RATE * FPS))
    pc_mix = np.zeros((total, 12), np.float16)
    last = np.zeros((total, 768), np.float16)
    size = int(WINDOW * SAMPLE_RATE)
    for start in range(0, len(x), size):
        chunk = x[start : start + size]
        if len(chunk) < 800:
            continue
        posterior, frames = backend.melody_posterior(pad_window(chunk), len(chunk))
        a = start * FPS // SAMPLE_RATE
        n = min(int(np.ceil(len(chunk) * FPS / SAMPLE_RATE)), total - a)
        pc_mix[a : a + n] = posterior[:n]
        last[a : a + n] = frames[:n]
    with np.load(song["track"]) as track:
        pc_vocal = one_hot_track(track["midi"][:total], track["confidence"][:total], confidence, total, np.uint8)
    active = vocal_frames(
        sf.read(song["vocal"], dtype="float32")[0], sf.read(song["accompaniment"], dtype="float32")[0]
    )
    return dict(
        pc_mix=pc_mix,
        mert_last=last,
        pc_vocal=pc_vocal,
        act_half=active.astype(np.uint8),
        seconds=np.float32(len(x) / SAMPLE_RATE),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--songs", required=True, help="JSON list of {id, mix, vocal, accompaniment, track}")
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoint", default="checkpoints/full/heads_mix.pt")
    p.add_argument("--device", default="cuda")
    p.add_argument("--confidence", type=float, default=0.5)
    args = p.parse_args()
    backend = LearnedBackend(args.checkpoint, args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    songs = json.loads(Path(args.songs).read_text())
    for i, song in enumerate(songs, 1):
        target = out / f"{song['id']}.npz"
        if not target.exists():
            np.savez_compressed(target, **song_features(song, backend, args.confidence))
            print(f"{i}/{len(songs)} {song['id']}", flush=True)


if __name__ == "__main__":
    main()
