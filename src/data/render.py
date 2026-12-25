"""Audio rendering with oscillators or FluidSynth.

The soundfont depends on the split, so the test soundfont is unheard in training. Positives get a different timbre
(``differ_from``) and negatives the same one (``like``), so timbre does not reveal the label."""

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

from src.data.midi import render as oscillator
from src.utils import file_digest

RENDER_VERSION = "render_policy_v1"
SOUNDFONT_DIR = Path("/usr/share/sounds/sf2")
SOUNDFONTS = dict(fluidr3=SOUNDFONT_DIR / "FluidR3_GM.sf2", timgm=SOUNDFONT_DIR / "TimGM6mb.sf2")
HELD_OUT = dict(train="fluidr3", validation="fluidr3", test="timgm")
# General MIDI programs per role.
PROGRAMS = dict(
    melody=(0, 4, 11, 24, 40, 56, 65, 68, 71, 73, 80, 81),
    accompaniment=(0, 1, 4, 5, 24, 25, 26, 27, 46, 48, 49, 88, 89),
    bass=(32, 33, 34, 35, 38, 39),
    bridge=(0, 11, 24, 40, 48, 73),
)
SR = 24000


def _key(text):
    return int(hashlib.sha256(str(text).encode()).hexdigest()[:12], 16)


class Renderer:
    def __init__(self, engine="oscillator", seed=0, split_soundfonts=None, audio_format="wav"):
        if engine not in ("oscillator", "fluidsynth"):
            raise ValueError(f"Unknown render engine {engine}")
        if audio_format not in ("wav", "flac"):
            raise ValueError(f"Unknown audio format {audio_format}")
        self.engine, self.seed, self.audio_format = engine, seed, audio_format
        self.split_soundfonts = dict(split_soundfonts or HELD_OUT)
        if engine == "fluidsynth":
            if shutil.which("fluidsynth") is None:
                raise RuntimeError("fluidsynth CLI not found")
            for name in set(self.split_soundfonts.values()):
                if not SOUNDFONTS[name].exists():
                    raise FileNotFoundError(SOUNDFONTS[name])

    def describe(self):
        if self.engine == "oscillator":
            return dict(engine="oscillator", version=RENDER_VERSION, audio_format=self.audio_format)
        return dict(
            engine="fluidsynth",
            version=RENDER_VERSION,
            audio_format=self.audio_format,
            split_soundfonts=self.split_soundfonts,
            soundfont_sha256={n: file_digest(SOUNDFONTS[n]) for n in set(self.split_soundfonts.values())},
            fluidsynth=subprocess.run(["fluidsynth", "--version"], capture_output=True, text=True).stdout.split("\n")[
                0
            ],
        )

    def spec_for(self, name, split, like=None, differ_from=None):
        if self.engine == "oscillator":
            return None
        if like is not None:
            return dict(like)
        rng = np.random.default_rng([self.seed, _key(name)])
        for _ in range(20):
            programs = {role: int(rng.choice(pool)) for role, pool in PROGRAMS.items()}
            if differ_from is None or programs["melody"] != differ_from["programs"]["melody"]:
                break
        return dict(
            soundfont=self.split_soundfonts[split], programs=programs, gain_db=round(float(rng.uniform(-3, 0)), 2)
        )

    def render(self, record, spec, workdir):
        if self.engine == "oscillator" or spec is None:
            return oscillator(record)
        return render_fluidsynth(record, spec, workdir)


def render_fluidsynth(record, spec, workdir):
    midi = pretty_midi.PrettyMIDI()
    for role in ("melody", "accompaniment", "bridge", "bass"):
        notes = record.get(role, [])
        if not notes:
            continue
        inst = pretty_midi.Instrument(program=spec["programs"][role], name=role)
        for n in notes:
            if n["end"] > n["start"]:
                inst.notes.append(
                    pretty_midi.Note(
                        velocity=int(np.clip(n.get("velocity", 90), 1, 127)),
                        pitch=int(np.clip(n["pitch"], 0, 127)),
                        start=float(n["start"]),
                        end=float(n["end"]),
                    )
                )
        midi.instruments.append(inst)
    length = round(record["duration"] * SR)
    if not midi.instruments:
        return np.zeros(length, dtype=np.float32)
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        mid, wav = Path(tmp) / "x.mid", Path(tmp) / "x.wav"
        midi.write(str(mid))
        subprocess.run(
            [
                "fluidsynth",
                "-ni",
                "-q",
                "-o",
                "synth.cpu-cores=1",
                "-g",
                "0.6",
                "-r",
                str(SR),
                "-F",
                str(wav),
                "-T",
                "wav",
                str(SOUNDFONTS[spec["soundfont"]]),
                str(mid),
            ],
            check=True,
            capture_output=True,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
        x, sr = sf.read(wav, dtype="float32", always_2d=True)
    if sr != SR:
        raise RuntimeError(f"fluidsynth wrote {sr} Hz")
    x = x.mean(1)
    x = np.pad(x, (0, max(0, length - len(x))))[:length]
    peak = float(np.max(np.abs(x))) or 1.0
    return (x / peak * 0.9 * 10 ** (spec["gain_db"] / 20)).astype(np.float32)
