"""MIDI annotations: loading, transforms, frame labels and materialised audio."""

import copy
import io
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

from src.features import FPS, MIDI_MAX, MIDI_MIN
from src.utils import save_json


def split_originals(ids, seed=42):
    """Assign songs to splits before any window, variant or pair is made."""
    ids = sorted(set(ids))
    if len(ids) < 3:
        raise ValueError("Need at least 3 original groups for train/validation/test")
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_test = max(1, round(0.2 * len(ids)))
    n_val = max(1, round(0.2 * len(ids)))
    return {
        sid: ("test" if i < n_test else "validation" if i < n_test + n_val else "train") for i, sid in enumerate(ids)
    }


# The same composition appears under two POP909 IDs.
KNOWN_DUPLICATES = {"pop909_018": "pop909_017"}


def apply_duplicate_groups(membership, duplicates=KNOWN_DUPLICATES):
    """Move each known duplicate into its original's split."""
    out = dict(membership)
    for duplicate, canonical in duplicates.items():
        if duplicate in out and canonical in out:
            out[duplicate] = out[canonical]
    return out


def note_dict(note):
    return dict(start=float(note.start), end=float(note.end), pitch=int(note.pitch), velocity=int(note.velocity))


def load_pop909(root):
    root = Path(root)
    records = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not folder.name.isdigit():
            continue
        path = folder / (folder.name + ".mid")
        if not path.exists():
            continue
        midi = pretty_midi.PrettyMIDI(str(path))
        tracks = {"MELODY": [], "PIANO": [], "BRIDGE": []}
        for inst in midi.instruments:
            if inst.name.upper() in tracks:
                tracks[inst.name.upper()].extend(note_dict(n) for n in inst.notes)
        beats = []
        beat_file = folder / "beat_midi.txt"
        if beat_file.exists():
            beats = np.atleast_2d(np.loadtxt(beat_file))[:, 0].astype(float).tolist()
        chords = []
        chord_file = folder / "chord_midi.txt"
        if chord_file.exists():
            for line in chord_file.read_text().splitlines():
                fields = line.split()
                if len(fields) >= 3:
                    chords.append(
                        dict(
                            start=float(fields[0]),
                            end=float(fields[1]),
                            symbol=fields[2],
                            source="pop909_algorithm_annotation",
                        )
                    )
        records.append(
            dict(
                original_id="pop909_" + folder.name,
                source="pop909",
                duration=midi.get_end_time(),
                melody=tracks["MELODY"],
                accompaniment=tracks["PIANO"],
                bridge=tracks["BRIDGE"],
                beats=beats,
                chords=chords,
                structure=[],
                accompaniment_source="piano_accompaniment_low_register_derived",
                annotation_provenance="pop909_midi_and_algorithm_annotations",
                midi_path=str(path),
            )
        )
    return records


def transform(record, transpose=0, tempo=1.0, instrument=False):
    r = copy.deepcopy(record)
    r["duration"] /= tempo
    for track in ("melody", "accompaniment", "bridge", "bass"):
        for n in r.get(track, []):
            n["pitch"] += transpose
            n["start"] /= tempo
            n["end"] /= tempo
    r["beats"] = [b / tempo for b in r.get("beats", [])]
    for chord in r.get("chords", []):
        chord["start"] /= tempo
        chord["end"] /= tempo
        if "root" in chord:
            chord["root"] = (chord["root"] + transpose) % 12
        else:
            chord["masked"] = bool(transpose)
    for section in r.get("structure", []):
        section["start"] /= tempo
        section["end"] /= tempo
    r["render_instrument"] = "harmonic" if instrument else r.get("render_instrument", "sine")
    r["transform"] = dict(transpose=transpose, tempo=tempo, instrument=instrument)
    return r


def crop_record(record, start, end):
    r = copy.deepcopy(record)
    r["duration"] = end - start
    for track in ("melody", "accompaniment", "bridge", "bass"):
        r[track] = [
            {**n, "start": n["start"] - start, "end": min(n["end"], end) - start}
            for n in record.get(track, [])
            if n["end"] > start and n["start"] < end
        ]
    r["beats"] = [b - start for b in record.get("beats", []) if start <= b < end]
    r["chords"] = [
        {**c, "start": max(c["start"], start) - start, "end": min(c["end"], end) - start}
        for c in record.get("chords", [])
        if c["end"] > start and c["start"] < end
    ]
    r["structure"] = [
        {**s, "start": max(s["start"], start) - start, "end": min(s["end"], end) - start}
        for s in record.get("structure", [])
        if s["end"] > start and s["start"] < end
    ]
    r["original_interval"] = dict(start=start, end=end)
    return r


def render(record, sr=24000):
    """Render with sine oscillators."""
    x = np.zeros(round(record["duration"] * sr), dtype=np.float32)
    for track, gain in (("melody", 0.22), ("accompaniment", 0.055), ("bridge", 0.04), ("bass", 0.12)):
        for note in record.get(track, []):
            start, end = max(0, round(note["start"] * sr)), min(len(x), round(note["end"] * sr))
            if end <= start:
                continue
            t = np.arange(end - start) / sr
            frequency = 440 * 2 ** ((note["pitch"] - 69) / 12)
            y = np.sin(2 * np.pi * frequency * t)
            if record.get("render_instrument") == "harmonic":
                y = (y + 0.4 * np.sin(4 * np.pi * frequency * t) + 0.2 * np.sin(6 * np.pi * frequency * t)) / 1.6
            envelope = np.minimum(t / 0.012, 1) * np.minimum((len(t) / sr - t) / 0.04, 1)
            x[start:end] += (gain * note.get("velocity", 90) / 100 * y * envelope).astype(np.float32)
    return np.clip(x, -0.98, 0.98)


# Six triad families; extended chords reduce to their triad and inversions are ignored.
CHORD_QUALITIES = ("maj", "min", "dim", "aug", "sus2", "sus4")
QUALITY_TONES = ((0, 4, 7), (0, 3, 7), (0, 3, 6), (0, 4, 8), (0, 2, 7), (0, 5, 7))
NO_CHORD_ROOT, NO_CHORD_QUALITY = 12, len(CHORD_QUALITIES)
CHORD_VOCABULARY = "triad_family_v2:root12+N,quality=" + ",".join(CHORD_QUALITIES) + "+N"
_ROOTS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_FAMILY_PREFIXES = (
    ("hdim", 2),
    ("dim", 2),
    ("aug", 3),
    ("sus2", 4),
    ("sus4", 5),
    ("min", 1),
    ("maj", 0),
    ("7", 0),
    ("9", 0),
    ("11", 0),
    ("13", 0),
    ("6", 0),
)


def parse_chord(chord):
    """(root 0-11 or 12 for N, quality index, reduced), or None when masked or unparseable.

    ``reduced`` marks chords whose extension was dropped to reach the triad family."""
    if chord.get("masked"):
        return None
    if "root" in chord:
        return int(chord["root"]) % 12, int(chord["quality"]), False
    symbol = chord.get("symbol", "")
    if symbol == "N":
        return NO_CHORD_ROOT, NO_CHORD_QUALITY, False
    if not symbol or symbol[0] not in _ROOTS:
        return None
    root, _, quality = symbol.partition(":")
    accidental = root[1:]
    if accidental not in ("", "b", "#"):
        return None
    pc = (_ROOTS[root[0]] + {"": 0, "b": -1, "#": 1}[accidental]) % 12
    quality = (quality or "maj").split("/")[0]
    for prefix, index in _FAMILY_PREFIXES:
        if quality.startswith(prefix):
            return pc, index, quality != prefix or prefix in ("hdim", "7", "9", "11", "13", "6")
    return None


def chord_symbol(root, quality):
    names = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
    return "N" if root >= 12 else f"{names[root % 12]}:{CHORD_QUALITIES[quality]}"


def frame_labels(record, start, total_frames, valid):
    times = start + np.arange(total_frames) / FPS
    labels = {}
    for task in (
        "melody_pitch",
        "melody_onset",
        "beat",
        "onset",
        "chroma",
        "chord_root",
        "chord_quality",
        "bass_pitch",
        "bass_onset",
    ):
        labels[task] = np.zeros((total_frames, 12) if task == "chroma" else total_frames, dtype=np.float32)
        labels[task + "_mask"] = np.zeros(total_frames, dtype=bool)
    tracks = [("melody", "melody")]
    bass_key = (
        "bass"
        if record.get("bass")
        else (
            "accompaniment"
            if record.get("accompaniment_source") == "piano_accompaniment_low_register_derived"
            else None
        )
    )
    if bass_key:
        tracks.append((bass_key, "bass"))
    for key, prefix in tracks:
        notes = record.get(key, [])
        if not notes:
            continue
        labels[prefix + "_pitch"][:] = 84
        for task in (prefix + "_pitch", prefix + "_onset"):
            labels[task + "_mask"][:] = valid
        for i, t in enumerate(times):
            active = [n["pitch"] for n in notes if n["start"] <= t < n["end"]]
            if active:
                pitch = max(active) if prefix == "melody" else min(active)
                if MIDI_MIN <= pitch <= MIDI_MAX:
                    labels[prefix + "_pitch"][i] = pitch - MIDI_MIN
                else:
                    labels[prefix + "_pitch_mask"][i] = False
        for n in notes:
            idx = round((n["start"] - start) * FPS)
            if 0 <= idx < total_frames:
                labels[prefix + "_onset"][idx] = 1
    all_notes = [n for key in ("melody", "accompaniment", "bridge", "bass") for n in record.get(key, [])]
    if all_notes:
        labels["onset_mask"][:] = valid
        for n in all_notes:
            idx = round((n["start"] - start) * FPS)
            if 0 <= idx < total_frames:
                labels["onset"][idx] = 1
    harmonic_notes = record.get("accompaniment", [])
    if harmonic_notes:
        labels["chroma_mask"][:] = valid
        for n in harmonic_notes:
            labels["chroma"][(times >= n["start"]) & (times < n["end"]), n["pitch"] % 12] = 1
    for beat in record.get("beats", []):
        idx = round((beat - start) * FPS)
        if 0 <= idx < total_frames:
            labels["beat"][idx] = 1
    if record.get("beats"):
        labels["beat_mask"][:] = valid
    for chord in record.get("chords", []):
        parsed = parse_chord(chord)
        if parsed:
            root, quality, reduced = parsed
            mask = (times >= chord["start"]) & (times < chord["end"]) & valid
            for task, value in zip(("chord_root", "chord_quality"), (root, quality)):
                labels[task][mask] = value
                labels[task + "_mask"][mask] = True
            # Reduced chords keep the note-based chroma, which still contains the extension.
            if root < NO_CHORD_ROOT and quality < NO_CHORD_QUALITY and not reduced:
                labels["chroma"][mask] = 0
                intervals = QUALITY_TONES[quality]
                for pc in intervals:
                    labels["chroma"][mask, (root + pc) % 12] = 1
                labels["chroma_mask"][mask] = True
    return labels


def materialize_record(record, root, name, renderer=None, spec=None):
    """Write the audio and annotation of a record."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if renderer is None or renderer.engine == "oscillator":
        audio = render(record)
    else:
        record = {**record, "render": spec}
        audio = renderer.render(record, spec, root)
    audio_path = root / (name + "." + (renderer.audio_format if renderer is not None else "wav"))
    if audio_path.suffix == ".wav":
        sf.write(audio_path, audio, 24000, subtype="PCM_16")
    else:
        # libsndfile rounds floats differently for FLAC; go through WAV so both formats hold the same samples.
        buffer = io.BytesIO()
        sf.write(buffer, audio, 24000, format="WAV", subtype="PCM_16")
        buffer.seek(0)
        sf.write(audio_path, sf.read(buffer, dtype="int16")[0], 24000, subtype="PCM_16")
    save_json(root / (name + ".json"), record)
    out = dict(audio=str(audio_path.resolve()), annotation=str((root / (name + ".json")).resolve()))
    if spec is not None:
        out["render"] = spec
    return out


DIFFERENT_TIMBRE_KINDS = ("transpose", "tempo", "instrument")


def variant_spec(renderer, base, name, split, kind, rng_value=None):
    if renderer is None or renderer.engine == "oscillator":
        return None
    if kind in DIFFERENT_TIMBRE_KINDS or (kind == "disguise" and rng_value is not None and rng_value < 0.5):
        return renderer.spec_for(name, split, differ_from=base.get("render"))
    return renderer.spec_for(name, split, like=base.get("render"))
