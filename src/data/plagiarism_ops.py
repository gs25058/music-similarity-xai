"""Score-level operators that simulate disguised copying.

Each operator takes a record, a strength in [0, 1] and a random generator and returns an edited copy."""

import copy
import math

import numpy as np

from src.data.midi import transform
from src.data.score_oracle import chord_pitch_classes, estimate_scale

OPS_VERSION = "plagiarism_ops_v1"


def _melody(r):
    r["melody"] = sorted(r.get("melody", []), key=lambda n: n["start"])
    return r["melody"]


def _pick(rng, items, strength):
    """round(strength * len) items without replacement, in original order."""
    k = int(round(strength * len(items)))
    if k <= 0:
        return []
    chosen = rng.choice(len(items), size=min(k, len(items)), replace=False)
    return [items[i] for i in sorted(chosen)]


def _on_beat(record, time, tol=0.05):
    return any(abs(time - b) < tol for b in record.get("beats", []))


def _neighbour_tone(record, note, rng, scale, chord_first=False):
    """A different nearby pitch from the scale or, if asked, from the chord."""
    tones = chord_pitch_classes(record, note["start"])
    pool = tones if (chord_first and tones) else scale
    candidates = [p for p in range(note["pitch"] - 5, note["pitch"] + 6) if p % 12 in pool and p != note["pitch"]]
    if not candidates:
        candidates = [p for p in range(note["pitch"] - 5, note["pitch"] + 6) if p % 12 in scale and p != note["pitch"]]
    return int(rng.choice(candidates)) if candidates else note["pitch"]


def weak_beat_substitution(record, strength, rng):
    """Replace off-beat pitches."""
    r = copy.deepcopy(record)
    scale = estimate_scale(record)
    weak = [n for n in _melody(r) if not _on_beat(record, n["start"])]
    for n in _pick(rng, weak, strength):
        n["pitch"] = _neighbour_tone(record, n, rng, scale)
    return r


def pitch_substitution(record, strength, rng):
    """Replace pitches and keep the timing."""
    r = copy.deepcopy(record)
    scale = estimate_scale(record)
    for n in _pick(rng, _melody(r), strength):
        n["pitch"] = _neighbour_tone(record, n, rng, scale, chord_first=_on_beat(record, n["start"]))
    return r


def passing_notes(record, strength, rng):
    """Split notes before leaps and insert a scale passing tone."""
    r = copy.deepcopy(record)
    scale = estimate_scale(record)
    melody = _melody(r)
    leaps = [
        i
        for i in range(len(melody) - 1)
        if abs(melody[i + 1]["pitch"] - melody[i]["pitch"]) >= 3 and melody[i]["end"] - melody[i]["start"] >= 0.2
    ]
    added = []
    for i in _pick(rng, leaps, strength):
        a, b = melody[i], melody[i + 1]
        step = 1 if b["pitch"] > a["pitch"] else -1
        between = [p for p in range(a["pitch"] + step, b["pitch"], step) if p % 12 in scale] or [a["pitch"] + step]
        middle = (a["start"] + a["end"]) / 2
        added.append({**a, "start": middle, "pitch": int(between[len(between) // 2])})
        a["end"] = middle
    r["melody"] = sorted(melody + added, key=lambda n: n["start"])
    return r


def ornament_removal(record, strength, rng):
    """Drop short notes and let the previous note sustain over them."""
    r = copy.deepcopy(record)
    melody = _melody(r)
    if len(melody) < 3:
        return r
    median = float(np.median([n["end"] - n["start"] for n in melody]))
    short = [i for i in range(1, len(melody)) if melody[i]["end"] - melody[i]["start"] < 0.75 * median]
    drop = set(_pick(rng, short, strength))
    kept = []
    for i, n in enumerate(melody):
        if i in drop and kept:
            kept[-1]["end"] = max(kept[-1]["end"], n["end"])
        else:
            kept.append(n)
    r["melody"] = kept
    return r


def rhythm_variation(record, strength, rng):
    """Move note boundaries and keep the pitch order."""
    r = copy.deepcopy(record)
    melody = _melody(r)
    for i in _pick(rng, list(range(1, len(melody) - 1)), strength):
        prev, note, nxt = melody[i - 1], melody[i], melody[i + 1]
        span = nxt["start"] - prev["start"]
        if span <= 0.1:
            continue
        fraction = float(rng.choice([1 / 3, 2 / 3, 1 / 4, 3 / 4]))
        start = prev["start"] + fraction * span
        length = note["end"] - note["start"]
        note["start"] = start
        note["end"] = min(nxt["start"], start + length)
        prev["end"] = min(prev["end"], start)
    r["melody"] = [n for n in melody if n["end"] - n["start"] > 1e-3]
    return r


def octave_displacement(record, strength, rng):
    r = copy.deepcopy(record)
    melody = _melody(r)
    centre = float(np.mean([n["pitch"] for n in melody])) if melody else 0
    for n in _pick(rng, melody, strength * 0.5):
        n["pitch"] += -12 if n["pitch"] > centre else 12
    return r


def cadence_change(record, strength, rng):
    """Change the last one to three notes to other chord tones."""
    r = copy.deepcopy(record)
    scale = estimate_scale(record)
    melody = _melody(r)
    count = int(math.ceil(3 * strength)) if strength > 0 else 0
    for n in melody[-count:] if count else []:
        n["pitch"] = _neighbour_tone(record, n, rng, scale, chord_first=True)
    return r


def phase_shift(record, strength, rng):
    """Delay the melody by up to half a beat."""
    r = copy.deepcopy(record)
    beats = record.get("beats", [])
    beat = float(np.median(np.diff(beats))) if len(beats) > 1 else 0.5
    delta = strength * beat / 2
    for n in _melody(r):
        n["start"] = min(r["duration"], n["start"] + delta)
        n["end"] = min(r["duration"], n["end"] + delta)
    r["melody"] = [n for n in r["melody"] if n["end"] - n["start"] > 1e-3]
    return r


def motif_reorder(record, strength, rng):
    """Swap the two halves of the melody when strength >= 0.5."""
    r = copy.deepcopy(record)
    melody = _melody(r)
    if strength < 0.5 or len(melody) < 4:
        return r
    cut = len(melody) // 2
    first, second = melody[:cut], melody[cut:]
    t0, t1, t2 = first[0]["start"], second[0]["start"], melody[-1]["end"]
    moved = [{**n, "start": n["start"] - t1 + t0, "end": n["end"] - t1 + t0} for n in second]
    offset = t0 + (t2 - t1)
    moved += [{**n, "start": n["start"] - t0 + offset, "end": min(t2, n["end"] - t0 + offset)} for n in first]
    r["melody"] = [n for n in moved if n["end"] > n["start"]]
    return r


def arpeggiate_accompaniment(record, strength, rng):
    """Turn block chords into arpeggios."""
    r = copy.deepcopy(record)
    groups = {}
    for n in r.get("accompaniment", []):
        groups.setdefault(round(n["start"], 2), []).append(n)
    blocks = [g for g in groups.values() if len(g) >= 3]
    for block in _pick(rng, blocks, strength):
        block.sort(key=lambda n: n["pitch"])
        start, end = block[0]["start"], max(n["end"] for n in block)
        step = (end - start) / len(block)
        for k, n in enumerate(block):
            n["start"], n["end"] = start + k * step, start + (k + 1) * step
    return r


def drop_bass(record, strength, rng):
    r = copy.deepcopy(record)
    if strength >= 0.5:
        r["bass"] = []
    return r


OPERATORS = dict(
    weak_beat_substitution=weak_beat_substitution,
    pitch_substitution=pitch_substitution,
    passing_notes=passing_notes,
    ornament_removal=ornament_removal,
    rhythm_variation=rhythm_variation,
    octave_displacement=octave_displacement,
    cadence_change=cadence_change,
    phase_shift=phase_shift,
    motif_reorder=motif_reorder,
    arpeggiate_accompaniment=arpeggiate_accompaniment,
    drop_bass=drop_bass,
)

FAMILIES = dict(
    melody_pitch=("weak_beat_substitution", "pitch_substitution", "cadence_change", "octave_displacement"),
    melody_ornament=("passing_notes", "ornament_removal"),
    melody_timing=("rhythm_variation", "phase_shift", "motif_reorder"),
    rearrangement=("arpeggiate_accompaniment", "drop_bass"),
)


def apply_recipe(record, recipe, seed=0, transpose=0, tempo=1.0, instrument=False):
    """Apply [{"op": name, "strength": s}, ...] in order, then the global transforms."""
    rng = np.random.default_rng(seed)
    r = copy.deepcopy(record)
    for step in recipe:
        if step["op"] not in OPERATORS:
            raise ValueError(f"Unknown operator {step['op']}")
        if not 0 <= step["strength"] <= 1:
            raise ValueError("Operator strength must be in [0, 1]")
        r = OPERATORS[step["op"]](r, float(step["strength"]), rng)
    if transpose or tempo != 1.0 or instrument:
        r = transform(r, transpose=transpose, tempo=tempo, instrument=instrument)
    r["transform"] = dict(
        kind="disguise",
        version=OPS_VERSION,
        recipe=list(recipe),
        seed=seed,
        transpose=transpose,
        tempo=tempo,
        instrument=instrument,
    )
    return r


def sample_recipe(rng, level, families=tuple(FAMILIES), max_ops=3):
    """Up to ``max_ops`` operators with strengths jittered around ``level``."""
    names = [op for f in families for op in FAMILIES[f]]
    count = int(rng.integers(1, max_ops + 1))
    chosen = rng.choice(names, size=min(count, len(names)), replace=False)
    return [dict(op=str(op), strength=float(np.clip(level + rng.normal(0, 0.1), 0, 1))) for op in chosen]
