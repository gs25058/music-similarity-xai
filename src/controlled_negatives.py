"""Factor-isolated negatives v2: change one factor in a musically plausible way.

v1 (``prepare.controlled_negative_legacy``) warped onsets with a sine, shifted
accompaniment by fixed semitones and alternated bass +7/-4, which produced
out-of-key sound. v2 keeps the result musical:

- rhythm: re-time melody notes inside the beat span, pitch order kept
  (``plagiarism_ops.rhythm_variation``);
- harmony: reharmonise with a *real* progression of the same length from another
  song of the same split, transposed to fit the kept melody best, voicings mapped
  chord tone to chord tone;
- bass: a new bass line from other chord tones of the same chords, rhythm kept.

Labels never come from these names: ``prepare_real`` re-labels every variant with
the score oracle and drops variants whose target factor did not measurably change.
"""
import copy

import numpy as np

from .data import CHORD_QUALITIES, QUALITY_TONES, chord_symbol
from .hard_negative_mining import chord_events
from .plagiarism_ops import rhythm_variation
from .score_oracle import chord_tone_set, line
from .synthetic import estimate_scale

CONTROLLED_VERSION = "controlled_negative_v2"


def _stable_key(text):
    return sum(ord(c)*(i+1) for i, c in enumerate(str(text)))


def _event_at(events, time):
    for i, (start, end, _) in enumerate(events):
        if start <= time < end:
            return i
    return None


def _key_invariant(events):
    return tuple([events[0][2][1]]+[((b[2][0]-a[2][0]) % 12, b[2][1]) for a, b in zip(events, events[1:])])


def map_pitch(pitch, old, new):
    """Move a voicing note from chord ``old`` to ``new`` (root, family): chord tone k -> chord tone k."""
    (r0, f0), (r1, f1) = old, new
    t0, t1 = QUALITY_TONES[CHORD_QUALITIES.index(f0)], QUALITY_TONES[CHORD_QUALITIES.index(f1)]
    offset = (pitch-r0) % 12
    pc = (r1+t1[t0.index(offset)]) % 12 if offset in t0 else (pitch+r1-r0) % 12
    return min((pitch+d for d in range(-6, 6) if (pitch+d) % 12 == pc), key=lambda p: abs(p-pitch))


def donor_pool(records):
    """Per split: [(original_id, merged chord events)] for reharmonisation donors."""
    pool = {}
    for r in records:
        events = chord_events(r)
        if len(events) >= 2:
            pool.setdefault(r["split"], []).append((r["original_id"], events))
    return pool


def reharmonize(crop, donors, own_id, rng, candidates=24):
    events = chord_events(crop)
    if len(events) < 2:
        return None
    k, own = len(events), _key_invariant(events)
    melody = crop.get("melody", [])
    others = [(sid, ev) for sid, ev in donors if sid != own_id and len(ev) >= k]
    if not others:
        return None
    best = None
    for _ in range(candidates):
        sid, donor = others[int(rng.integers(len(others)))]
        start = int(rng.integers(len(donor)-k+1))
        window = donor[start:start+k]
        if _key_invariant(window) == own:
            continue
        for shift in range(12):
            chords = [((c[2][0]+shift) % 12, c[2][1]) for c in window]
            weight = fit = 0.
            for n in melody:
                i = _event_at(events, n["start"])
                if i is None:
                    continue
                d = n["end"]-n["start"]
                tones = {(chords[i][0]+t) % 12 for t in QUALITY_TONES[CHORD_QUALITIES.index(chords[i][1])]}
                weight += d
                fit += d*(n["pitch"] % 12 in tones)
            score = fit/weight if weight else 0.
            if best is None or score > best[0]:
                best = (score, sid, start, shift, chords)
    if best is None:
        return None
    fit, sid, start, shift, chords = best
    r = copy.deepcopy(crop)
    for key in ("accompaniment", "bass"):
        for n in r.get(key, []):
            i = _event_at(events, n["start"])
            if i is not None:
                n["pitch"] = map_pitch(n["pitch"], events[i][2], chords[i])
    r["chords"] = [dict(start=float(s), end=float(e), symbol=chord_symbol(root, CHORD_QUALITIES.index(family)),
                        source="reharmonized_donor_progression")
                   for (s, e, _), (root, family) in zip(events, chords)]
    r["transform"] = dict(kind=CONTROLLED_VERSION, factor="harmony", method="reharmonize_with_donor_progression",
                          donor=dict(original_id=sid, event_index=start, transposition=shift),
                          melody_chord_tone_fit=round(fit, 4), other_factors="masked")
    return r


def bass_line_variation(crop, rng, strength=.7):
    """New bass pitches from other chord tones (scale tones without a chord), bass rhythm kept."""
    r = copy.deepcopy(crop)
    derived = not r.get("bass") and r.get("accompaniment_source") == "piano_accompaniment_low_register_derived"
    notes = r.get("bass") if r.get("bass") else (r.get("accompaniment") if derived else None)
    if not notes:
        return None
    bassline = line(notes, highest=False)
    if len(bassline) < 3:
        return None
    scale = estimate_scale(crop)
    chosen = rng.choice(len(bassline), size=max(1, int(round(strength*len(bassline)))), replace=False)
    changed = 0
    for idx in sorted(chosen):
        note = bassline[idx]
        ceiling = 127
        if derived:  # must stay the lowest note of its onset group to remain "the bass"
            above = [n["pitch"] for n in notes if n is not note and abs(n["start"]-note["start"]) < .03]
            ceiling = min(above)-1 if above else 127
        pool = chord_tone_set(next((c for c in r.get("chords", []) if c["start"] <= note["start"] < c["end"]), {})) or scale
        options = [p for p in range(note["pitch"]-7, min(ceiling, note["pitch"]+7)+1)
                   if p % 12 in pool and p % 12 != note["pitch"] % 12]
        if options:
            note["pitch"] = int(rng.choice(options))
            changed += 1
    if not changed:
        return None
    r["transform"] = dict(kind=CONTROLLED_VERSION, factor="accompaniment_bass", method="chord_tone_bass_line",
                          strength=strength, changed_notes=changed, derived_piano_bass=derived, other_factors="masked")
    return r


def rhythm_line_variation(crop, rng, strength=.7):
    if len(crop.get("melody", [])) < 4:
        return None
    r = rhythm_variation(crop, strength, rng)
    r["transform"] = dict(kind=CONTROLLED_VERSION, factor="rhythm", method="melody_retiming_pitch_order_kept",
                          strength=strength, other_factors="masked")
    return r


def controlled_negative_v2(crop, factor, donors, own_id, seed=0, name=""):
    rng = np.random.default_rng([seed, _stable_key(name), _stable_key(factor)])
    if factor == "rhythm":
        return rhythm_line_variation(crop, rng)
    if factor == "harmony":
        return reharmonize(crop, donors, own_id, rng)
    if factor == "accompaniment_bass":
        return bass_line_variation(crop, rng)
    raise ValueError(factor)
