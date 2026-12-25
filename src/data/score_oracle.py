"""Factor similarity measured on two annotated scores.

Scores lie in [0, 1]; None means that a factor has too few events in one of the scores."""

import math

import numpy as np

from src.data.midi import CHORD_QUALITIES, NO_CHORD_ROOT, QUALITY_TONES, parse_chord
from src.features import FACTORS

ORACLE_VERSION = "score_oracle_v1"
MIN_EVENTS = 4
ONSET_GROUP = 0.03  # seconds


def chord_family(chord):
    """(root pitch class, triad family), or None for N and unknown chords."""
    parsed = parse_chord(chord)
    if parsed is None or parsed[0] >= NO_CHORD_ROOT:
        return None
    return parsed[0], CHORD_QUALITIES[parsed[1]]


def chord_tone_set(chord):
    parsed = parse_chord(chord)
    if parsed is None or parsed[0] >= NO_CHORD_ROOT:
        return set()
    return {(parsed[0] + d) % 12 for d in QUALITY_TONES[parsed[1]]}


def line(notes, highest=True):
    """Monophonic reduction: the highest or lowest note of each onset group."""
    events = []
    for n in sorted(notes, key=lambda n: (n["start"], -n["pitch"] if highest else n["pitch"])):
        if events and n["start"] - events[-1]["start"] < ONSET_GROUP:
            continue
        events.append(n)
    return events


def bass_notes(record):
    if record.get("bass"):
        return line(record["bass"], highest=False)
    if record.get("accompaniment_source") == "piano_accompaniment_low_register_derived" and record.get("accompaniment"):
        return line(record["accompaniment"], highest=False)
    return []


def local_align(x, y, sim, gap=-1.0):
    """Smith-Waterman: best score and the aligned index pairs."""
    n, m = len(x), len(y)
    if not n or not m:
        return 0.0, []
    h = [[0.0] * (m + 1) for _ in range(n + 1)]
    best, at = 0.0, (0, 0)
    for i in range(1, n + 1):
        hi, hp, xi = h[i], h[i - 1], x[i - 1]
        for j in range(1, m + 1):
            v = max(0.0, hp[j - 1] + sim(xi, y[j - 1]), hp[j] + gap, hi[j - 1] + gap)
            hi[j] = v
            if v > best:
                best, at = v, (i, j)
    pairs, (i, j) = [], at
    while i > 0 and j > 0 and h[i][j] > 0:
        if abs(h[i][j] - (h[i - 1][j - 1] + sim(x[i - 1], y[j - 1]))) < 1e-9:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif abs(h[i][j] - (h[i - 1][j] + gap)) < 1e-9:
            i -= 1
        else:
            j -= 1
    return best, pairs[::-1]


def _interval_sim(a, b):
    if a == b:
        return 1.0
    if abs(a - b) == 1 and (a > 0) == (b > 0):
        return 0.25  # same direction, one semitone off
    return -1.0


def _ioi_sim(a, b):
    return 1.0 if abs(a - b) <= 0.2 else -1.0


def _result(score, n_a, n_b, pairs=None, **extra):
    shortest = min(n_a, n_b)
    if shortest < MIN_EVENTS:
        return dict(score=None, reason="too_few_events", events_a=n_a, events_b=n_b)
    out = dict(score=round(min(1.0, max(0.0, score / shortest)), 4), events_a=n_a, events_b=n_b)
    if pairs is not None:
        out.update(aligned=len(pairs), coverage_a=round(len(pairs) / n_a, 4), coverage_b=round(len(pairs) / n_b, 4))
    out.update(extra)
    return out


def _candidate_shifts(a, b, keep=5):
    """Most frequent pitch differences between two lines."""
    diffs = (np.asarray(b)[None, :] - np.asarray(a)[:, None]).ravel()
    values, counts = np.unique(diffs, return_counts=True)
    return [int(v) for v in values[np.argsort(-counts, kind="stable")][:keep]]


def _pitch_sim(a, b):
    d = abs(a - b)
    return 1.0 if d == 0 else 0.5 if d == 12 else -1.0


def interval_similarity(notes_a, notes_b):
    """Transposition-invariant similarity of two monophonic lines.

    ``score`` aligns notes under the best shift; ``interval_score`` aligns successive intervals."""
    a, b = [n["pitch"] for n in notes_a], [n["pitch"] for n in notes_b]
    if min(len(a), len(b)) <= MIN_EVENTS:
        return _result(0.0, max(0, len(a) - 1), max(0, len(b) - 1))
    best, best_shift, best_pairs = -1.0, 0, []
    for shift in _candidate_shifts(a, b):
        score, pairs = local_align(a, [p - shift for p in b], _pitch_sim)
        if score > best:
            best, best_shift, best_pairs = score, shift, pairs
    ia, ib = [q - p for p, q in zip(a, a[1:])], [q - p for p, q in zip(b, b[1:])]
    interval_score, _ = local_align(ia, ib, _interval_sim)
    anchors = [(round(notes_a[i]["start"], 3), round(notes_b[j]["start"], 3)) for i, j in best_pairs]
    return _result(
        best,
        len(a),
        len(b),
        best_pairs,
        transposition=best_shift,
        interval_score=round(min(1.0, max(0.0, interval_score / min(len(ia), len(ib)))), 4),
        anchors=anchors,
    )


def _ioi_ratios(notes):
    onsets = [n["start"] for n in notes]
    ioi = [q - p for p, q in zip(onsets, onsets[1:]) if q - p > 1e-3]
    return [math.log2(q / p) for p, q in zip(ioi, ioi[1:])]


def rhythm_similarity(notes_a, notes_b):
    """Tempo-invariant similarity from successive inter-onset-interval ratios."""
    ra, rb = _ioi_ratios(notes_a), _ioi_ratios(notes_b)
    score, pairs = local_align(ra, rb, _ioi_sim)
    return _result(score, len(ra), len(rb), pairs)


def chord_tokens(record):
    tokens = []
    for chord in sorted(record.get("chords", []), key=lambda c: c["start"]):
        parsed = chord_family(chord)
        if parsed is None:
            continue
        if not tokens or tokens[-1] != parsed:
            tokens.append(parsed)
    return tokens


def harmony_similarity(record_a, record_b):
    """Chord-sequence alignment under the best of 12 transpositions."""
    ta, tb = chord_tokens(record_a), chord_tokens(record_b)

    def sim(x, y):
        return 1.0 if x == y else 0.5 if x[0] == y[0] else -1.0

    best, best_shift, best_pairs = 0.0, 0, []
    for shift in range(12):
        shifted = [((r - shift) % 12, q) for r, q in tb]
        score, pairs = local_align(ta, shifted, sim)
        if score > best:
            best, best_shift, best_pairs = score, shift, pairs
    return _result(best, len(ta), len(tb), best_pairs, transposition=best_shift)


def factor_similarity(record_a, record_b):
    melody_a, melody_b = line(record_a.get("melody", [])), line(record_b.get("melody", []))
    rhythm_a = melody_a or line([n for k in ("accompaniment", "bass") for n in record_a.get(k, [])])
    rhythm_b = melody_b or line([n for k in ("accompaniment", "bass") for n in record_b.get(k, [])])
    out = dict(
        pitch_intervals=interval_similarity(melody_a, melody_b),
        rhythm=rhythm_similarity(rhythm_a, rhythm_b),
        harmony=harmony_similarity(record_a, record_b),
        accompaniment_bass=interval_similarity(bass_notes(record_a), bass_notes(record_b)),
    )
    out["rhythm"]["source"] = "melody" if melody_a and melody_b else "all_tracks"
    assert tuple(out) == FACTORS
    return dict(version=ORACLE_VERSION, factors=out, scores={k: v["score"] for k, v in out.items()})


def cutoffs_from_null(null_scores, negative_q=90, positive_q=99, positive_floor=0.5, margin=0.1, min_null=20):
    """Per-factor target cut-offs from the scores of unrelated pairs.

    Negatives lie below the ``negative_q`` percentile, positives above ``positive_q``, and the rest is masked."""
    out = {}
    for factor in FACTORS:
        values = [v for v in null_scores.get(factor, []) if v is not None]
        if len(values) < min_null:
            out[factor] = None
            continue
        negative = float(np.percentile(values, negative_q))
        positive = max(positive_floor, float(np.percentile(values, positive_q)), negative + margin)
        out[factor] = dict(
            negative_max=round(negative, 4),
            positive_min=round(min(1.0, positive), 4),
            null_n=len(values),
            negative_q=negative_q,
            positive_q=positive_q,
        )
    return out


MAJOR = (0, 2, 4, 5, 7, 9, 11)


def estimate_scale(record):
    """Pitch classes of the major scale with the largest duration-weighted overlap."""
    weights = np.zeros(12)
    for key in ("melody", "accompaniment", "bass"):
        for n in record.get(key, []):
            weights[n["pitch"] % 12] += max(0.0, n["end"] - n["start"])
    tonic = int(np.argmax([sum(weights[(t + d) % 12] for d in MAJOR) for t in range(12)]))
    return {(tonic + d) % 12 for d in MAJOR}


def chord_pitch_classes(record, time):
    for chord in record.get("chords", []):
        if chord["start"] <= time < chord["end"]:
            return chord_tone_set(chord)
    return set()
