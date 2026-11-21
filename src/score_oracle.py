"""Score-level similarity oracle: labels are measured from the two scores, not declared.

Every factor compares symbolic events that the generator wrote, so the value is
exact for the score. It is *not* a perceptual similarity; perceptual calibration
of these numbers needs listening data (docs/DATA_STRATEGY.md 6.2).

All scores lie in [0, 1]. ``None`` means the factor is not observable in at
least one score (e.g. no chord annotation, fewer than MIN_EVENTS events).
"""
from .data import CHORD_QUALITIES, NO_CHORD_ROOT, QUALITY_TONES, parse_chord
from .features import FACTORS

ORACLE_VERSION = "score_oracle_v1"  # chord parsing follows data.CHORD_VOCABULARY
MIN_EVENTS = 4  # intervals / IOI ratios / chord tokens needed for a defined score
ONSET_GROUP = .03  # seconds; simultaneous onsets inside this window form one event


def chord_family(chord):
    """(root pitch class, triad family name) or None for N/unknown; same parser as training labels."""
    parsed = parse_chord(chord)
    if parsed is None or parsed[0] >= NO_CHORD_ROOT:
        return None
    return parsed[0], CHORD_QUALITIES[parsed[1]]


def chord_tone_set(chord):
    parsed = parse_chord(chord)
    if parsed is None or parsed[0] >= NO_CHORD_ROOT:
        return set()
    return {(parsed[0]+d) % 12 for d in QUALITY_TONES[parsed[1]]}


def line(notes, highest=True):
    """Monophonic reduction: one note per onset group (skyline or bassline)."""
    events = []
    for n in sorted(notes, key=lambda n: (n["start"], -n["pitch"] if highest else n["pitch"])):
        if events and n["start"]-events[-1]["start"] < ONSET_GROUP:
            continue
        events.append(n)
    return events


def bass_notes(record):
    if record.get("bass"):
        return line(record["bass"], highest=False)
    if record.get("accompaniment_source") == "piano_accompaniment_low_register_derived" and record.get("accompaniment"):
        return line(record["accompaniment"], highest=False)
    return []


def local_align(x, y, sim, gap=-1.):
    """Smith-Waterman. Returns (best score, aligned index pairs of that local alignment)."""
    n, m = len(x), len(y)
    if not n or not m:
        return 0., []
    h = [[0.]*(m+1) for _ in range(n+1)]
    best, at = 0., (0, 0)
    for i in range(1, n+1):
        hi, hp, xi = h[i], h[i-1], x[i-1]
        for j in range(1, m+1):
            v = max(0., hp[j-1]+sim(xi, y[j-1]), hp[j]+gap, hi[j-1]+gap)
            hi[j] = v
            if v > best:
                best, at = v, (i, j)
    pairs, (i, j) = [], at
    while i > 0 and j > 0 and h[i][j] > 0:
        if abs(h[i][j]-(h[i-1][j-1]+sim(x[i-1], y[j-1]))) < 1e-9:
            pairs.append((i-1, j-1)); i, j = i-1, j-1
        elif abs(h[i][j]-(h[i-1][j]+gap)) < 1e-9:
            i -= 1
        else:
            j -= 1
    return best, pairs[::-1]


def _interval_sim(a, b):
    if a == b:
        return 1.
    if abs(a-b) == 1 and (a > 0) == (b > 0):
        return .25  # same direction, off by a semitone (e.g. major/minor third)
    return -1.


def _ioi_sim(a, b):
    return 1. if abs(a-b) <= .2 else -1.  # log2 IOI ratio tolerance ~15%


def _result(score, n_a, n_b, pairs=None, **extra):
    shortest = min(n_a, n_b)
    if shortest < MIN_EVENTS:
        return dict(score=None, reason="too_few_events", events_a=n_a, events_b=n_b)
    out = dict(score=round(min(1., max(0., score/shortest)), 4), events_a=n_a, events_b=n_b)
    if pairs is not None:
        out.update(aligned=len(pairs), coverage_a=round(len(pairs)/n_a, 4), coverage_b=round(len(pairs)/n_b, 4))
    out.update(extra)
    return out


def _candidate_shifts(a, b, keep=5):
    """Most frequent pitch differences between the two lines: the plausible transpositions."""
    import numpy as np
    diffs = (np.asarray(b)[None, :]-np.asarray(a)[:, None]).ravel()
    values, counts = np.unique(diffs, return_counts=True)
    return [int(v) for v in values[np.argsort(-counts, kind="stable")][:keep]]


def _pitch_sim(a, b):
    d = abs(a-b)
    return 1. if d == 0 else .5 if d == 12 else -1.


def interval_similarity(notes_a, notes_b):
    """Transposition-invariant melody/bass similarity with note time anchors.

    ``score`` aligns notes after the best of the most frequent transpositions,
    so one replaced note costs one mismatch. ``interval_score`` aligns successive
    intervals instead (one replaced note breaks two intervals) and is kept as a
    stricter detail.
    """
    a, b = [n["pitch"] for n in notes_a], [n["pitch"] for n in notes_b]
    if min(len(a), len(b)) <= MIN_EVENTS:
        return _result(0., max(0, len(a)-1), max(0, len(b)-1))
    best, best_shift, best_pairs = -1., 0, []
    for shift in _candidate_shifts(a, b):
        score, pairs = local_align(a, [p-shift for p in b], _pitch_sim)
        if score > best:
            best, best_shift, best_pairs = score, shift, pairs
    ia, ib = [q-p for p, q in zip(a, a[1:])], [q-p for p, q in zip(b, b[1:])]
    interval_score, _ = local_align(ia, ib, _interval_sim)
    anchors = [(round(notes_a[i]["start"], 3), round(notes_b[j]["start"], 3)) for i, j in best_pairs]
    return _result(best, len(a), len(b), best_pairs, transposition=best_shift,
                   interval_score=round(min(1., max(0., interval_score/min(len(ia), len(ib)))), 4),
                   anchors=anchors)


def _ioi_ratios(notes):
    import math
    onsets = [n["start"] for n in notes]
    ioi = [q-p for p, q in zip(onsets, onsets[1:]) if q-p > 1e-3]
    return [math.log2(q/p) for p, q in zip(ioi, ioi[1:])]


def rhythm_similarity(notes_a, notes_b):
    """Tempo-invariant: aligns successive inter-onset-interval ratios."""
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
    """Chord-sequence alignment, best over the 12 transpositions (key-invariant)."""
    ta, tb = chord_tokens(record_a), chord_tokens(record_b)
    def sim(x, y):
        return 1. if x == y else .5 if x[0] == y[0] else -1.
    best, best_shift, best_pairs = 0., 0, []
    for shift in range(12):
        shifted = [((r-shift) % 12, q) for r, q in tb]
        score, pairs = local_align(ta, shifted, sim)
        if score > best:
            best, best_shift, best_pairs = score, shift, pairs
    return _result(best, len(ta), len(tb), best_pairs, transposition=best_shift)


def factor_similarity(record_a, record_b):
    """Measured per-factor similarity between two annotated scores (FACTORS order)."""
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
    return dict(version=ORACLE_VERSION, factors=out,
                scores={k: v["score"] for k, v in out.items()})


def cutoffs_from_null(null_scores, negative_q=90, positive_q=99, positive_floor=.5, margin=.1, min_null=20):
    """Per-factor target cut-offs from oracle scores of unrelated pairs of one corpus.

    A pair is a negative only if it is no more similar than ``negative_q`` % of
    unrelated pairs, and a positive only above ``positive_q`` % of them (and at
    least ``positive_floor``). Everything between is masked. Commonness is
    therefore corpus-relative: shared pop progressions do not become positives.
    """
    import numpy as np
    out = {}
    for factor in FACTORS:
        values = [v for v in null_scores.get(factor, []) if v is not None]
        if len(values) < min_null:
            out[factor] = None  # not estimable in this corpus: targets for this factor stay masked
            continue
        negative = float(np.percentile(values, negative_q))
        positive = max(positive_floor, float(np.percentile(values, positive_q)), negative+margin)
        out[factor] = dict(negative_max=round(negative, 4), positive_min=round(min(1., positive), 4),
                           null_n=len(values), negative_q=negative_q, positive_q=positive_q)
    return out
