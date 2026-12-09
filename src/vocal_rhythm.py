"""Rhythm of a vocal line from its note onsets (inter-onset intervals), for the vocal route.

The rhythm head was trained on piano renderings of the mixture; a separated, transcribed vocal is
what the melody route compares, so the rhythm evidence is taken from the same notes. Successive
IOI ratios (log2) are tempo invariant; two windows are compared by a local alignment of their ratio
sequences, normalised by the shorter sequence. Constants are fixed, not tuned on SMP.
"""
import numpy as np

MATCH_TOL = .25   # |log2 ratio| difference counted as the same rhythmic step (about 19 %)
MIN_IOI = .08     # s; shorter gaps are transcription splits (vibrato, pitch wobble), merged
GAP = 1.


def onsets(notes, min_ioi=MIN_IOI):
    t = sorted(x["start"] for x in notes)
    out = []
    for x in t:
        if not out or x-out[-1] >= min_ioi:
            out.append(x)
    return np.asarray(out, float)


def ioi_ratios(notes):
    o = onsets(notes)
    ioi = np.diff(o)
    ioi = ioi[ioi > 0]
    if len(ioi) < 2:
        return np.zeros(0)
    return np.log2(ioi[1:]/ioi[:-1])


def ratio_alignment(r1, r2, tol=MATCH_TOL, gap=GAP):
    """Local alignment score of two log-ratio sequences / length of the shorter (0..1); None if too short."""
    n, m = len(r1), len(r2)
    if min(n, m) < 4:
        return None
    match = np.where(np.abs(r1[:, None]-r2[None, :]) <= tol, 1., -1.)
    h = np.zeros((n+1, m+1))
    for i in range(1, n+1):
        for j in range(1, m+1):
            h[i, j] = max(0., h[i-1, j-1]+match[i-1, j-1], h[i-1, j]-gap, h[i, j-1]-gap)
    return float(h.max()/min(n, m))
