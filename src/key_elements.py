"""Measured inputs for judging whether a matched passage is a key element (not a similarity score).

salience     how often the passage recurs in its own song (self-similarity) and how much of the song
             the recurrences cover; section label only if a structure analysis is supplied
rarity       how rare the passage's interval n-grams are in a melody corpus (smoothed -log2 share)
combination  which of melody / rhythm / harmony exceed the 95th percentile of unrelated windows

These describe evidence for a human or the explanation model to weigh; they do not decide
infringement, and automatic transcription and separation errors propagate into them.
"""
import collections
import math

import numpy as np

NGRAM = 4  # successive intervals (5 notes)


def track_to_notes(midi, confidence, fps=20, threshold=.5, min_frames=2):
    """Monophonic pitch track -> notes: runs of the same rounded pitch at or above the confidence."""
    notes, start, pitch = [], None, None
    voiced = np.isfinite(midi) & (confidence >= threshold)
    rounded = np.where(voiced, np.round(np.nan_to_num(midi)), -1).astype(int)
    for i in range(len(rounded)+1):
        value = rounded[i] if i < len(rounded) else -1
        if value != pitch:
            if pitch is not None and pitch >= 0 and i-start >= min_frames:
                notes.append(dict(start=start/fps, end=i/fps, pitch=int(pitch)))
            start, pitch = i, value
    return notes


def contour_class(step):
    """Coarse step class: -2 leap down, -1 step down, 1 step up, 2 leap up (a step is 1-2 semitones)."""
    return (2 if abs(step) > 2 else 1)*(1 if step > 0 else -1)


def interval_ngrams(notes, n=NGRAM, alphabet="interval"):
    """Transposition-invariant melodic n-grams; octave leaps are folded to pitch-class steps in -5..6.

    alphabet "interval" keeps the folded semitone step, "contour" only its direction and step/leap.
    """
    pitches = [x["pitch"] for x in sorted(notes, key=lambda x: x["start"])]
    steps = [((b-a+5) % 12)-5 for a, b in zip(pitches, pitches[1:]) if b != a]
    steps = [s for s in steps if s != 0]
    if alphabet == "contour":
        steps = [contour_class(s) for s in steps]
    return [tuple(steps[i:i+n]) for i in range(len(steps)-n+1)]


class NgramCorpus:
    """Interval n-gram counts over many melodies (document frequency: one count per melody)."""
    def __init__(self, n=NGRAM, alphabet="interval"):
        self.n, self.alphabet, self.df, self.documents = n, alphabet, collections.Counter(), 0

    def add(self, notes):
        grams = set(interval_ngrams(notes, self.n, self.alphabet))
        if grams:
            self.df.update(grams)
            self.documents += 1

    def rarity(self, notes):
        grams = interval_ngrams(notes, self.n, self.alphabet)
        if not grams or not self.documents:
            return dict(status="unavailable", ngrams=len(grams))
        surprise = [-math.log2((self.df[g]+.5)/(self.documents+1)) for g in grams]
        return dict(status="available", ngrams=len(grams), mean_surprise_bits=round(float(np.mean(surprise)), 3),
                    max_surprise_bits=round(float(np.max(surprise)), 3), unseen_share=round(float(np.mean([self.df[g] == 0 for g in grams])), 3),
                    corpus_melodies=self.documents)


def salience(self_similarity, index, starts, window, threshold=.5, exclude=10., song_seconds=None, sections=None, interval=None):
    """Recurrences of window ``index`` in its own song from a row of the self-similarity matrix.

    Recurrences are local maxima >= threshold at least ``exclude`` seconds apart and away from the window.
    """
    row = np.asarray(self_similarity[index], float)
    order = [j for j in np.argsort(row)[::-1] if row[j] >= threshold]
    kept = []
    for j in order:
        if abs(starts[j]-starts[index]) < exclude or any(abs(starts[j]-starts[k]) < exclude for k in kept):
            continue
        kept.append(int(j))
    covered = window*(1+len(kept))
    total = song_seconds if song_seconds else float(starts[-1]+window)
    label = None
    if sections and interval:
        overlaps = [(min(s["end"], interval["end"])-max(s["start"], interval["start"]), s.get("label")) for s in sections]
        best = max(overlaps, default=(0, None))
        label = best[1] if best[0] > 0 else None
    return dict(repetitions=len(kept), repetition_starts=[round(float(starts[k]), 1) for k in sorted(kept)],
                song_share=round(min(1., covered/total), 3), section_label=label,
                section_source="structure_analysis" if label else "unavailable")


def combination(scores, thresholds):
    """scores/thresholds: {factor: value}; a factor counts when it exceeds its unrelated-window q95."""
    above = {f: bool(scores[f] >= thresholds[f]) for f in scores if f in thresholds and scores[f] is not None}
    return dict(factors_above_unrelated_q95=sorted(f for f, v in above.items() if v), tested=sorted(above), count=sum(above.values()))


def describe_ko(segment):
    """One Korean line that restates the measured values (no verdict)."""
    s, r, c = segment["salience"], segment["rarity"], segment["combination"]
    parts = [f"A 곡에서 {s['repetitions']}회 더 반복되고 곡의 약 {round(100*s['song_share'])}%를 차지합니다"]
    if s["section_label"]:
        parts.append(f"구조 분석 라벨은 {s['section_label']}입니다")
    if r["status"] == "available":
        parts.append(f"음정 {NGRAM}-gram의 평균 희소성은 말뭉치 기준 {r['mean_surprise_bits']}비트입니다")
    else:
        parts.append("희소성은 음이 적어 계산하지 못했습니다")
    parts.append(f"무관한 곡 기준을 넘은 요소는 {', '.join(c['factors_above_unrelated_q95']) or '없음'}입니다")
    return "; ".join(parts)+"."
