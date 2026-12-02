"""Note-level melody alignment evidence: which note of B answers which note of A, after how many semitones.

Input are note sequences (e.g. basic-pitch transcriptions of separated vocals). The score
oracle's transposition-aware Smith-Waterman alignment (score_oracle.interval_similarity's
pitch alignment) is applied inside the two evidence intervals. The output is meant for the
evidence table that the Korean explanation model reads: transposition, matched note pairs
with times and pitch names, spans, tempo ratio and coverage. Notes are automatic
transcriptions, so every field is a silver observation, not ground truth.
"""
import numpy as np

from .score_oracle import MIN_EVENTS, local_align

NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def pitch_name(midi):
    return f"{NAMES[int(midi) % 12]}{int(midi)//12-1}"


def melody_line(notes, onset_group=.03):
    """Monophonic reduction: the highest note of each onset group."""
    out = []
    for n in sorted(notes, key=lambda n: (n["start"], -n["pitch"])):
        if out and n["start"]-out[-1]["start"] < onset_group:
            continue
        out.append(n)
    return out


def _pc_sim(x, y):
    """Pitch-class match: octave errors of automatic transcription do not break the alignment."""
    return 1. if (x-y) % 12 == 0 else -1.


def inside(notes, interval):
    if interval is None:
        return list(notes)
    return [n for n in notes if interval["start"] <= n["start"] < interval["end"]]


def align_melody(notes_a, notes_b, interval_a=None, interval_b=None, max_pairs=32):
    a = melody_line(inside(notes_a, interval_a))
    b = melody_line(inside(notes_b, interval_b))
    base = dict(source="automatic_transcription_silver_not_ground_truth",
                method="smith_waterman_pitch_class_alignment_best_of_12_shifts_octave_agnostic",
                notes_a=len(a), notes_b=len(b))
    if min(len(a), len(b)) <= MIN_EVENTS:
        return dict(base, status="insufficient_notes")
    pa, pb = [n["pitch"] for n in a], [n["pitch"] for n in b]
    best, shift, pairs = -1., 0, []
    for s in range(-5, 7):  # B = A + s semitones (pitch class; octave not asserted)
        score, p = local_align(pa, [q-s for q in pb], _pc_sim)
        if score > best:
            best, shift, pairs = score, s, p
    if not pairs:
        return dict(base, status="no_alignment")
    ta = np.array([a[i]["start"] for i, _ in pairs])
    tb = np.array([b[j]["start"] for _, j in pairs])
    tempo = float(np.polyfit(ta, tb, 1)[0]) if len(pairs) >= 3 and np.ptp(ta) > 0 else None
    exact = [pb[j]-shift == pa[i] for i, j in pairs]  # same pitch, octave included
    note_pairs = [dict(a_time=round(a[i]["start"], 2), a_pitch=pitch_name(pa[i]), b_time=round(b[j]["start"], 2),
                       b_pitch=pitch_name(pb[j]), same_after_shift=bool(e)) for (i, j), e in zip(pairs, exact)]
    span_a = dict(start=round(float(ta.min()), 2), end=round(float(a[pairs[-1][0]]["end"]), 2))
    span_b = dict(start=round(float(tb.min()), 2), end=round(float(b[pairs[-1][1]]["end"]), 2))
    shortest = min(len(a), len(b))
    out = dict(base, status="aligned", transposition_semitones=int(shift),
               score=round(min(1., max(0., best/shortest)), 4), aligned_notes=len(pairs),
               exact_after_shift=int(sum(exact)), same_pitch_class_after_shift=int(sum((pb[j]-shift-pa[i]) % 12 == 0 for i, j in pairs)), coverage_a=round(len(pairs)/len(a), 3), coverage_b=round(len(pairs)/len(b), 3),
               span_a=span_a, span_b=span_b, tempo_ratio_b_over_a=None if tempo is None else round(tempo, 3),
               note_pairs=note_pairs[:max_pairs], note_pairs_truncated=len(note_pairs) > max_pairs)
    out["summary_ko"] = summary_ko(out)
    return out


def summary_ko(r):
    """One Korean sentence that restates only the fields above (for the evidence table)."""
    s = r["transposition_semitones"]
    move = "같은 음높이에서" if s == 0 else f"B가 A보다 {abs(s)}반음 {'높게' if s > 0 else '낮게'} 옮겨진 상태로"
    return (f"{move} A {r['span_a']['start']}–{r['span_a']['end']}초의 가락 음 {r['notes_a']}개 중 "
            f"{r['aligned_notes']}개가 B {r['span_b']['start']}–{r['span_b']['end']}초의 음과 순서대로 대응하며, "
            f"그중 {r['same_pitch_class_after_shift']}개는 옮긴 뒤 같은 음이름입니다(자동 전사 기준, 옥타브는 따지지 않음).")
