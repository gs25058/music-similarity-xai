import numpy as np

from src.compare import compare_songs


class FakeBackend:
    name = "fake"
    supported = ("pitch_intervals",)
    cyclic_factors = ("pitch_intervals",)

    def metadata(self):
        return {}


def song(profiles):
    windows = []
    for i, v in enumerate(profiles):
        v = np.asarray(v, float)
        windows.append(dict(start=5.*i, end=5.*i+10, actual_duration=10., padded_duration=10.,
                            embeddings={"pitch_intervals": v/np.linalg.norm(v)}, music_information={}))
    return dict(path="x", duration=5.*len(profiles)+5, windows=windows, structure={"segments": [], "status": "unavailable"})


def test_transposed_profile_scores_one_and_reports_shift():
    c_major = np.zeros(12)
    c_major[[0, 2, 4, 5, 7, 9, 11]] = [3, 1, 2, 1, 3, 1, 1]
    d_major = np.roll(c_major, 2)  # same melody two semitones up
    out = compare_songs(song([c_major]), song([d_major]), FakeBackend(), threshold=.5)
    assert abs(out["matrix_maxima"]["pitch_intervals"]-1) < 1e-6
    factor = out["evidence"][0]["factors"]["pitch_intervals"]
    assert factor["b_shift_semitones"] == -2 and factor["comparison"] == "max_over_12_pitch_class_shifts"


def test_without_cyclic_factor_transposition_lowers_score():
    class Plain(FakeBackend):
        cyclic_factors = ()
    c_major = np.zeros(12)
    c_major[[0, 4, 7]] = 1
    out = compare_songs(song([c_major]), song([np.roll(c_major, 1)]), Plain(), threshold=-1)
    assert out["matrix_maxima"]["pitch_intervals"] < .5


def test_equivariant_encoder_rolls_with_input_and_shift_score_is_invariant():
    import torch
    from src.melody_encoder import EquivariantMelodyEncoder, fold_pitch_classes, shift_similarity
    torch.manual_seed(0)
    enc = EquivariantMelodyEncoder().eval()
    prob = torch.softmax(torch.randn(2, 40, 85), -1)
    pc, valid = fold_pitch_classes(prob), torch.ones(2, 40, dtype=torch.bool)
    with torch.no_grad():
        z, z3 = enc(pc, valid), enc(torch.roll(pc, 3, -1), valid)
        assert torch.allclose(torch.roll(z, 3, -1), z3, atol=1e-5)
        best, shift = shift_similarity(z[:1], z3[:1])
    assert abs(float(best)-1) < 1e-5 and int(shift) == -3
    assert torch.allclose(pc.sum(-1), 1-prob[..., 84], atol=1e-5)


def test_note_alignment_reports_shift_pairs_and_tempo():
    from src.melody_alignment import align_melody
    tune = [60, 62, 64, 65, 67, 65, 64, 62, 60, 67]
    a = [dict(start=1+.5*i, end=1.4+.5*i, pitch=p) for i, p in enumerate(tune)]
    b = [dict(start=20+.25*i, end=20.2+.25*i, pitch=p-3) for i, p in enumerate(tune)]  # 3 down, twice as fast
    b += [dict(start=10+.3*i, end=10.2+.3*i, pitch=40+7*i % 12) for i in range(6)]       # unrelated notes elsewhere
    r = align_melody(a, b, dict(start=0, end=10), dict(start=19, end=30))
    assert r["status"] == "aligned" and r["transposition_semitones"] == -3
    assert r["aligned_notes"] == len(tune) and r["exact_after_shift"] == len(tune)
    assert abs(r["tempo_ratio_b_over_a"]-.5) < 1e-6 and r["span_b"]["start"] == 20
    assert r["note_pairs"][0]["a_pitch"] == "C4" and r["note_pairs"][0]["b_pitch"] == "A3"
    assert "3반음 낮게" in r["summary_ko"] and r["same_pitch_class_after_shift"] == len(tune)
    assert align_melody(a[:3], b, None, None)["status"] == "insufficient_notes"
