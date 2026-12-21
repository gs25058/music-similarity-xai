import collections

import numpy as np
import pytest

from src.data import transform
from src.features import FACTORS
from src.plagiarism_ops import FAMILIES, OPERATORS, apply_recipe, strength_ladder
from src.score_oracle import factor_similarity, interval_similarity, local_align
from src.synthetic import chord_pitch_classes, compose, estimate_scale, hard_negative, hard_negative_legacy, prepare_synthetic
from src.train import audit_manifest

ONES = {f: 1.0 for f in FACTORS}


def test_oracle_is_invariant_to_transposition_tempo_and_timbre():
    r = compose(0)
    assert factor_similarity(r, r)["scores"] == ONES
    for variant in (transform(r, transpose=3), transform(r, transpose=-5), transform(r, tempo=1.15),
                    transform(r, instrument=True)):
        assert factor_similarity(r, variant)["scores"] == ONES


def test_oracle_marks_unobservable_factors_as_none():
    r = compose(0)
    empty = {**r, "melody": [], "chords": [], "bass": [], "accompaniment": []}
    scores = factor_similarity(r, empty)["scores"]
    assert scores == {f: None for f in FACTORS}


def test_local_alignment_finds_embedded_copy():
    motif = [2, -1, 3, -2, 2, 2]
    score, pairs = local_align([5, 5]+motif+[-7], [0, 9]+motif, lambda a, b: 1. if a == b else -1.)
    assert score == len(motif)
    assert [i for i, _ in pairs] == list(range(2, 2+len(motif)))


def test_melody_score_anchors_map_note_times():
    r = compose(1)
    shifted = transform(r, tempo=.5)  # twice as slow
    result = interval_similarity(sorted(r["melody"], key=lambda n: n["start"]),
                                 sorted(shifted["melody"], key=lambda n: n["start"]))
    assert result["score"] == 1.0
    assert all(b == pytest.approx(2*a, abs=1e-2) for a, b in result["anchors"])


def test_legacy_hard_negative_is_reproducible_and_identical_across_records():
    # Kept only for frozen experiments; this documents the defect it had.
    melodies = {tuple(n["pitch"] for n in hard_negative_legacy(compose(i))["melody"][:12]) for i in range(4)}
    assert melodies == {(61, 68, 75, 76, 66, 73, 74, 64, 71, 72, 62, 69)}


def test_hard_negative_is_record_specific_chord_consistent_and_measured():
    seen = set()
    for i in range(12):
        r = compose(i)
        h = hard_negative(r)
        assert h == hard_negative(r)  # deterministic
        seen.add(tuple(n["pitch"] for n in h["melody"]))
        assert [(n["start"], n["end"]) for n in h["melody"]] == [(n["start"], n["end"]) for n in sorted(r["melody"], key=lambda n: n["start"])]
        assert h["chords"] == r["chords"] and h["bass"] == r["bass"]
        scale = estimate_scale(r)  # strong beats may use a chord tone outside the scale
        assert all(n["pitch"] % 12 in scale | chord_pitch_classes(r, n["start"]) for n in h["melody"])
        scores = factor_similarity(r, h)["scores"]
        assert scores["rhythm"] == scores["harmony"] == scores["accompaniment_bass"] == 1.0
        assert h["transform"]["oracle"]["met"]
        assert scores["pitch_intervals"] == h["transform"]["oracle"]["pitch_intervals"] <= .15
    assert len(seen) == 12


def test_every_operator_is_identity_at_zero_and_deterministic():
    r = compose(2)
    for op in OPERATORS:
        assert factor_similarity(r, apply_recipe(r, [dict(op=op, strength=0.)]))["scores"] == ONES
        a = apply_recipe(r, [dict(op=op, strength=.6)], seed=7)
        assert a == apply_recipe(r, [dict(op=op, strength=.6)], seed=7)
    with pytest.raises(ValueError):
        apply_recipe(r, [dict(op="nope", strength=.5)])
    with pytest.raises(ValueError):
        apply_recipe(r, [dict(op="pitch_substitution", strength=1.5)])


@pytest.mark.parametrize("op,factor", [("pitch_substitution", "pitch_intervals"),
                                       ("weak_beat_substitution", "pitch_intervals"),
                                       ("rhythm_variation", "rhythm")])
def test_strength_ladder_lowers_the_targeted_factor_on_average(op, factor):
    means = np.mean([[o["scores"][factor] for _, _, o in strength_ladder(compose(i), op, seed=s)]
                     for i in range(8) for s in range(2)], axis=0)
    assert all(a >= b-.03 for a, b in zip(means, means[1:]))  # may flatten at the unrelated floor
    assert means[0] > .6 and means[-1] < means[0]-.3


def test_pitch_only_and_rhythm_only_operators_leave_the_other_factor_intact():
    r = compose(3)
    assert factor_similarity(r, apply_recipe(r, [dict(op="pitch_substitution", strength=.8)]))["scores"]["rhythm"] == 1.0
    assert factor_similarity(r, apply_recipe(r, [dict(op="rhythm_variation", strength=.8)]))["scores"]["pitch_intervals"] == 1.0


def test_synthetic_manifest_with_disguises_holds_out_family_and_masks_ambiguity(tmp_path):
    manifest = prepare_synthetic(tmp_path, originals=6, disguise_levels=[.2, .9], heldout_family="melody_timing")
    audit_manifest(manifest)
    assert all("oracle" in p for p in manifest["pairs"])
    disguises = [p for p in manifest["pairs"] if p["kind"] == "disguise"]
    assert len(disguises) == 12
    timing_ops = set(FAMILIES["melody_timing"])
    for p in disguises:
        ops = {s["op"] for s in p["truth"]["recipe"]["recipe"]}
        if p["split"] != "test":
            assert not ops & timing_ops
        scores = p["oracle"]["scores"]
        for f in FACTORS:
            target = p["targets"][f]
            if scores[f] is None:
                assert target is None
            elif .25 < scores[f] < .5:
                assert target is None
        if p["truth"]["recipe"]["transpose"]:
            assert p["targets"]["harmony"] is None
    counts = collections.Counter(p["kind"] for p in manifest["pairs"])
    per_split = collections.Counter(manifest["split_originals"].values())
    assert counts["hard_negative"] == 6
    assert counts["different_original"] == sum(n for n in per_split.values() if n > 1)
    with pytest.raises(ValueError, match="family"):
        prepare_synthetic(tmp_path/"bad", originals=6, disguise_levels=[.5], heldout_family="nope")


def test_chord_family_keeps_sevenths_sus_and_inversions():
    from src.score_oracle import chord_family
    assert chord_family(dict(symbol="A:min7")) == (9, "min")
    assert chord_family(dict(symbol="G:7/b7")) == (7, "maj")
    assert chord_family(dict(symbol="F#:hdim7")) == (6, "dim")
    assert chord_family(dict(symbol="Bb:sus4(b7)")) == (10, "sus4")
    assert chord_family(dict(symbol="N")) is None
    assert chord_family(dict(root=2, quality=1)) == (2, "min")


def test_cutoffs_from_null_are_corpus_relative_and_mask_unobservable_factors():
    from src.score_oracle import cutoffs_from_null
    from src.synthetic import oracle_targets
    rng = np.random.default_rng(0)
    null = dict(pitch_intervals=list(rng.uniform(0, .3, 200)), rhythm=list(rng.uniform(0, .9, 200)),
                harmony=list(rng.uniform(.3, .95, 200)), accompaniment_bass=[None]*200)
    cut = cutoffs_from_null(null)
    assert cut["accompaniment_bass"] is None
    assert cut["harmony"]["positive_min"] > .9 and cut["pitch_intervals"]["positive_min"] == .5
    assert all(c["positive_min"] >= c["negative_max"]+.1 for c in cut.values() if c)
    oracle = dict(scores=dict(pitch_intervals=.6, rhythm=.6, harmony=.6, accompaniment_bass=.9))
    assert oracle_targets(oracle, cut) == [1, 0, 0, None]  # 0.6 rhythm/harmony is ordinary in this corpus


def test_known_duplicate_is_pinned_to_its_canonical_split():
    from src.data import apply_duplicate_groups
    moved = apply_duplicate_groups({"pop909_017": "test", "pop909_018": "train", "pop909_001": "train"})
    assert moved == {"pop909_017": "test", "pop909_018": "test", "pop909_001": "train"}


def _song(sid, roots, melody_pitches, split="train"):
    chords = [dict(start=2.*i, end=2.*i+2, root=r, quality=0) for i, r in enumerate(roots)]
    melody = [dict(start=.5*k, end=.5*k+.4, pitch=int(p), velocity=90) for k, p in enumerate(melody_pitches)]
    return dict(original_id=sid, split=split, duration=2.*len(roots), melody=melody, accompaniment=[],
                bass=[], bridge=[], beats=[.5*k for k in range(4*len(roots))], chords=chords, structure=[])


def test_miner_separates_negatives_from_shared_melodies_and_respects_split():
    from src.hard_negative_mining import mine_shared_progressions
    roots = [0, 7, 9, 5, 0, 7, 9, 5]
    rng = np.random.default_rng(1)
    tune = 60+rng.integers(0, 12, 32)
    a = _song("a", roots, tune)
    b = _song("b", [(r+2) % 12 for r in roots], 60+rng.integers(0, 12, 32))  # same progression, new key, new tune
    c = _song("c", [(r+5) % 12 for r in roots], tune+5)                    # same progression and same tune
    d = _song("d", roots, 60+rng.integers(0, 12, 32), split="test")       # other split: never paired
    split = {s["original_id"]: s["split"] for s in (a, b, c, d)}
    mined = mine_shared_progressions([a, b, c, d], split, n=8, melody_negative_max=.4, melody_shared_min=.5)
    neg = {tuple(sorted((x["a"]["original_id"], x["b"]["original_id"]))) for x in mined["negatives"]}
    shared = {tuple(sorted((x["a"]["original_id"], x["b"]["original_id"]))) for x in mined["melody_also_shared"]}
    assert ("a", "c") in shared and ("a", "c") not in neg
    assert ("a", "b") in neg
    assert not any("d" in p for p in neg | shared)
    assert all(x["oracle"]["scores"]["harmony"] == 1.0 for x in mined["negatives"])


def test_chord_vocabulary_v2_labels_sus_and_keeps_note_chroma_for_reduced_chords():
    from src.data import NO_CHORD_QUALITY, chord_classes, frame_labels, parse_chord
    assert chord_classes(dict(symbol="D:sus2")) == (2, 4)
    assert chord_classes(dict(symbol="A:min7")) == (9, 1)
    assert chord_classes(dict(symbol="N")) == (12, NO_CHORD_QUALITY)
    assert parse_chord(dict(symbol="A:min7"))[2] and not parse_chord(dict(symbol="A:min"))[2]
    piano = [dict(start=0., end=2., pitch=p, velocity=80) for p in (57, 60, 64, 67)]  # A C E G = Am7
    record = dict(melody=[], accompaniment=piano, bass=[], beats=[], accompaniment_source="unavailable")
    valid = np.ones(40, bool)
    seventh = frame_labels({**record, "chords": [dict(start=0., end=2., symbol="A:min7")]}, 0, 40, valid)
    triad = frame_labels({**record, "chords": [dict(start=0., end=2., symbol="A:min")]}, 0, 40, valid)
    assert seventh["chord_quality_mask"].all() and (seventh["chord_quality"] == 1).all()
    assert seventh["chroma"][0, 7] == 1  # G (the 7th) survives: note-based chroma
    assert triad["chroma"][0, 7] == 0    # exact triad: template chroma A C E only


def test_model_head_matches_vocabulary_and_old_checkpoints_are_rejected(tmp_path):
    import torch
    from src.data import CHORD_QUALITIES
    from src.model import OUTPUTS, FactorModel, LearnedBackend
    assert OUTPUTS["harmony"]["chord_quality"] == len(CHORD_QUALITIES)+1
    model = FactorModel()
    old = dict(config=model.config, state_dict=model.state_dict(), metadata=dict(backbone="dsp"))
    torch.save(old, tmp_path/"old.pt")
    with pytest.raises(ValueError, match="chord vocabulary"):
        LearnedBackend(tmp_path/"old.pt")
    legacy = FactorModel(chord_quality_classes=5)
    torch.save(dict(config={k: v for k, v in legacy.config.items() if k != "chord_quality_classes"},
                    state_dict=legacy.state_dict(), metadata=dict(backbone="dsp")), tmp_path/"v1.pt")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MUSIC_XAI_ALLOW_LEGACY_CHORDS", "1")
        backend = LearnedBackend(tmp_path/"v1.pt")
        assert backend.metadata()["training"]["chord_vocabulary"].startswith("v1_legacy")
        with pytest.raises(ValueError):  # the opt-in never applies to a different *declared* vocabulary
            torch.save(dict(old, metadata=dict(backbone="dsp", chord_vocabulary="v9")), tmp_path/"v9.pt")
            LearnedBackend(tmp_path/"v9.pt")


def test_controlled_negative_v2_changes_only_its_factor_and_stays_in_key():
    from src.controlled_negatives import controlled_negative_v2, donor_pool, map_pitch
    assert map_pitch(64, (0, "maj"), (9, "min")) == 60  # E (3rd of C) -> C (3rd of Am), nearest octave
    assert map_pitch(67, (0, "maj"), (5, "maj")) % 12 == 0  # G (5th of C) -> C (5th of F)
    records = []
    for i in range(6):
        r = compose(i)
        r["split"] = "train"
        r["accompaniment_source"] = "synthetic_explicit_bass_score"
        records.append(r)
    donors = donor_pool(records)["train"]
    crop = records[0]
    for factor in ("rhythm", "harmony", "accompaniment_bass"):
        v = controlled_negative_v2(crop, factor, donors, crop["original_id"], seed=3, name="x")
        assert v is not None and v == controlled_negative_v2(crop, factor, donors, crop["original_id"], seed=3, name="x")
        scores = factor_similarity(crop, v)["scores"]
        assert scores[factor] < 1.0
        untouched = {"rhythm": ("pitch_intervals", "harmony", "accompaniment_bass"),
                     "harmony": ("pitch_intervals", "rhythm"),
                     "accompaniment_bass": ("pitch_intervals", "rhythm", "harmony")}[factor]
        assert all(scores[f] == 1.0 for f in untouched), (factor, scores)
    reharm = controlled_negative_v2(crop, "harmony", donors, crop["original_id"], seed=3, name="x")
    assert reharm["transform"]["donor"]["original_id"] != crop["original_id"]
    assert all(c["source"] == "reharmonized_donor_progression" for c in reharm["chords"])


def test_render_policy_decorrelates_timbre_from_label_and_holds_out_test_soundfont():
    from src.data import variant_spec
    from src.render import HELD_OUT, Renderer
    osc = Renderer("oscillator")
    assert osc.spec_for("x", "train") is None and variant_spec(osc, {}, "x", "train", "transpose") is None
    pytest.importorskip("pretty_midi")
    import shutil
    if shutil.which("fluidsynth") is None:
        pytest.skip("fluidsynth CLI not installed")
    fs = Renderer("fluidsynth", seed=1)
    base = dict(render=fs.spec_for("song", "train"))
    assert base["render"]["soundfont"] == HELD_OUT["train"] != HELD_OUT["test"]
    assert fs.spec_for("song", "test")["soundfont"] == HELD_OUT["test"]
    for kind in ("transpose", "tempo", "instrument"):
        assert variant_spec(fs, base, "song_"+kind, "train", kind)["programs"]["melody"] != base["render"]["programs"]["melody"]
    for kind in ("hard_negative", "rhythm_negative", "harmony_negative"):
        assert variant_spec(fs, base, "song_"+kind, "train", kind) == base["render"]
    assert fs.spec_for("song", "train") == base["render"]  # deterministic by name


def test_fluidsynth_render_keeps_score_timeline(tmp_path):
    import shutil
    import soundfile as sf
    if shutil.which("fluidsynth") is None:
        pytest.skip("fluidsynth CLI not installed")
    from src.data import materialize_record
    from src.render import Renderer
    fs = Renderer("fluidsynth")
    r = compose(0)
    item = materialize_record(r, tmp_path, "x", fs, fs.spec_for("x", "train"))
    audio, sr = sf.read(item["audio"])
    assert sr == 24000 and len(audio) == round(r["duration"]*sr) and np.abs(audio).max() > .1
    assert item["render"]["soundfont"] == "fluidr3"


def test_flac_holds_the_same_samples_as_wav_and_wav_bytes_are_unchanged(tmp_path):
    import io
    import soundfile as sf
    from src.data import materialize_record, render
    from src.render import Renderer
    r = hard_negative(compose(5))  # contains tiny negative values where libsndfile's FLAC/WAV rounding differ
    wav = materialize_record(r, tmp_path, "w")["audio"]
    flac = materialize_record(r, tmp_path, "f", Renderer("oscillator", audio_format="flac"))["audio"]
    assert wav.endswith(".wav") and flac.endswith(".flac")
    assert np.array_equal(sf.read(wav, dtype="int16")[0], sf.read(flac, dtype="int16")[0])
    reference = io.BytesIO()
    sf.write(reference, render(r), 24000, format="WAV", subtype="PCM_16")  # the pre-FLAC write path
    assert open(wav, "rb").read() == reference.getvalue()
    with pytest.raises(ValueError):
        Renderer("oscillator", audio_format="mp3")


def test_parallel_map_preserves_order_and_equals_serial():
    from src.prepare import _parallel_map
    items = list(range(23))
    assert _parallel_map(_square, items, 1) == _parallel_map(_square, items, 4) == [i*i for i in items]


def _square(x):
    return x*x
