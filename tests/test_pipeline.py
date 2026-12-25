import copy
import json

import numpy as np
import pretty_midi
import pytest
import soundfile as sf
import torch

from src.audio import Audio, load_audio, windows
from src.compare import analyze_song, compare_songs
from src.data.midi import frame_labels, load_pop909
from src.data.synthetic import compose, prepare_synthetic
from src.evaluate import evaluate
from src.models.backends import DSPBackend
from src.models.factor_model import FactorModel, masked_prediction_loss, pair_loss
from src.train import audit_manifest


def test_resampling_and_final_window_time(tmp_path):
    path = tmp_path / "stereo.wav"
    sf.write(path, np.ones((44100 * 21, 2)) * 0.1, 44100)
    audio = load_audio(path)
    assert audio.duration == pytest.approx(21)
    chunks = list(windows(audio))
    assert [w.start for w in chunks] == [0, 5, 10, 15]
    assert chunks[-1].end == 21
    assert chunks[-1].metadata()["padding_samples"] == 4 * 24000
    assert len(chunks[-1].samples) == 240000
    assert len(list(windows(Audio("exact", np.ones(240000))))) == 1


def test_masks_missing_supervision_and_padding():
    record = compose(0)
    record["melody"] = []
    record["beats"] = []
    record["chords"] = []
    record["bass"] = []
    record["accompaniment_source"] = "unavailable"
    valid = np.r_[np.ones(30, bool), np.zeros(10, bool)]
    labels = frame_labels(record, 0, 40, valid)
    assert not labels["melody_pitch_mask"].any()
    assert not labels["bass_pitch_mask"].any()
    assert not labels["beat_mask"].any()
    assert not labels["chord_root_mask"].any()
    model = FactorModel()
    output = model(torch.randn(1, 40, 86), torch.tensor(valid[None]))
    batch = {k: torch.tensor(v[None]) for k, v in labels.items()}
    loss = masked_prediction_loss(output, batch, torch.tensor(valid[None]))
    changed = {k: v.clone() for k, v in batch.items()}
    changed["chord_root"][:] = 999  # unobserved targets must never enter CE
    changed["chroma"][:, 30:] = 999
    assert torch.equal(loss, masked_prediction_loss(output, changed, torch.tensor(valid[None])))
    no_targets = {k: (torch.zeros_like(v) if k.endswith("_mask") else v) for k, v in batch.items()}
    zero = masked_prediction_loss(output, no_targets, torch.tensor(valid[None]))
    assert zero.item() == 0
    zero.backward()


def test_pair_loss_masks_unknown_factors():
    model = FactorModel()
    a = model(torch.randn(2, 20, 86), torch.ones(2, 20, dtype=torch.bool))
    b = model(torch.randn(2, 20, 86), torch.ones(2, 20, dtype=torch.bool))
    assert pair_loss(a, b, torch.ones(2, 4), torch.zeros(2, 4, dtype=torch.bool)).item() == 0


def test_no_original_id_leakage(tmp_path):
    manifest = prepare_synthetic(tmp_path, originals=6)
    audit_manifest(manifest)
    broken = copy.deepcopy(manifest)
    broken["pairs"][0]["split"] = "test" if broken["pairs"][0]["split"] != "test" else "train"
    with pytest.raises(ValueError, match="leakage"):
        audit_manifest(broken)


def test_silence_does_not_create_similarity(tmp_path):
    path = tmp_path / "silence.wav"
    sf.write(path, np.zeros(24000), 24000)
    backend = DSPBackend()
    song = analyze_song(path, backend)
    assert compare_songs(song, song, backend)["evidence"] == []


def test_missing_pitch_head_has_unavailable_hard_negative_fpr(tmp_path):
    path = tmp_path / "tone.wav"
    sf.write(path, 0.1 * np.sin(2 * np.pi * 440 * np.arange(24000) / 24000), 24000)
    manifest = dict(
        pairs=[
            dict(
                a=dict(audio=str(path)),
                b=dict(audio=str(path)),
                split="test",
                kind="hard_negative",
                original_ids=["fixture"],
                targets=dict(pitch_intervals=0),
            )
        ],
        insertion_cases=[],
    )
    source = tmp_path / "manifest.json"
    source.write_text(json.dumps(manifest))
    backend = DSPBackend()
    backend.supported = ("rhythm", "harmony", "accompaniment_bass")
    result = evaluate(source, backend, tmp_path / "metrics.json")
    assert result["hard_negative_pitch_fpr"] is None
    assert json.loads((tmp_path / "metrics.json").read_text())["hard_negative_pitch_fpr"] is None


def test_pop909_bridge_track_is_accompaniment(tmp_path):
    folder = tmp_path / "001"
    folder.mkdir()
    midi = pretty_midi.PrettyMIDI()
    for name, pitch in (("MELODY", 72), ("PIANO", 48), ("BRIDGE", 67)):
        instrument = pretty_midi.Instrument(0, name=name)
        instrument.notes.append(pretty_midi.Note(100, pitch, 0, 1))
        midi.instruments.append(instrument)
    midi.write(str(folder / "001.mid"))
    records = load_pop909(tmp_path)
    assert len(records[0]["bridge"]) == 1
    assert records[0]["structure"] == []
    assert records[0]["accompaniment_source"] == "piano_accompaniment_low_register_derived"


def test_temporal_chain_preserves_precise_peak_window():
    def window(index, embedding):
        return dict(
            index=index,
            start=index * 5.0,
            end=index * 5.0 + 10,
            actual_duration=10.0,
            padded_duration=10.0,
            embeddings={"rhythm": np.asarray(embedding)},
            music_information={},
        )

    backend = DSPBackend()
    backend.supported = ("rhythm",)
    song = dict(duration=15.0, windows=[window(0, [1.0, 0.0]), window(1, [0.0, 1.0])])
    result = compare_songs(song, song, backend)
    assert any(e["candidate_kind"] == "monotone_chain" and e["a"]["end"] == 15 for e in result["evidence"])
    assert result["evidence"][0]["candidate_kind"] == "peak_window"
    assert result["evidence"][0]["a"]["end"] - result["evidence"][0]["a"]["start"] == 10
