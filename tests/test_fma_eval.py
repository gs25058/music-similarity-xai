import json

import numpy as np
import pytest
import soundfile as sf

from src.features import FACTORS
from src.fma import (audit_artist_split, license_code, select_pilot, split_artists, titles_similar)


@pytest.mark.parametrize("url,title,code", [
    ("http://creativecommons.org/publicdomain/zero/1.0/", "CC0 1.0 Universal", "cc0"),
    ("http://creativecommons.org/licenses/by/4.0/", "Attribution", "by"),
    ("https://creativecommons.org/licenses/by-sa/3.0/", "Attribution-ShareAlike", "by-sa"),
    ("http://creativecommons.org/licenses/by-nc/3.0/us/", "Attribution-Noncommercial 3.0 United States", "by-nc"),
    ("http://creativecommons.org/licenses/by-nc-sa/3.0/", "Attribution-NonCommercial-ShareAlike", "by-nc-sa"),
    ("http://creativecommons.org/licenses/by-nd/3.0/", "Attribution-NoDerivatives", None),
    ("http://creativecommons.org/licenses/by-nc-nd/4.0/", "Attribution-NonCommercial-NoDerivatives", None),
    ("http://freemusicarchive.org/FMA_License", "FMA-Limited: Download Only", None),
    ("http://creativecommons.org/publicdomain/mark/1.0/", "Public Domain Mark 1.0", None),
    ("http://creativecommons.org/licenses/nc-sampling+/1.0/", "Sampling+", None),
    (None, None, None), ("", "Attribution", None),
    # URL says BY-NC but the title says no derivatives: conservative exclusion
    ("http://creativecommons.org/licenses/by-nc/3.0/", "Attribution-NonCommercial-NoDerivatives", None),
])
def test_license_filter_allows_only_derivative_permitting_cc(url, title, code):
    assert license_code(url, title) == code


def _tracks(n_artists, per_artist):
    return [dict(track_id=100*a+k, artist_id=a, artist=f"artist{a}", album_id=a, title=f"song {a}-{k}")
            for a in range(n_artists) for k in range(per_artist)]


def test_artist_split_never_crosses_and_leakage_is_detected():
    split = split_artists(range(50), seed=1)
    assert set(split.values()) == {"train", "validation", "test"}
    chosen, _ = select_pilot(_tracks(40, 3), 30, seed=2)
    assert len(chosen) == 30 and len({t["artist_id"] for t in chosen}) == 30  # one track per artist
    audit_artist_split(chosen)
    leaked = chosen+[dict(chosen[0], track_id=999999, split="test" if chosen[0]["split"] != "test" else "train")]
    with pytest.raises(ValueError, match="leakage"):
        audit_artist_split(leaked)


def test_duplicate_suspects_are_detected_by_title():
    assert titles_similar("Night Drive", "Night Drive (Remix)")
    assert titles_similar("Night Drive feat. X", "night drive")
    assert not titles_similar("Night Drive", "Morning Coffee")


def test_insertion_truth_points_at_the_inserted_samples():
    pytest.importorskip("librosa")  # time-stretch/pitch-shift backend (optional dependency)
    from src.fma_pairs import SR, insert_segment
    rng = np.random.default_rng(0)
    host = rng.normal(0, .1, SR*60).astype(np.float32)
    donor = np.sin(2*np.pi*440*np.arange(SR*60)/SR).astype(np.float32)*(1+.5*np.sin(np.arange(SR*60)/SR))
    out, b = insert_segment(host, donor, start_a=20., length=8., start_b=31.5, rate=1., steps=0)
    assert b == dict(start=31.5, end=39.5)
    inner = slice(int((b["start"]+.5)*SR), int((b["end"]-.5)*SR))
    ref = donor[int(20.5*SR):int(27.5*SR)]
    assert np.corrcoef(out[inner], ref)[0, 1] > .999          # exactly the donor's A-side samples
    outside = slice(int(5*SR), int(25*SR))
    assert abs(np.corrcoef(out[outside], host[outside])[0, 1]) > .999  # host untouched outside the truth
    _, b2 = insert_segment(host, donor, 20., 8., 31.5, rate=1.1, steps=2)
    assert b2["end"]-b2["start"] == pytest.approx(8/1.1, abs=2/SR)


def _fake_song(tmp, tid, artist, split, seconds=70):
    rng = np.random.default_rng(tid)
    t = np.arange(SR_*seconds)/SR_
    vocal = (.2*np.sin(2*np.pi*(220+20*tid)*t)*(np.sin(2*np.pi*.5*t) > 0)).astype(np.float32)
    acc = rng.normal(0, .05, len(t)).astype(np.float32)
    paths = {}
    for name, x in (("vocals", vocal), ("accompaniment", acc)):
        paths[name] = str(tmp/f"{tid}_{name}.flac")
        sf.write(paths[name], x, SR_, subtype="PCM_16")
    return dict(track_id=tid, artist_id=artist, artist=f"a{artist}", album_id=artist, title=("Amber Road", "Quiet Harbor", "Neon Valley", "Paper Moon", "Iron Bloom")[tid % 5],
                split=split, stems=paths)


SR_ = 24000


def test_fma_pairs_labels_follow_construction_and_stay_in_split(tmp_path):
    pytest.importorskip("librosa")
    import src.fma_pairs as fp
    songs = [_fake_song(tmp_path, i, artist=i, split="test") for i in range(1, 5)]
    out = tmp_path/"out"
    (out/"audio").mkdir(parents=True)
    fp._CTX.clear()
    fp._CTX.update(out=out, songs=songs, seed=3, tempo={s["track_id"]: 120. for s in songs},
                   key={s["track_id"]: (0, "major") for s in songs})
    fp._CTX["resynth"] = {s["track_id"]: fp.resynthesize(s, out) for s in songs}
    pairs, cases, _ = fp.build_song_pairs(songs[0])
    kinds = {p["kind"]: p for p in pairs}
    assert set(kinds) == {"melody_borrow", "hard_negative", "unrelated", "insertion", "insertion_control"}
    expect = dict(melody_borrow=dict(pitch_intervals=1, accompaniment_bass=0),
                  hard_negative=dict(pitch_intervals=0, accompaniment_bass=1),
                  unrelated=dict(pitch_intervals=0, accompaniment_bass=0),
                  insertion_control=dict(pitch_intervals=0, accompaniment_bass=0))
    for kind, fixed in expect.items():
        assert kinds[kind]["targets"] == {f: fixed.get(f) for f in FACTORS}  # everything else masked
    ins = kinds["insertion"]
    assert ins["targets"]["harmony"] == (None if ins["truth"]["semitones"] else 1)
    assert all(p["split"] == "test" for p in pairs) and "fma_1" in kinds["melody_borrow"]["original_ids"]
    # insertion truth: A-side segment reappears at the B-side interval (after the recorded stretch/shift)
    a = sf.read(ins["a"]["audio"], dtype="float32")[0]
    b = sf.read(ins["b"]["audio"], dtype="float32")[0]
    ta, tb = cases[0]["truth"]["a"], cases[0]["truth"]["b"]
    assert tb["end"]-tb["start"] == pytest.approx((ta["end"]-ta["start"])/ins["truth"]["tempo_rate"], abs=.01)
    seg = fp.adjust(a[int(ta["start"]*SR_):int(ta["end"]*SR_)], ins["truth"]["tempo_rate"], ins["truth"]["semitones"])
    inner = slice(int(.5*SR_), len(seg)-int(.5*SR_))
    got = b[int(tb["start"]*SR_):int(tb["start"]*SR_)+len(seg)]
    assert np.corrcoef(got[inner], seg[inner])[0, 1] > .99
    annotation = json.loads(open(kinds["hard_negative"]["b"]["annotation"]).read())
    assert annotation["usage"] == "evaluation_only"


def test_evaluation_only_manifest_cannot_become_training_data(tmp_path):
    from src.train import assert_trainable, train
    manifest = dict(usage="evaluation_only", pairs=[], insertion_cases=[], split_originals={})
    with pytest.raises(ValueError, match="evaluation_only"):
        assert_trainable(manifest)
    path = tmp_path/"m.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="evaluation_only"):
        train(manifest_path=path, out=tmp_path/"x.pt", backbone="dsp")


@pytest.mark.parametrize("hz", [82.4, 196., 440., 880.])
def test_silver_f0_tracks_harmonic_tones_without_octave_errors(hz):
    from src.fma_pairs import SR, autocorrelation_f0
    t = np.arange(SR*2)/SR
    y = (.3*np.sin(2*np.pi*hz*t)+.15*np.sin(4*np.pi*hz*t)+.1*np.sin(6*np.pi*hz*t)).astype(np.float32)
    assert np.nanmedian(autocorrelation_f0(y)) == pytest.approx(69+12*np.log2(hz/440), abs=.1)
    assert np.isnan(autocorrelation_f0(np.random.default_rng(0).normal(0, .1, SR).astype(np.float32))).mean() > .8
