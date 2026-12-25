"""FMA evaluation pairs whose labels follow from their construction.

Every song is separated and resynthesised first, so separation artefacts do not predict the label.

- insertion: a segment of X, transposed and stretched, inserted into Y
- insertion_control: the same with a segment of an unrelated song Z
- melody_borrow: the vocal of X fitted to the accompaniment of Y
- hard_negative: the vocal of Y on the accompaniment of X
- unrelated: the vocal of Z on the accompaniment of Y

Factors not determined by the construction are masked."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from src.data.fma import titles_similar
from src.features import FACTORS

SR = 24000
PAIR_VERSION = "fma_pairs_v1"
VOCAL_MIN_ACTIVITY = 0.3
PEAK = 0.89
# Krumhansl-Kessler key profiles
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def estimate_key(y, sr=SR):
    import librosa

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=4096).mean(1)
    scores = [
        (np.corrcoef(np.roll(profile, k), chroma)[0, 1], k, mode)
        for mode, profile in (("major", _MAJOR), ("minor", _MINOR))
        for k in range(12)
    ]
    _, tonic, mode = max(scores)
    return int(tonic), mode


def estimate_tempo(y, sr=SR):
    import librosa

    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=512)
    return float(np.atleast_1d(tempo)[0]), librosa.frames_to_time(beats, sr=sr, hop_length=512).tolist()


def relative_major(tonic, mode):
    return tonic if mode == "major" else (tonic + 3) % 12


def semitone_shift(src_key, dst_key):
    """Smallest shift (-6..5) from the scale of src to the scale of dst."""
    d = (relative_major(*dst_key) - relative_major(*src_key)) % 12
    return d - 12 if d > 5 else d


def tempo_rate(src_bpm, dst_bpm):
    """Stretch rate from src to dst tempo, folded by octaves into [1/sqrt(2), sqrt(2)]."""
    if not src_bpm or not dst_bpm:
        return 1.0
    r = dst_bpm / src_bpm
    while r > 2**0.5:
        r /= 2
    while r < 2**-0.5:
        r *= 2
    return float(r)


def adjust(y, rate, steps):
    import librosa

    if abs(rate - 1) > 1e-3:
        y = librosa.effects.time_stretch(y, rate=rate)
    if steps:
        y = librosa.effects.pitch_shift(y, sr=SR, n_steps=steps)
    return y.astype(np.float32)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))) + 1e-9)


def mix(vocal, accompaniment, vocal_rms):
    """Vocal at the given level over an accompaniment, with the length of the accompaniment."""
    n = len(accompaniment)
    v = np.pad(vocal, (0, max(0, n - len(vocal))))[:n] * (vocal_rms / _rms(vocal))
    return normalize(v + accompaniment)


def normalize(x):
    peak = float(np.max(np.abs(x))) or 1.0
    return (x * (PEAK / peak)).astype(np.float32)


def insert_segment(host, donor, start_a, length, start_b, rate, steps, fade=0.25):
    """Replace part of the host by the adjusted donor segment with linear crossfades."""
    seg = adjust(donor[int(start_a * SR) : int((start_a + length) * SR)], rate, steps)
    seg = seg * (_rms(host[int(start_b * SR) : int(start_b * SR) + len(seg)]) / _rms(seg))
    i, n, f = int(start_b * SR), len(seg), int(fade * SR)
    out = host.copy()
    ramp = np.ones(n, np.float32)
    ramp[:f] = np.linspace(0, 1, f)
    ramp[-f:] = np.linspace(1, 0, f)
    out[i : i + n] = out[i : i + n] * (1 - ramp) + seg * ramp
    return normalize(out), dict(start=round(start_b, 4), end=round(start_b + n / SR, 4))


def eligible_partner(x, y, used_artists):
    return (
        y["artist_id"] != x["artist_id"]
        and y["artist_id"] not in used_artists
        and (x["album_id"] is None or y["album_id"] != x["album_id"])
        and not titles_similar(x["title"], y["title"])
    )


def choose_partners(x, pool, rng, count):
    """Partners by distinct artists in the same split, without shared albums or similar titles."""
    order = [pool[i] for i in rng.permutation(len(pool))]
    chosen, used, excluded = [], set(), 0
    for y in order:
        if len(chosen) == count:
            break
        if all(eligible_partner(c, y, used) for c in [x] + chosen):
            chosen.append(y)
            used.add(y["artist_id"])
        elif y["artist_id"] != x["artist_id"]:
            excluded += 1
    if len(chosen) < count:
        raise ValueError(f"Not enough eligible partners for track {x['track_id']}")
    return chosen, excluded


def targets(**known):
    return [known.get(f) for f in FACTORS]


_CTX = {}


def build_song_pairs(x):
    """All pairs whose A side is song x."""
    ctx = _CTX
    out, songs, seed = ctx["out"], ctx["songs"], ctx["seed"]
    pool = [s for s in songs if s["split"] == x["split"] and s["track_id"] != x["track_id"]]
    rng = np.random.default_rng([seed, x["track_id"]])
    (y, z), excluded = choose_partners(x, pool, rng, 2)

    def stem(s, name):
        return sf.read(s["stems"][name], dtype="float32")[0]

    vx, ax, vy, ay, vz = (
        stem(x, "vocals"),
        stem(x, "accompaniment"),
        stem(y, "vocals"),
        stem(y, "accompaniment"),
        stem(z, "vocals"),
    )
    rx, ry = normalize(vx + ax), normalize(vy + ay)
    a_path = ctx["resynth"][x["track_id"]]
    pairs, cases = [], []

    def save(name, audio, provenance):
        path = out / "audio" / f"{name}.flac"
        sf.write(path, audio, SR, subtype="PCM_16")
        ann = out / "audio" / f"{name}.json"
        ann.write_text(
            json.dumps(
                dict(provenance=provenance, duration=round(len(audio) / SR, 4), usage="evaluation_only"),
                ensure_ascii=False,
            )
            + "\n"
        )
        return dict(audio=str(path.resolve()), annotation=str(ann.resolve()))

    a_side = dict(audio=str(Path(a_path).resolve()), annotation=str(Path(a_path).with_suffix(".json").resolve()))

    def ids(*ss):
        return [f"fma_{s['track_id']}" for s in ss]

    tag = f"fma_{x['track_id']}"
    for kind, vocal_song, vocal, host, host_vocal, host_acc, label, involved in (
        ("melody_borrow", x, vx, y, vy, ay, targets(pitch_intervals=1, accompaniment_bass=0), (x, y)),
        ("hard_negative", y, vy, x, vx, ax, targets(pitch_intervals=0, accompaniment_bass=1), (x, y)),
        ("unrelated", z, vz, y, vy, ay, targets(pitch_intervals=0, accompaniment_bass=0), (x, y, z)),
    ):
        rate = tempo_rate(ctx["tempo"][vocal_song["track_id"]], ctx["tempo"][host["track_id"]])
        steps = semitone_shift(ctx["key"][vocal_song["track_id"]], ctx["key"][host["track_id"]])
        audio = mix(adjust(vocal, rate, steps), host_acc, _rms(host_vocal))
        truth = dict(
            construction=kind,
            vocal_from=vocal_song["track_id"],
            accompaniment_from=host["track_id"],
            vocal_time_stretch_rate=round(rate, 4),
            vocal_semitones=steps,
            labels_fixed_by_construction=[f for f, v in zip(FACTORS, label) if v is not None],
        )
        if kind == "melody_borrow":
            truth["time_map_a_to_b"] = dict(scale=round(1 / rate, 6), offset=0.0)
        b = save(f"{tag}_{kind}", audio, truth)
        pairs.append(
            dict(
                a=a_side,
                b=b,
                split=x["split"],
                kind=kind,
                original_ids=ids(*involved),
                targets=dict(zip(FACTORS, label)),
                truth=truth,
            )
        )
    vocal_frames = np.sqrt(np.mean(vx[: len(vx) // SR * SR].reshape(-1, SR) ** 2, 1))
    for kind, donor, donor_song in (
        ("insertion", rx, x),
        ("insertion_control", normalize(vz + stem(z, "accompaniment")), z),
    ):
        length = float(np.round(rng.uniform(4, 16), 3))
        rate = float(np.round(rng.uniform(0.9, 1.1), 4))
        steps = int(rng.integers(-3, 4))
        frames = vocal_frames if donor_song is x else np.sqrt(np.mean(vz[: len(vz) // SR * SR].reshape(-1, SR) ** 2, 1))
        lo, hi = 10, int(len(donor) / SR - length - 10)
        if hi <= lo:
            raise ValueError(f"Track {donor_song['track_id']} too short for insertion")
        # Start where the vocal of the donor is loudest.
        windows = [(frames[s : s + int(length)].mean(), s) for s in range(lo, hi)]
        start_a = float(max(windows)[1])
        start_b = float(np.round(rng.uniform(15, len(ry) / SR - length / rate - 15), 3))
        audio, b_interval = insert_segment(ry, donor, start_a, length, start_b, rate, steps)
        label = (
            targets(pitch_intervals=1, rhythm=1, accompaniment_bass=1, harmony=None if steps else 1)
            if kind == "insertion"
            else targets(pitch_intervals=0, accompaniment_bass=0)
        )
        truth = dict(
            construction=kind,
            donor=donor_song["track_id"],
            host=y["track_id"],
            length=length,
            tempo_rate=rate,
            semitones=steps,
            crossfade_seconds=0.25,
            a=dict(start=start_a, end=round(start_a + length, 4)) if kind == "insertion" else None,
            b=b_interval,
            labels_fixed_by_construction=[f for f, v in zip(FACTORS, label) if v is not None],
        )
        b = save(f"{tag}_{kind}", audio, truth)
        pairs.append(
            dict(
                a=a_side,
                b=b,
                split=x["split"],
                kind=kind,
                original_ids=ids(x, y, z) if kind != "insertion" else ids(x, y),
                targets=dict(zip(FACTORS, label)),
                truth=truth,
            )
        )
        if kind == "insertion":
            cases.append(
                dict(
                    a=a_side["audio"],
                    b=b["audio"],
                    split=x["split"],
                    kind="insertion",
                    original_ids=ids(x, y),
                    truth=dict(
                        a=truth["a"],
                        b=b_interval,
                        factors={f: v for f, v in zip(FACTORS, label) if v is not None},
                        tempo_rate=rate,
                        semitones=steps,
                    ),
                )
            )
    return pairs, cases, excluded


def resynthesize(song, out):
    vx = sf.read(song["stems"]["vocals"], dtype="float32")[0]
    ax = sf.read(song["stems"]["accompaniment"], dtype="float32")[0]
    path = out / "audio" / f"fma_{song['track_id']}_resynth.flac"
    sf.write(path, normalize(vx + ax), SR, subtype="PCM_16")
    path.with_suffix(".json").write_text(
        json.dumps(
            dict(
                provenance=dict(construction="separate_then_remix", track_id=song["track_id"]), usage="evaluation_only"
            )
        )
        + "\n"
    )
    return str(path)


def autocorrelation_f0(y, sr=SR, hop=1200, frame=2048, fmin=65.0, fmax=1047.0, voicing=0.7):
    """Autocorrelation pitch at 20 Hz in MIDI units, NaN where unvoiced.

    A frame is voiced when its normalised peak exceeds ``voicing`` and it is louder than a third of the median level."""
    window = np.hanning(frame)
    n = 1 + max(0, (len(y) - frame) // hop)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, (0, frame)), frame)[::hop][:n] * window
    ac = np.fft.irfft(np.abs(np.fft.rfft(frames, 2 * frame)) ** 2)[:, :frame]
    acw = np.fft.irfft(np.abs(np.fft.rfft(window, 2 * frame)) ** 2)[:frame]
    lo, hi = int(sr / fmax), int(sr / fmin)
    norm = ac[:, lo:hi] / acw[lo:hi] / (ac[:, :1] / acw[0] + 1e-12)
    strength = norm.max(1)
    # The shortest lag near the maximum avoids sub-octave errors.
    first = np.argmax(norm >= 0.9 * strength[:, None], 1)
    lag = np.empty(n)
    for i, j in enumerate(first):  # climb to the peak and interpolate
        row = norm[i]
        while j + 1 < len(row) and row[j + 1] >= row[j]:
            j += 1
        a, b, c = row[max(j - 1, 0)], row[j], row[min(j + 1, len(row) - 1)]
        lag[i] = lo + j + (0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) < 0 else 0.0)
    level = np.sqrt(np.mean(frames**2, 1))
    midi = 69 + 12 * np.log2(sr / lag / 440.0)
    return np.where((strength > voicing) & (level > np.median(level) / 3), midi, np.nan)


def silver_labels(song):
    """Automatic estimates of tempo, beats, key and vocal pitch."""
    import librosa

    vocals = sf.read(song["stems"]["vocals"], dtype="float32")[0]
    accompaniment = sf.read(song["stems"]["accompaniment"], dtype="float32")[0]
    tempo, beats = estimate_tempo(accompaniment)
    key = estimate_key(accompaniment)
    midi = autocorrelation_f0(vocals)
    return dict(
        status="silver_automatic_not_ground_truth",
        tempo_bpm=round(tempo, 3),
        beats=[round(b, 3) for b in beats],
        key=dict(tonic=key[0], mode=key[1]),
        vocal_f0_midi_20hz=[None if np.isnan(m) else round(float(m), 2) for m in midi],
        tools=dict(
            tempo_beats="librosa.beat.beat_track",
            key="Krumhansl-Kessler on chroma_cqt",
            f0="numpy FFT autocorrelation (voicing>0.5) on the Demucs vocal stem",
        ),
        librosa=librosa.__version__,
    )
