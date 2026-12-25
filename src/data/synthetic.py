"""Procedural score corpus for smoke tests and controlled pairs."""

import copy
from pathlib import Path

import numpy as np
import soundfile as sf

from src.data.midi import materialize_record, render, split_originals, transform, variant_spec
from src.data.plagiarism_ops import FAMILIES, apply_recipe, sample_recipe
from src.data.render import Renderer
from src.data.score_oracle import (
    ORACLE_VERSION,
    chord_pitch_classes,
    estimate_scale,
    factor_similarity,
    interval_similarity,
    line,
)
from src.features import FACTORS
from src.utils import save_json


def compose(index, duration=10.0):
    rng = np.random.default_rng(1000 + index)
    beat = float(rng.choice([0.4, 0.5, 0.625]))
    melody, accompaniment, bass, chords = [], [], [], []
    scale = np.array([0, 2, 4, 5, 7, 9, 11])
    tonic = index % 12
    pattern = rng.choice(scale, 12) + 60 + tonic
    intervals = rng.choice([0.5, 1, 1.5], 12)
    time, k = 0.0, 0
    while time < duration:
        length = float(intervals[k % 12] * beat)
        melody.append(
            dict(start=time, end=min(duration, time + length * 0.85), pitch=int(pattern[k % 12]), velocity=95)
        )
        time += length
        k += 1
    progression = rng.choice([0, 2, 5, 7, 9], 5)
    for start in np.arange(0, duration, 2):
        root = int((tonic + progression[int(start / 2) % 5]) % 12)
        quality = int(rng.integers(0, 2))
        chords.append(
            dict(
                start=float(start),
                end=min(duration, float(start + 2)),
                root=root,
                quality=quality,
                source="synthetic_score",
            )
        )
        for pc in (root, root + (3 if quality else 4), root + 7):
            accompaniment.append(
                dict(start=float(start), end=min(duration, float(start + 1.8)), pitch=48 + pc % 12, velocity=75)
            )
        for off in (0.0, 0.5, 1.0, 1.5):
            if start + off < duration:
                bass.append(
                    dict(
                        start=float(start + off),
                        end=min(duration, float(start + off + 0.35)),
                        pitch=36 + root,
                        velocity=85,
                    )
                )
    return dict(
        original_id=f"synth_{index:03}",
        source="synthetic",
        duration=duration,
        melody=melody,
        accompaniment=accompaniment,
        bass=bass,
        bridge=[],
        beats=np.arange(0, duration, beat).tolist(),
        chords=chords,
        structure=[],
        accompaniment_source="synthetic_explicit_bass_score",
        annotation_provenance="procedural_exact_score",
    )


def hard_negative(record, max_similarity=0.15, attempts=32, seed=0):
    """Replace the melody and keep timing, chords and bass.

    A seeded random walk over chord and scale tones is redrawn until its similarity to the original melody is at
    most ``max_similarity``."""
    r = copy.deepcopy(record)
    melody = sorted(r.get("melody", []), key=lambda n: n["start"])
    r["melody"] = melody
    if len(melody) < 2:
        raise ValueError("hard_negative needs a melody with at least two notes")
    original = [copy.deepcopy(n) for n in melody]
    scale = estimate_scale(record)
    low, high = min(n["pitch"] for n in melody) - 2, max(n["pitch"] for n in melody) + 2
    beats = record.get("beats", [])
    key = sum(ord(c) * (i + 1) for i, c in enumerate(str(record.get("original_id", ""))))
    best = None
    for attempt in range(attempts):
        rng = np.random.default_rng([seed, key, attempt])
        previous = int(rng.integers(low, high + 1))
        pitches = []
        for note in melody:
            tones = chord_pitch_classes(record, note["start"])
            strong = any(abs(note["start"] - b) < 0.05 for b in beats) if beats else rng.random() < 0.5
            allowed = tones if (strong and tones) else scale
            candidates = [p for p in range(low, high + 1) if p % 12 in allowed]
            weights = np.array(
                [np.exp(-abs(p - previous) / 2.5) * (0.35 if p == previous else 1.0) for p in candidates]
            )
            previous = int(rng.choice(candidates, p=weights / weights.sum()))
            pitches.append(previous)
        for note, pitch in zip(melody, pitches):
            note["pitch"] = pitch
        score = interval_similarity(line(original), line(melody))["score"]
        if best is None or (score is not None and score < best[0]):
            best = (score, attempt, pitches)
        if score is not None and score <= max_similarity:
            break
    score, attempt, pitches = best
    for note, pitch in zip(melody, pitches):
        note["pitch"] = pitch
    r["transform"] = dict(
        kind="same_chords_different_melody",
        generator="chord_constrained_walk_v2",
        seed=seed,
        attempt=attempt,
        scale_pitch_classes=sorted(scale),
        oracle=dict(
            version=ORACLE_VERSION,
            pitch_intervals=score,
            target_max=max_similarity,
            met=score is not None and score <= max_similarity,
        ),
    )
    return r


def pair_entry(a, b, split, kind, targets, original_ids, truth=None, oracle=None):
    entry = dict(
        a=a, b=b, split=split, kind=kind, original_ids=original_ids, targets=dict(zip(FACTORS, targets)), truth=truth
    )
    if oracle is not None:
        entry["oracle"] = oracle
    return entry


# Cut-offs of the procedural corpus; real corpora use score_oracle.cutoffs_from_null.
ORACLE_TARGET_CUTOFFS = {f: dict(negative_max=0.25, positive_min=0.5) for f in FACTORS}


def oracle_targets(oracle, cutoffs=ORACLE_TARGET_CUTOFFS):
    out = []
    for factor in FACTORS:
        score, cut = oracle["scores"][factor], cutoffs[factor]
        out.append(
            None
            if score is None or cut is None
            else 1
            if score >= cut["positive_min"]
            else 0
            if score <= cut["negative_max"]
            else None
        )
    return out


def disguise_pairs(
    record,
    base,
    out,
    split,
    levels,
    seed,
    families=None,
    cutoffs=ORACLE_TARGET_CUTOFFS,
    original_id=None,
    renderer=None,
):
    """Simulated plagiarism of one original at each strength in ``levels``."""
    families = tuple(families or FAMILIES)
    pairs = []
    key = sum(ord(c) * (i + 1) for i, c in enumerate(record["original_id"]))
    for k, level in enumerate(levels):
        rng = np.random.default_rng([seed, key, k])
        recipe = sample_recipe(rng, level, families)
        transpose = int(rng.integers(-4, 5)) if rng.random() < 0.5 else 0
        tempo = float(np.round(rng.uniform(0.9, 1.1), 3))
        variant = apply_recipe(
            record,
            recipe,
            seed=int(rng.integers(1 << 30)),
            transpose=transpose,
            tempo=tempo,
            instrument=bool(rng.random() < 0.5),
        )
        variant["transform"]["level"] = level
        oracle = factor_similarity(record, variant)
        name = f"{record['original_id']}_disguise_{k:02}"
        timbre = float(rng.random())
        item = materialize_record(
            variant, out / "audio", name, renderer, variant_spec(renderer, base, name, split, "disguise", timbre)
        )
        targets = oracle_targets(oracle, cutoffs)
        masked = {}
        if transpose:
            # The harmony head predicts absolute chroma, so transposed pairs do not supervise it.
            targets[FACTORS.index("harmony")] = None
            masked["harmony"] = "transposed_absolute_chroma"
        pairs.append(
            pair_entry(
                base,
                item,
                split,
                "disguise",
                targets,
                [original_id or record["original_id"]],
                truth=dict(recipe=variant["transform"], level=level, masked_targets=masked),
                oracle=oracle,
            )
        )
    return pairs


def prepare_synthetic(out, originals=12, seed=42, disguise_levels=(), heldout_family=None, renderer="oscillator"):
    """Build the corpus; ``heldout_family`` reserves one family of disguise operators for the test split."""
    out = Path(out)
    render_engine = Renderer(renderer, seed) if isinstance(renderer, str) else renderer
    split = split_originals([f"synth_{i:03}" for i in range(originals)], seed)
    records, pairs = {}, []
    for index in range(originals):
        r = compose(index)
        sid = r["original_id"]
        r["split"] = split[sid]
        base = materialize_record(
            r, out / "audio", sid + "_base", render_engine, render_engine.spec_for(sid + "_base", split[sid])
        )
        records[sid] = (r, base)
        variants = [
            ("transpose", transform(r, transpose=3), [1, 1, None, 1]),
            ("tempo", transform(r, tempo=1.15), [1, 1, 1, 1]),
            ("instrument", transform(r, instrument=True), [1, 1, 1, 1]),
            ("hard_negative", hard_negative(r), [0, 1, 1, 1]),
        ]
        for kind, variant, targets in variants:
            item = materialize_record(
                variant,
                out / "audio",
                sid + "_" + kind,
                render_engine,
                variant_spec(render_engine, base, sid + "_" + kind, split[sid], kind),
            )
            pairs.append(pair_entry(base, item, split[sid], kind, targets, [sid], oracle=factor_similarity(r, variant)))
        if disguise_levels:
            if heldout_family is not None and heldout_family not in FAMILIES:
                raise ValueError(f"Unknown operator family {heldout_family}")
            families = [f for f in FAMILIES if split[sid] == "test" or f != heldout_family]
            pairs.extend(
                disguise_pairs(r, base, out, split[sid], disguise_levels, seed, families, renderer=render_engine)
            )
    for sid, (r, base) in records.items():
        other = next((value for key, value in records.items() if key != sid and split[key] == split[sid]), None)
        if other:
            other_item = other[1]
            if render_engine.engine != "oscillator":
                other_item = materialize_record(
                    other[0],
                    out / "audio",
                    f"{other[0]['original_id']}_as_{sid}",
                    render_engine,
                    render_engine.spec_for("", split[sid], like=base["render"]),
                )
            pairs.append(
                pair_entry(
                    base,
                    other_item,
                    split[sid],
                    "different_original",
                    [0, 0, 0, 0],
                    [sid, other[0]["original_id"]],
                    oracle=factor_similarity(r, other[0]),
                )
            )
    insertion_cases = []
    for offset, split_name in enumerate(("train", "validation", "test")):
        ids = [sid for sid in records if split[sid] == split_name]
        if not ids:
            continue
        source, base = records[ids[0]]
        background = records[ids[-1]][0]
        motif = render(source)
        a = np.r_[render(hard_negative(source)), motif, render(background)[: 24000 * 7]]
        b = np.r_[
            render(hard_negative(background)),
            render(background)[: 24000 * 5],
            motif,
            render(hard_negative(background))[: 24000 * 9],
        ]
        demo = out / "insertion" / split_name
        demo.mkdir(parents=True, exist_ok=True)
        sf.write(demo / "song_a.wav", a, 24000)
        sf.write(demo / "song_b.wav", b, 24000)
        truth = dict(
            a=dict(start=10.0, end=20.0), b=dict(start=15.0, end=25.0), factors={factor: 1 for factor in FACTORS}
        )
        case = dict(
            a=str((demo / "song_a.wav").resolve()),
            b=str((demo / "song_b.wav").resolve()),
            split=split_name,
            kind="insertion",
            original_ids=ids[:1] + ids[-1:],
            truth=truth,
        )
        insertion_cases.append(case)
    manifest = dict(
        schema_version=1,
        seed=seed,
        split_originals=split,
        factors=list(FACTORS),
        oracle_version=ORACLE_VERSION,
        oracle_target_cutoffs=ORACLE_TARGET_CUTOFFS,
        disguise_levels=list(disguise_levels),
        heldout_family=heldout_family,
        render=render_engine.describe(),
        pair_label_semantics="1=controlled_same_pattern, 0=controlled_different, null=uncertain; tempo/transpose invariance per factor",
        renderer="deterministic_oscillator_24000Hz",
        pairs=pairs,
        insertion_cases=insertion_cases,
    )
    save_json(out / "manifest.json", manifest)
    return manifest
