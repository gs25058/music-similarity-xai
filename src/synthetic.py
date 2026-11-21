import copy
from pathlib import Path

import numpy as np
import soundfile as sf

from .data import materialize_record, render, save_json, split_originals, transform, variant_spec
from .features import FACTORS


def compose(index, duration=10.0):
    rng = np.random.default_rng(1000+index)
    beat = float(rng.choice([.4, .5, .625]))
    melody, accompaniment, bass, chords = [], [], [], []
    scale = np.array([0, 2, 4, 5, 7, 9, 11])
    tonic = index % 12
    pattern = rng.choice(scale, 12) + 60 + tonic
    intervals = rng.choice([.5, 1, 1.5], 12)
    time, k = 0., 0
    while time < duration:
        length = float(intervals[k % 12]*beat)
        melody.append(dict(start=time, end=min(duration, time+length*.85), pitch=int(pattern[k%12]), velocity=95))
        time += length
        k += 1
    progression = rng.choice([0, 2, 5, 7, 9], 5)
    for start in np.arange(0, duration, 2):
        root = int((tonic+progression[int(start/2) % 5]) % 12)
        quality = int(rng.integers(0, 2))
        chords.append(dict(start=float(start), end=min(duration, float(start+2)), root=root, quality=quality, source="synthetic_score"))
        for pc in (root, root+(3 if quality else 4), root+7):
            accompaniment.append(dict(start=float(start), end=min(duration, float(start+1.8)), pitch=48+pc%12, velocity=75))
        for off in (0., .5, 1., 1.5):
            if start+off < duration:
                bass.append(dict(start=float(start+off), end=min(duration, float(start+off+.35)), pitch=36+root, velocity=85))
    return dict(original_id=f"synth_{index:03}", source="synthetic", duration=duration,
                melody=melody, accompaniment=accompaniment, bass=bass, bridge=[],
                beats=np.arange(0, duration, beat).tolist(), chords=chords,
                structure=[], accompaniment_source="synthetic_explicit_bass_score",
                annotation_provenance="procedural_exact_score")


def hard_negative_legacy(record):
    """Original v1 generator, kept only to reproduce frozen experiments.

    Its pitches depend on the note index alone, so every record receives the
    same out-of-key melody; do not use it for new data (docs/DATA_STRATEGY.md 2.1).
    """
    r = copy.deepcopy(record)
    for i, note in enumerate(r["melody"]):
        note["pitch"] = 60 + ((i*5 + (i%3)*2 + 1) % 17)
    r["transform"] = dict(kind="same_chords_different_melody")
    return r


def hard_negative(record, max_similarity=.15, attempts=32, seed=0):
    """Same timing, chords and bass; a new chord-consistent melody unique to this record.

    Strong-beat notes take chord tones, others take scale tones of the estimated
    key, by a seeded random walk in the original register. Candidates are
    re-drawn until the measured interval similarity to the original is at most
    ``max_similarity`` (the default sits at the median of unrelated synthetic
    melodies); the measured value is stored with the transform.
    """
    from .score_oracle import ORACLE_VERSION, interval_similarity, line
    r = copy.deepcopy(record)
    melody = sorted(r.get("melody", []), key=lambda n: n["start"])
    r["melody"] = melody
    if len(melody) < 2:
        raise ValueError("hard_negative needs a melody with at least two notes")
    original = [copy.deepcopy(n) for n in melody]
    scale = estimate_scale(record)
    low, high = min(n["pitch"] for n in melody)-2, max(n["pitch"] for n in melody)+2
    beats = record.get("beats", [])
    key = sum(ord(c)*(i+1) for i, c in enumerate(str(record.get("original_id", ""))))
    best = None
    for attempt in range(attempts):
        rng = np.random.default_rng([seed, key, attempt])
        previous = int(rng.integers(low, high+1))
        pitches = []
        for note in melody:
            tones = chord_pitch_classes(record, note["start"])
            strong = any(abs(note["start"]-b) < .05 for b in beats) if beats else rng.random() < .5
            allowed = tones if (strong and tones) else scale
            candidates = [p for p in range(low, high+1) if p % 12 in allowed]
            weights = np.array([np.exp(-abs(p-previous)/2.5)*(.35 if p == previous else 1.) for p in candidates])
            previous = int(rng.choice(candidates, p=weights/weights.sum()))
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
    r["transform"] = dict(kind="same_chords_different_melody", generator="chord_constrained_walk_v2",
                          seed=seed, attempt=attempt, scale_pitch_classes=sorted(scale),
                          oracle=dict(version=ORACLE_VERSION, pitch_intervals=score, target_max=max_similarity,
                                      met=score is not None and score <= max_similarity))
    return r


MAJOR = (0, 2, 4, 5, 7, 9, 11)


def estimate_scale(record):
    """Major-scale pitch classes with the largest duration-weighted overlap (relative minor shares it)."""
    weights = np.zeros(12)
    for key in ("melody", "accompaniment", "bass"):
        for n in record.get(key, []):
            weights[n["pitch"] % 12] += max(0., n["end"]-n["start"])
    tonic = int(np.argmax([sum(weights[(t+d) % 12] for d in MAJOR) for t in range(12)]))
    return {(tonic+d) % 12 for d in MAJOR}


def chord_pitch_classes(record, time):
    from .score_oracle import chord_tone_set
    for chord in record.get("chords", []):
        if chord["start"] <= time < chord["end"]:
            return chord_tone_set(chord)
    return set()


def pair_entry(a, b, split, kind, targets, original_ids, truth=None, oracle=None):
    entry = dict(a=a, b=b, split=split, kind=kind, original_ids=original_ids,
                 targets=dict(zip(FACTORS, targets)), truth=truth)
    if oracle is not None:
        entry["oracle"] = oracle  # measured score similarity; declared targets stay unchanged
    return entry


# Oracle -> binary training target. Between the two cut-offs the label is masked.
# Provisional values for the procedural corpus only (0.25 is about the 90th
# percentile of unrelated synthetic melodies). Real corpora must use
# score_oracle.cutoffs_from_null: on POP909, unrelated crops exceed 0.5 in
# harmony 39% of the time (results/data_generation_20261116).
ORACLE_TARGET_CUTOFFS = {f: dict(negative_max=.25, positive_min=.5) for f in FACTORS}


def oracle_targets(oracle, cutoffs=ORACLE_TARGET_CUTOFFS):
    out = []
    for factor in FACTORS:
        score, cut = oracle["scores"][factor], cutoffs[factor]
        out.append(None if score is None or cut is None else 1 if score >= cut["positive_min"]
                   else 0 if score <= cut["negative_max"] else None)
    return out


def disguise_pairs(record, base, out, split, levels, seed, families=None, cutoffs=ORACLE_TARGET_CUTOFFS,
                   original_id=None, renderer=None):
    """Strength-ladder plagiarism simulations of one original; targets come from the oracle."""
    from .plagiarism_ops import FAMILIES, apply_recipe, sample_recipe
    from .score_oracle import factor_similarity
    families = tuple(families or FAMILIES)
    pairs = []
    key = sum(ord(c)*(i+1) for i, c in enumerate(record["original_id"]))
    for k, level in enumerate(levels):
        rng = np.random.default_rng([seed, key, k])
        recipe = sample_recipe(rng, level, families)
        # Transpose only half the time: transposed pairs cannot supervise the absolute-chroma harmony head.
        transpose = int(rng.integers(-4, 5)) if rng.random() < .5 else 0
        tempo = float(np.round(rng.uniform(.9, 1.1), 3))
        variant = apply_recipe(record, recipe, seed=int(rng.integers(1 << 30)), transpose=transpose,
                               tempo=tempo, instrument=bool(rng.random() < .5))
        variant["transform"]["level"] = level
        oracle = factor_similarity(record, variant)
        name = f"{record['original_id']}_disguise_{k:02}"
        timbre = float(rng.random())  # drawn after the recipe so oscillator corpora are unchanged
        item = materialize_record(variant, out/"audio", name, renderer,
                                  variant_spec(renderer, base, name, split, "disguise", timbre))
        targets = oracle_targets(oracle, cutoffs)
        masked = {}
        if transpose:
            # Same convention as the "transpose" pairs: the harmony head sees absolute
            # chroma, so the key-invariant oracle value is kept but not trained on.
            targets[FACTORS.index("harmony")] = None
            masked["harmony"] = "transposed_absolute_chroma"
        pairs.append(pair_entry(base, item, split, "disguise", targets, [original_id or record["original_id"]],
                                truth=dict(recipe=variant["transform"], level=level, masked_targets=masked),
                                oracle=oracle))
    return pairs


def prepare_synthetic(out, originals=12, seed=42, disguise_levels=(), heldout_family=None, renderer="oscillator"):
    """``disguise_levels`` adds one simulated-plagiarism pair per level and original.

    ``heldout_family`` (a key of plagiarism_ops.FAMILIES) is used only for test
    originals, so test measures generalisation to an unseen disguise.
    """
    from .render import Renderer
    from .score_oracle import factor_similarity
    out = Path(out)
    render_engine = Renderer(renderer, seed) if isinstance(renderer, str) else renderer
    split = split_originals([f"synth_{i:03}" for i in range(originals)], seed)
    records, pairs = {}, []
    for index in range(originals):
        r = compose(index)
        sid = r["original_id"]
        r["split"] = split[sid]
        base = materialize_record(r, out/"audio", sid+"_base", render_engine,
                                  render_engine.spec_for(sid+"_base", split[sid]))
        records[sid] = (r, base)
        variants = [
            ("transpose", transform(r, transpose=3), [1, 1, None, 1]),
            ("tempo", transform(r, tempo=1.15), [1, 1, 1, 1]),
            ("instrument", transform(r, instrument=True), [1, 1, 1, 1]),
            ("hard_negative", hard_negative(r), [0, 1, 1, 1]),
        ]
        for kind, variant, targets in variants:
            item = materialize_record(variant, out/"audio", sid+"_"+kind, render_engine,
                                      variant_spec(render_engine, base, sid+"_"+kind, split[sid], kind))
            pairs.append(pair_entry(base, item, split[sid], kind, targets, [sid], oracle=factor_similarity(r, variant)))
        if disguise_levels:
            from .plagiarism_ops import FAMILIES
            if heldout_family is not None and heldout_family not in FAMILIES:
                raise ValueError(f"Unknown operator family {heldout_family}")
            families = [f for f in FAMILIES if split[sid] == "test" or f != heldout_family]
            pairs.extend(disguise_pairs(r, base, out, split[sid], disguise_levels, seed, families, renderer=render_engine))
    for sid, (r, base) in records.items():
        other = next((value for key, value in records.items() if key != sid and split[key] == split[sid]), None)
        if other:
            other_item = other[1]
            if render_engine.engine != "oscillator":  # re-render the other song in this base's timbre
                other_item = materialize_record(other[0], out/"audio", f"{other[0]['original_id']}_as_{sid}", render_engine,
                                                render_engine.spec_for("", split[sid], like=base["render"]))
            pairs.append(pair_entry(base, other_item, split[sid], "different_original", [0, 0, 0, 0], [sid, other[0]["original_id"]],
                                    oracle=factor_similarity(r, other[0])))
    # Long audio insertion cases are generated within an already assigned split.
    insertion_cases = []
    for offset, split_name in enumerate(("train", "validation", "test")):
        ids = [sid for sid in records if split[sid] == split_name]
        if not ids:
            continue
        source, base = records[ids[0]]
        background = records[ids[-1]][0]
        motif = render(source)
        # Both full songs contain multiple contexts. Only the inserted pattern is shared.
        a = np.r_[render(hard_negative(source)), motif, render(background)[:24000*7]]
        b = np.r_[render(hard_negative(background)), render(background)[:24000*5], motif, render(hard_negative(background))[:24000*9]]
        demo = out/"insertion"/split_name
        demo.mkdir(parents=True, exist_ok=True)
        sf.write(demo/"song_a.wav", a, 24000)
        sf.write(demo/"song_b.wav", b, 24000)
        truth = dict(a=dict(start=10., end=20.), b=dict(start=15., end=25.),
                     factors={factor: 1 for factor in FACTORS})
        case = dict(a=str((demo/"song_a.wav").resolve()), b=str((demo/"song_b.wav").resolve()),
                    split=split_name, kind="insertion", original_ids=ids[:1]+ids[-1:], truth=truth)
        insertion_cases.append(case)
    from .score_oracle import ORACLE_VERSION
    manifest = dict(schema_version=1, seed=seed, split_originals=split, factors=list(FACTORS),
                    oracle_version=ORACLE_VERSION, oracle_target_cutoffs=ORACLE_TARGET_CUTOFFS,
                    disguise_levels=list(disguise_levels), heldout_family=heldout_family,
                    render=render_engine.describe(),
                    pair_label_semantics="1=controlled_same_pattern, 0=controlled_different, null=uncertain; tempo/transpose invariance per factor",
                    renderer="deterministic_oscillator_24000Hz", pairs=pairs, insertion_cases=insertion_cases)
    save_json(out/"manifest.json", manifest)
    return manifest
