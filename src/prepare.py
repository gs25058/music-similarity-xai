"""Prepare a bounded or full real-MIDI corpus after original-level splitting."""
import copy
from pathlib import Path

from .data import CHORD_VOCABULARY, variant_spec, apply_duplicate_groups, chord_classes, load_pop909, load_slakh, materialize_record, save_json, split_originals, transform
from .features import FACTORS
from .score_oracle import ORACLE_VERSION, factor_similarity
from .synthetic import hard_negative, pair_entry


def crop_record(record, start, end):
    r = copy.deepcopy(record)
    r["duration"] = end-start
    for track in ("melody", "accompaniment", "bridge", "bass"):
        r[track] = [{**n, "start": n["start"]-start, "end": min(n["end"], end)-start}
                    for n in record.get(track, []) if n["end"] > start and n["start"] < end]
    r["beats"] = [b-start for b in record.get("beats", []) if start <= b < end]
    r["chords"] = [{**c, "start": max(c["start"], start)-start, "end": min(c["end"], end)-start}
                    for c in record.get("chords", []) if c["end"] > start and c["start"] < end]
    r["structure"] = [{**s, "start": max(s["start"], start)-start, "end": min(s["end"], end)-start}
                       for s in record.get("structure", []) if s["end"] > start and s["start"] < end]
    r["original_interval"] = dict(start=start, end=end)
    return r


def controlled_negative_legacy(record, factor):
    """v1, kept for reference only; new corpora use controlled_negatives.controlled_negative_v2.

    Other factor targets are masked: these edits may have coupled effects.
    """
    import math
    r = copy.deepcopy(record)
    if factor == "rhythm":
        def warp(t):
            return min(r["duration"], max(0., t+.12*math.sin(2*math.pi*t/3)))
        for key in ("melody", "accompaniment", "bridge", "bass"):
            for n in r.get(key, []):
                n["start"], n["end"] = warp(n["start"]), warp(n["end"])
            r[key] = [n for n in r.get(key, []) if n["end"] > n["start"]]
        r["beats"] = [warp(b) for b in r.get("beats", [])]
        for chord in r.get("chords", []):
            chord["start"], chord["end"] = warp(chord["start"]), warp(chord["end"])
    elif factor == "harmony":
        for n in r.get("accompaniment", []):
            shift = (1, 4, -2)[int(n["start"]//2) % 3]
            n["pitch"] = min(127, max(0, n["pitch"]+shift))
        for chord in r.get("chords", []):
            parsed = chord_classes(chord)
            if parsed and parsed[0] < 12:
                chord["root"] = (parsed[0]+(1, 4, -2)[int(chord["start"]//2) % 3]) % 12
                chord["quality"] = parsed[1]
    elif factor == "accompaniment_bass":
        key = "bass" if r.get("bass") else "accompaniment"
        for index, n in enumerate(r.get(key, [])):
            n["pitch"] = min(127, max(0, n["pitch"]+(7 if index % 2 else -4)))
    else:
        raise ValueError(factor)
    r["transform"] = dict(kind="controlled_negative", version="v1_legacy", factor=factor, other_factors="masked")
    return r


def null_cutoffs(records, seed=42, pairs=300, length=10.):
    """Corpus-relative target cut-offs from unrelated train-split crops of different songs."""
    import numpy as np
    from .score_oracle import cutoffs_from_null
    rng = np.random.default_rng(seed)
    pool = []
    for r in records:
        if r["split"] != "train":
            continue
        for start in range(0, max(1, int(r["duration"]-length)), int(length)):
            pool.append((r["original_id"], r, float(start)))
    if len({x[0] for x in pool}) < 2:
        raise ValueError("Need at least two train songs to estimate corpus cut-offs")
    scores = {f: [] for f in FACTORS}
    while len(scores[FACTORS[0]]) < pairs:
        i, j = rng.choice(len(pool), 2, replace=False)
        if pool[i][0] == pool[j][0]:
            continue
        a = crop_record(pool[i][1], pool[i][2], pool[i][2]+length)
        b = crop_record(pool[j][1], pool[j][2], pool[j][2]+length)
        oracle = factor_similarity(a, b)["scores"]
        for f in FACTORS:
            scores[f].append(oracle[f])
    return cutoffs_from_null(scores)


_CTX = {}  # read-only state shared with forked workers (set before the pool starts)


def _parallel_map(function, items, workers):
    """Ordered map; workers > 1 forks processes that inherit _CTX. Results equal the serial map."""
    if workers <= 1:
        return [function(item) for item in items]
    import multiprocessing
    import signal
    import sys
    # SIGTERM to the parent must also stop the forked workers (default handling would orphan them).
    previous = signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        # Workers get the default SIGTERM action back, so Pool.terminate() kills them at once
        # (an inherited raising handler can deadlock a worker forked mid-shutdown).
        with multiprocessing.get_context("fork").Pool(workers, initializer=signal.signal,
                                                      initargs=(signal.SIGTERM, signal.SIG_DFL)) as pool:
            return list(pool.imap(function, items, chunksize=1))
    finally:
        signal.signal(signal.SIGTERM, previous)


def _mined_pair(job):
    from .synthetic import oracle_targets
    k, item = job
    ctx = _CTX
    renderer, out, cutoffs = ctx["renderer"], ctx["out"], ctx["cutoffs"]
    sides = []
    spec = renderer.spec_for(f"mined_{k:04}", item["split"]) if renderer else None  # both sides share one timbre
    for side in ("a", "b"):
        window = item[side]
        crop = crop_record(ctx["by_id"][window["original_id"]], window["start"], window["end"])
        sides.append((crop, materialize_record(crop, out/"audio", f"mined_{k:04}_{side}_{window['original_id']}",
                                               renderer, spec)))
    targets = oracle_targets(item["oracle"], cutoffs)
    masked = {}
    if item["root_shift"]:
        targets[FACTORS.index("harmony")] = None  # absolute-chroma convention, as for "transpose"
        masked["harmony"] = "different_key_absolute_chroma"
    return pair_entry(sides[0][1], sides[1][1], item["split"], "shared_progression_negative", targets,
                      [item["a"]["original_id"], item["b"]["original_id"]],
                      truth=dict(windows=dict(a=item["a"], b=item["b"]), progression=item["progression"],
                                 root_shift=item["root_shift"], miner=item["miner"], masked_targets=masked),
                      oracle=item["oracle"])


def mined_progression_pairs(records, out, cutoffs, limit, seed=42, renderer=None, workers=1):
    """Rendered "same progression, different melody" pairs from different songs (see hard_negative_mining)."""
    from .hard_negative_mining import mine_shared_progressions
    split = {r["original_id"]: r["split"] for r in records}
    melody = cutoffs["pitch_intervals"]
    if melody is None:
        raise ValueError("Mining needs melody annotations to estimate the melody cut-off (POP909, not Slakh)")
    mined = mine_shared_progressions(records, split, max_pairs=limit, seed=seed,
                                     melody_negative_max=melody["negative_max"], melody_shared_min=melody["positive_min"])
    _CTX.update(renderer=renderer, out=Path(out), cutoffs=cutoffs, by_id={r["original_id"]: r for r in records})
    pairs = _parallel_map(_mined_pair, list(enumerate(mined["negatives"])), workers)
    return pairs, mined["stats"]


def _record_pairs(record):
    """All crops, variants and disguise pairs of one song -> (pairs, controlled-negative counts)."""
    from collections import Counter
    from .controlled_negatives import controlled_negative_v2
    from .synthetic import disguise_pairs, oracle_targets
    ctx = _CTX
    out, seed, cutoffs, render_engine = ctx["out"], ctx["seed"], ctx["cutoffs"], ctx["renderer"]
    pairs, controlled_stats = [], Counter()
    starts = list(range(0, max(1, int(record["duration"])-4), 10))
    if ctx["max_segments"]:
        starts = starts[:ctx["max_segments"]]
    for index, start in enumerate(starts):
        crop = crop_record(record, start, min(record["duration"], start+10))
        if crop["duration"] < .1:
            continue
        name = record["original_id"]+f"_{index:03}"
        base = materialize_record(crop, out/"audio", name, render_engine, render_engine.spec_for(name, record["split"]))
        has_melody = bool(crop.get("melody"))
        has_rhythm = any(crop.get(k) for k in ("melody", "accompaniment", "bass"))
        has_harmony = bool(crop.get("accompaniment") or crop.get("chords"))
        has_bass = bool(crop.get("bass") or (crop.get("accompaniment") and
                        crop.get("accompaniment_source") == "piano_accompaniment_low_register_derived"))
        targets = [1 if v else None for v in (has_melody, has_rhythm, has_harmony, has_bass)]
        variants = [("instrument", transform(crop, instrument=True), targets),
                    ("tempo", transform(crop, tempo=1.15), targets),
                    ("transpose", transform(crop, transpose=3), [targets[0], targets[1], None, targets[3]])]
        if len(crop.get("melody", [])) >= 2:  # a one-note crop has no melody to replace
            # Changing melody also changes onset-combined chroma; mask harmony.
            variants.append(("hard_negative", hard_negative(crop), [0, targets[1], None, targets[3]]))
        for factor_index, factor in enumerate(FACTORS):
            if not factor_index or targets[factor_index] is None:
                continue
            variant = controlled_negative_v2(crop, factor, ctx["donors"].get(record["split"], []), record["original_id"],
                                             seed, name)
            if variant is None:
                controlled_stats[f"{factor}:not_applicable"] += 1
                continue
            oracle = factor_similarity(crop, variant)
            target = oracle_targets(oracle, cutoffs)[factor_index]
            if target != 0:
                # The edit did not make this factor measurably different: never label it 0.
                controlled_stats[f"{factor}:dropped_oracle_{'unobservable' if target is None and oracle['scores'][factor] is None else 'not_negative'}"] += 1
                continue
            controlled_stats[f"{factor}:kept"] += 1
            labels = [None]*len(FACTORS)
            labels[factor_index] = 0
            variants.append((factor+"_negative", variant, labels, oracle))
        for kind, variant, labels, *known in variants:
            item = materialize_record(variant, out/"audio", name+"_"+kind, render_engine,
                                      variant_spec(render_engine, base, name+"_"+kind, record["split"], kind))
            pairs.append(pair_entry(base, item, record["split"], kind, labels, [record["original_id"]],
                                    oracle=known[0] if known else factor_similarity(crop, variant)))
        if ctx["disguise_levels"] and has_melody:
            pairs.extend(disguise_pairs({**crop, "original_id": name}, base, out, record["split"],
                                        ctx["disguise_levels"], seed, cutoffs=cutoffs, original_id=record["original_id"],
                                        renderer=render_engine))
    return pairs, controlled_stats


def prepare_real(out, pop909=None, slakh=None, slakh_redux=None, structure_root=None,
                 max_originals=0, max_segments=0, seed=42, mined_negatives=0, disguise_levels=(), renderer="oscillator",
                 audio_format="wav", workers=1):
    """``mined_negatives``: cross-song shared-progression hard negatives (POP909 chords needed).
    ``disguise_levels``: simulated-plagiarism ladder per crop, targets from corpus cut-offs.
    ``workers`` > 1 renders songs in forked processes; the manifest equals the serial one."""
    import time
    started = time.perf_counter()
    records = []
    if pop909:
        pop = load_pop909(pop909, structure_root)
        membership = apply_duplicate_groups(split_originals([r["original_id"] for r in pop], seed))
        for r in pop:
            r["split"] = membership[r["original_id"]]
        records.extend(pop)
    if slakh:
        if not slakh_redux:
            raise ValueError("--slakh-redux is required; legacy Slakh splits may leak duplicate MIDI")
        records.extend(load_slakh(slakh, slakh_redux))
    if not records:
        raise ValueError("No MIDI records found")
    membership = {r["original_id"]: r["split"] for r in records}
    # Optional sample limit is applied after the full corpus split is established.
    if max_originals:
        records = records[:max_originals]
    out = Path(out)
    from collections import Counter
    from .controlled_negatives import CONTROLLED_VERSION, donor_pool
    from .render import Renderer
    from .synthetic import ORACLE_TARGET_CUTOFFS
    try:
        cutoffs, cutoff_source = null_cutoffs(records, seed), "corpus_train_null"
    except ValueError:
        cutoffs, cutoff_source = ORACLE_TARGET_CUTOFFS, "synthetic_provisional_fallback"
    if (mined_negatives or disguise_levels) and cutoff_source != "corpus_train_null":
        raise ValueError("Mining/disguise targets need corpus cut-offs: use at least two train songs")
    render_engine = Renderer(renderer, seed, audio_format=audio_format) if isinstance(renderer, str) else renderer
    _CTX.clear()
    _CTX.update(out=out, seed=seed, cutoffs=cutoffs, renderer=render_engine, donors=donor_pool(records),
                max_segments=max_segments, disguise_levels=tuple(disguise_levels))
    pairs, controlled_stats = [], Counter()
    for song_pairs, counts in _parallel_map(_record_pairs, records, workers):
        pairs.extend(song_pairs)
        controlled_stats.update(counts)
    mining = None
    if mined_negatives:
        mined, mining = mined_progression_pairs(records, out, cutoffs, mined_negatives, seed, render_engine, workers)
        pairs.extend(mined)
    manifest = dict(schema_version=1, seed=seed, split_originals=membership, pairs=pairs, insertion_cases=[],
                    factors=list(FACTORS), oracle_version=ORACLE_VERSION, oracle_target_cutoffs=cutoffs,
                    oracle_cutoff_source=cutoff_source, chord_vocabulary=CHORD_VOCABULARY, render=render_engine.describe(),
                    controlled_negatives=dict(version=CONTROLLED_VERSION, counts=dict(sorted(controlled_stats.items()))),
                    mined_negatives=mining, disguise_levels=list(disguise_levels), provenance=dict(pop909=pop909, slakh=slakh, slakh_redux=slakh_redux),
                    selected_originals=sorted(r["original_id"] for r in records),
                    build=dict(workers=workers, seconds=round(time.perf_counter()-started, 1)),
                    note="Real MIDI rendered with fixed oscillator for controlled augmentation; Slakh original mix/stem paths remain in annotations. Slakh melody is unavailable unless separately annotated.")
    save_json(out/"manifest.json", manifest)
    return manifest
