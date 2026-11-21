"""Check the score oracle and generators on real POP909 MIDI (no audio, no GPU).

Measures: (1) oracle runtime on full songs, (2) the chord-constrained hard
negative on real 10 s crops, (3) the per-factor oracle distribution of
unrelated crops from different songs, which is what the target cut-offs must
sit against, and (4) how many cross-song windows share a key-invariant chord
progression (candidate "same progression, different melody" hard negatives).
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from src.data import apply_duplicate_groups, load_pop909, save_json, split_originals
from src.features import FACTORS
from src.hard_negative_mining import mine_shared_progressions
from src.prepare import crop_record
from src.score_oracle import chord_tokens, cutoffs_from_null, factor_similarity
from src.synthetic import ORACLE_TARGET_CUTOFFS, hard_negative


def crops(record, length=10., hop=10.):
    for start in np.arange(0, max(0., record["duration"]-length)+1e-9, hop):
        crop = crop_record(record, float(start), float(start+length))
        if len(crop["melody"]) >= 8:
            yield float(start), crop


def progression_keys(record, n):
    """Key-invariant n-chord windows: (root interval to previous, quality) tokens."""
    tokens = chord_tokens(record)
    rel = [(0, tokens[0][1])] + [((b[0]-a[0]) % 12, b[1]) for a, b in zip(tokens, tokens[1:])] if tokens else []
    for i in range(1, len(rel)-n+2):
        yield i, tuple(rel[i:i+n-1])  # n chords -> n-1 transitions (first token dropped)


def percentiles(values):
    values = [v for v in values if v is not None]
    return dict(n=len(values), p10=round(float(np.percentile(values, 10)), 3),
                p50=round(float(np.percentile(values, 50)), 3), p90=round(float(np.percentile(values, 90)), 3),
                p99=round(float(np.percentile(values, 99)), 3)) if values else dict(n=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pop909", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--songs", type=int, default=0, help="0 = all")
    p.add_argument("--unrelated-pairs", type=int, default=600)
    p.add_argument("--hard-negative-crops", type=int, default=300)
    p.add_argument("--progression-length", type=int, default=8)
    p.add_argument("--mined-pairs", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261116)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    t = time.time()
    records = load_pop909(args.pop909)
    if args.songs:
        records = records[:args.songs]
    load_seconds = time.time()-t
    split = apply_duplicate_groups(split_originals([r["original_id"] for r in records], 42))
    report = dict(songs=len(records), load_seconds=round(load_seconds, 1), seed=args.seed,
                  cutoffs=ORACLE_TARGET_CUTOFFS)

    # (1) full-song oracle cost
    times = []
    for i in range(5):
        a, b = records[2*i], records[2*i+1]
        t = time.time(); factor_similarity(a, b); times.append(time.time()-t)
    report["full_song_oracle_seconds"] = dict(mean=round(float(np.mean(times)), 2), max=round(float(np.max(times)), 2),
                                              melody_notes_mean=int(np.mean([len(r["melody"]) for r in records])))

    # (2) hard negative on real crops
    pool = [(r["original_id"], s, c) for r in records for s, c in crops(r)]
    report["crops_with_melody"] = len(pool)
    chosen = rng.choice(len(pool), size=min(args.hard_negative_crops, len(pool)), replace=False)
    hn = collections.defaultdict(list)
    for k in chosen:
        sid, start, crop = pool[k]
        h = hard_negative(crop)
        scores = factor_similarity(crop, h)["scores"]
        hn["met"].append(h["transform"]["oracle"]["met"])
        hn["attempt"].append(h["transform"]["attempt"])
        for f in FACTORS:
            hn[f].append(scores[f])
    report["hard_negative_real_crops"] = dict(
        n=len(chosen), target_met_rate=round(float(np.mean(hn["met"])), 3),
        mean_attempts=round(float(np.mean(hn["attempt"]))+1, 2),
        scores={f: percentiles(hn[f]) for f in FACTORS})

    # (3) unrelated crops from two different songs, same split only
    by_split = collections.defaultdict(list)
    for k, (sid, start, crop) in enumerate(pool):
        by_split[split[sid]].append(k)
    unrelated = collections.defaultdict(list)
    drawn = 0
    while drawn < args.unrelated_pairs:
        ks = by_split["train"]
        i, j = rng.choice(ks, 2, replace=False)
        if pool[i][0] == pool[j][0]:
            continue
        scores = factor_similarity(pool[i][2], pool[j][2])["scores"]
        for f in FACTORS:
            unrelated[f].append(scores[f])
        drawn += 1
    report["unrelated_real_crops"] = {f: percentiles(unrelated[f]) for f in FACTORS}
    report["unrelated_scope"] = "train-split crops from two different songs"
    def rates(cutoffs):
        return {f: dict(would_be_positive=round(float(np.mean([v >= cutoffs[f]["positive_min"] for v in unrelated[f] if v is not None])), 3),
                        masked=round(float(np.mean([cutoffs[f]["negative_max"] < v < cutoffs[f]["positive_min"]
                                                    for v in unrelated[f] if v is not None])), 3)) for f in FACTORS}
    report["unrelated_target_rates_synthetic_cutoffs"] = rates(ORACLE_TARGET_CUTOFFS)
    real = cutoffs_from_null(unrelated)
    report["recommended_cutoffs_train_null"] = real
    # Rates on the same draws are optimistic by construction; check on validation crops.
    held = collections.defaultdict(list)
    for _ in range(min(args.unrelated_pairs, 300)):
        while True:
            i, j = rng.choice(by_split["validation"], 2, replace=False)
            if pool[i][0] != pool[j][0]:
                break
        scores = factor_similarity(pool[i][2], pool[j][2])["scores"]
        for f in FACTORS:
            held[f].append(scores[f])
    unrelated = held
    report["validation_unrelated_rates_recommended_cutoffs"] = rates(real)

    # (4) cross-song shared progressions as hard-negative candidates
    n = args.progression_length
    index = collections.defaultdict(set)
    for r in records:
        for _, key in progression_keys(r, n):
            index[key].add(r["original_id"])
    shared = {k: v for k, v in index.items() if len(v) > 1}
    songs_per_key = sorted((len(v) for v in shared.values()), reverse=True)
    pair_count = sum(len(v)*(len(v)-1)//2 for v in shared.values())
    same_split_pairs = sum(sum(c*(c-1)//2 for c in collections.Counter(split[s] for s in v).values()) for v in shared.values())
    report["shared_progressions"] = dict(
        chords=n, distinct_windows=len(index), shared_by_2plus_songs=len(shared),
        song_pairs_total=pair_count, song_pairs_within_split=same_split_pairs,
        top_songs_per_window=songs_per_key[:10],
        songs_touching_a_shared_window=len(set().union(*shared.values())) if shared else 0)
    t = time.time()
    melody_cut = real["pitch_intervals"]
    mined = mine_shared_progressions(records, split, n=n, max_pairs=args.mined_pairs, seed=args.seed,
                                     melody_negative_max=melody_cut["negative_max"],
                                     melody_shared_min=melody_cut["positive_min"])
    negatives = mined["negatives"]
    report["mined_shared_progression"] = dict(
        **mined["stats"], seconds=round(time.time()-t, 1),
        negative_scores={f: percentiles([x["oracle"]["scores"][f] for x in negatives]) for f in FACTORS},
        negative_window_seconds=percentiles([x["a"]["end"]-x["a"]["start"] for x in negatives]),
        negative_root_shift_nonzero=round(float(np.mean([x["root_shift"] != 0 for x in negatives])), 3) if negatives else None,
        melody_also_shared_examples=[dict(a=x["a"], b=x["b"], melody=x["oracle"]["scores"]["pitch_intervals"])
                                     for x in mined["melody_also_shared"][:10]])
    out = Path(args.out)
    save_json(out/"mined_shared_progression.json", mined)
    save_json(out/"pop909_generation_audit.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
