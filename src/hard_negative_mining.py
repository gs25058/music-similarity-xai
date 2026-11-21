"""Mine real "same progression, different melody" pairs from an annotated corpus.

Two windows from *different* songs in the *same* split that share a
key-invariant n-chord progression are candidates. The oracle then decides:
low melody similarity -> hard negative; high melody similarity is kept apart as
``melody_also_shared`` (possible genuine borrowing, never used as a negative).
Nothing is rendered or labelled by the progression match alone.
"""
import collections

import numpy as np

from .score_oracle import chord_family, factor_similarity

MINER_VERSION = "shared_progression_miner_v1"


def chord_events(record):
    """Merged (start, end, (root, family)) events, N/unknown chords dropped."""
    events = []
    for chord in sorted(record.get("chords", []), key=lambda c: c["start"]):
        parsed = chord_family(chord)
        if parsed is None:
            continue
        if events and events[-1][2] == parsed and abs(events[-1][1]-chord["start"]) < .05:
            events[-1] = (events[-1][0], chord["end"], parsed)
        else:
            events.append((chord["start"], chord["end"], parsed))
    return events


def progression_windows(record, n=8, max_seconds=16.):
    """Key-invariant n-chord windows: first family, then (root interval, family) steps."""
    events = chord_events(record)
    for i in range(len(events)-n+1):
        window = events[i:i+n]
        start, end = window[0][0], window[-1][1]
        if end-start > max_seconds:
            continue
        key = (window[0][2][1],)+tuple(((b[2][0]-a[2][0]) % 12, b[2][1]) for a, b in zip(window, window[1:]))
        yield start, end, window[0][2][0], key


def mine_shared_progressions(records, split, n=8, max_pairs=500, max_per_key=3, seed=0,
                             melody_negative_max=.25, melody_shared_min=.5, max_songs_per_key=12):
    """Returns dict(negatives=[...], melody_also_shared=[...], stats=...).

    ``max_songs_per_key`` drops the most generic progressions (shared by many
    songs) from candidate generation, so mined negatives are not dominated by
    one cliché; the dropped counts are reported in ``stats``.
    """
    from .prepare import crop_record
    rng = np.random.default_rng(seed)
    by_id = {r["original_id"]: r for r in records}
    index = collections.defaultdict(list)
    for r in records:
        for start, end, root, key in progression_windows(r, n):
            index[key].append((r["original_id"], start, end, root))
    keys = [k for k, v in index.items() if len({x[0] for x in v}) > 1]
    generic = [k for k in keys if len({x[0] for x in index[k]}) > max_songs_per_key]
    usable = [k for k in keys if k not in set(generic)]
    rng.shuffle(usable)
    negatives, shared, seen, examined = [], [], set(), 0
    for key in usable:
        occurrences = index[key]
        # one window per song for this key, then all within-split pairs of different songs
        first = {}
        for occ in occurrences:
            first.setdefault(occ[0], occ)
        songs = sorted(first)
        candidates = [(a, b) for i, a in enumerate(songs) for b in songs[i+1:] if split[a] == split[b]]
        rng.shuffle(candidates)
        for a, b in candidates[:max_per_key]:
            pair_key = tuple(sorted((a, b)))
            if pair_key in seen:
                continue
            seen.add(pair_key)
            (_, sa, ea, ra), (_, sb, eb, rb) = first[a], first[b]
            crop_a, crop_b = crop_record(by_id[a], sa, ea), crop_record(by_id[b], sb, eb)
            oracle = factor_similarity(crop_a, crop_b)
            examined += 1
            item = dict(a=dict(original_id=a, start=round(sa, 3), end=round(ea, 3)),
                        b=dict(original_id=b, start=round(sb, 3), end=round(eb, 3)),
                        split=split[a], progression=[list(x) if isinstance(x, tuple) else x for x in key],
                        root_shift=(rb-ra) % 12, oracle=oracle, miner=MINER_VERSION)
            melody = oracle["scores"]["pitch_intervals"]
            if melody is None:
                continue
            if melody <= melody_negative_max:
                negatives.append(item)
            elif melody >= melody_shared_min:
                shared.append(item)
            if len(negatives) >= max_pairs:
                break
        if len(negatives) >= max_pairs:
            break
    stats = dict(n=n, shared_keys=len(keys), generic_keys_dropped=len(generic), examined_pairs=examined,
                 negatives=len(negatives), melody_also_shared=len(shared),
                 melody_negative_max=melody_negative_max, melody_shared_min=melody_shared_min,
                 negatives_by_split=dict(collections.Counter(x["split"] for x in negatives)))
    return dict(negatives=negatives, melody_also_shared=shared, stats=stats)
