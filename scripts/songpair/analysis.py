"""SMP follow-ups: localisation by alignment paths, vocal rhythm, and an error analysis of missed plagiarism segments."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.songpair.alignment import (
    FPS,
    HOP,
    RHYTHM_WEIGHT,
    WIN,
    multi_scale_melody,
    multi_scale_rhythm,
    route_matrix,
    through,
)
from src.songpair.key_elements import track_to_notes
from src.songpair.scoring import SMP_CSV, available_songs, load_scorer, smp_pairs, smp_track
from src.songpair.vocal_rhythm import ioi_ratios, ratio_alignment
from src.utils import auc, save_json

MATRICES = ("raw10", "multi", "multi_rhythm", "through", "through_multi")
RELATIONS = ("all", "plag", "remake")
FLAGS = ("time_offset", "no_vocal_route", "weak_transcription", "rhythm_kept", "harmony_shared")
SHEET_COLUMNS = (
    "pair",
    "a_title",
    "b_title",
    "ta",
    "tb",
    "link_a",
    "link_b",
    "melody",
    "melody_q95",
    "row_rank",
    "row_windows",
    "offset_a_s",
    "offset_b_s",
    "both_vocal",
    "voiced_a",
    "voiced_b",
    "notes_a",
    "notes_b",
    "ioi_rhythm",
    "harmony",
    "flags",
    "listen_category",
    "listen_note",
)


def pair_matrices(a, b):
    raw, shift, _ = route_matrix(a, b, WIN)
    multi = multi_scale_melody(a, b)
    combined = multi + RHYTHM_WEIGHT * multi_scale_rhythm(a, b)
    return dict(
        raw10=raw,
        multi=multi,
        multi_rhythm=combined,
        through=through(combined, shift),
        through_multi=through(multi, shift),
    )


def nearest(starts, t):
    return int(np.argmin(np.abs(starts - t)))


def segment_rows(segments, pairs, songs, rng):
    memo = {}

    def matrices(a, b):
        if (a, b) not in memo:
            memo[a, b] = pair_matrices(songs.get(a), songs.get(b))
        return memo[a, b]

    rows = []
    for s in segments:
        starts_a, starts_b = songs.get(s["a"])["starts"], songs.get(s["b"])["starts"]
        annotated = [nearest(starts_b, x["tb"]) for x in segments if x["pair"] == s["pair"]]
        far = [q for q in range(len(starts_b)) if all(abs(q - u) * HOP >= 20 for u in annotated)]
        within = int(rng.choice(far)) if far else None
        other = pairs[int(rng.choice([k for k in pairs if k != s["pair"]]))]
        cross = int(rng.integers(len(songs.get(other["b"])["starts"])))
        rows.append(
            dict(
                segment=s,
                starts_a=starts_a,
                starts_b=starts_b,
                own=matrices(s["a"], s["b"]),
                other=matrices(s["a"], other["b"]),
                i=nearest(starts_a, s["ta"]),
                j=nearest(starts_b, s["tb"]),
                within=within,
                cross=cross,
            )
        )
    return rows


def localisation(rows, m):
    pos = [r["own"][m][r["i"], r["j"]] for r in rows]
    within = [r["own"][m][r["i"], r["within"]] for r in rows if r["within"] is not None]
    cross = [r["other"][m][r["i"], r["cross"]] for r in rows]
    errors = np.array(
        [[abs(r["starts_b"][k] - r["segment"]["tb"]) for k in np.argsort(r["own"][m][r["i"]])[::-1][:3]] for r in rows]
    )
    return dict(
        auc_within=auc(pos, within),
        auc_cross=auc(pos, cross),
        hit1=float((errors[:, 0] <= 5).mean()),
        hit3=float((errors <= 5).any(1).mean()),
        median_error_s=float(np.median(errors[:, 0])),
        n=len(rows),
    )


def vocal_notes(track, start):
    with np.load(track) as d:
        window = slice(int(start * FPS), int(start * FPS) + int(WIN * FPS))
        midi, conf = d["midi"][window], d["confidence"][window]
    voiced = float(np.mean(np.isfinite(midi) & (conf >= 0.5))) if len(midi) else 0.0
    return track_to_notes(midi, conf), voiced


def vocal_rhythm_null(manifest, songs, have, count, rng):
    """Rhythm scores of random vocal windows from FMA validation songs by different artists."""

    def track(x):
        return Path(f"results/full/window_eval/pitch_tracks/crepe/{x['track_id']:06d}_vocals.npz")

    val = [x for x in json.loads(Path(manifest).read_text())["songs"] if x["split"] == "validation"]
    val = [x for x in val if track(x).exists() and f"fma_{x['track_id']}" in have]
    null, tries = [], 0
    while len(null) < count and tries < count * 20:
        tries += 1
        x, y = (val[k] for k in rng.choice(len(val), 2, replace=False))
        if x["artist_id"] == y["artist_id"]:
            continue
        sx, sy = songs.get(f"fma_{x['track_id']}"), songs.get(f"fma_{y['track_id']}")
        ix, iy = rng.integers(len(sx["starts"])), rng.integers(len(sy["starts"]))
        if not (sx["active"][ix] and sy["active"][iy]):
            continue
        score = ratio_alignment(
            ioi_ratios(vocal_notes(track(x), sx["starts"][ix])[0]),
            ioi_ratios(vocal_notes(track(y), sy["starts"][iy])[0]),
        )
        if score is not None:
            null.append(score)
    return null


def add_vocal_rhythm(rows):
    for r in rows:
        track_a, track_b = smp_track(r["segment"]["a"]), smp_track(r["segment"]["b"])
        (na, va), (nb, vb) = vocal_notes(track_a, r["starts_a"][r["i"]]), vocal_notes(track_b, r["starts_b"][r["j"]])
        r.update(
            ioi=ratio_alignment(ioi_ratios(na), ioi_ratios(nb)),
            ioi_within=None,
            voiced=(va, vb),
            notes=(len(na), len(nb)),
        )
        if r["within"] is not None:
            r["ioi_within"] = ratio_alignment(
                ioi_ratios(na), ioi_ratios(vocal_notes(track_b, r["starts_b"][r["within"]])[0])
            )


def rhythm_summary(rows, q95):
    pos = [r["ioi"] for r in rows if r["ioi"] is not None]
    return dict(
        n=len(rows),
        measurable=len(pos),
        above_q95=float(np.mean([x >= q95 for x in pos])) if pos else None,
        auc_within=auc(pos, [r["ioi_within"] for r in rows if r["ioi_within"] is not None]),
        median=float(np.median(pos)) if pos else None,
    )


def best_nearby(r, j, ta, tb):
    """Best cell sharing a row or column with (i, j) and 3-20 s away from it, with its time offsets."""
    raw, best, offset = r["own"]["raw10"], r["own"]["raw10"][r["i"], j], (0.0, 0.0)
    for q, t in enumerate(r["starts_b"]):
        if 3 < abs(t - tb) <= 20 and raw[r["i"], q] > best:
            best, offset = raw[r["i"], q], (0.0, float(t - tb))
    for q, t in enumerate(r["starts_a"]):
        if 3 < abs(t - ta) <= 20 and raw[q, j] > best:
            best, offset = raw[q, j], (float(t - ta), 0.0)
    return best, offset


def offset_hit(r, j, tb, threshold):
    """A nearby cell passes the threshold while (i, j) does not."""
    return bool(r["own"]["raw10"][r["i"], j] < threshold <= best_nearby(r, j, r["segment"]["ta"], tb)[0])


def diagnose(r, pair, songs, key_elements, thresholds, ioi_q95):
    s, row = r["segment"], r["own"]["raw10"][r["i"]]
    score = row[r["j"]]
    best, offset = best_nearby(r, r["j"], s["ta"], s["tb"])
    both_vocal = bool(songs.get(s["a"])["active"][r["i"]] and songs.get(s["b"])["active"][r["j"]])
    harmony = key_elements.get((s["a"], s["b"], s["ta"], s["tb"]), {}).get("harmony_score")
    tests = (
        best >= thresholds["melody"] > score,
        not both_vocal,
        min(r["voiced"]) < 0.3 or min(r["notes"]) < 8,
        r["ioi"] is not None and r["ioi"] >= ioi_q95,
        harmony is not None and harmony >= thresholds["harmony"],
    )
    link = "https://www.youtube.com/watch?v={}&t={}s"
    return dict(
        pair=s["pair"],
        a_title=pair["title_a"],
        b_title=pair["title_b"],
        ta=s["ta"],
        tb=s["tb"],
        melody=float(score),
        melody_q95=thresholds["melody"],
        row_rank=int((row > score).sum()) + 1,
        row_windows=len(row),
        best_nearby=float(best),
        offset_a_s=offset[0],
        offset_b_s=offset[1],
        both_vocal=both_vocal,
        voiced_a=round(r["voiced"][0], 2),
        voiced_b=round(r["voiced"][1], 2),
        notes_a=r["notes"][0],
        notes_b=r["notes"][1],
        ioi_rhythm=r["ioi"],
        harmony=harmony,
        flags=[f for f, on in zip(FLAGS, tests) if on],
        link_a=link.format(s["a"].removeprefix("smp_"), int(s["ta"])),
        link_b=link.format(s["b"].removeprefix("smp_"), int(s["tb"])),
    )


def error_summary(rows, missed, found, threshold):
    def rates(cases):
        return {f: float(np.mean([f in d["flags"] for d in cases])) if cases else None for f in FLAGS}

    control = [
        offset_hit(r, r["within"], r["starts_b"][r["within"]], threshold) for r in rows if r["within"] is not None
    ]
    return dict(
        plag_segments=len(rows),
        missed=len(missed),
        found=len(found),
        flag_rates=dict(missed=rates(missed), found=rates(found)),
        no_flag_missed=float(np.mean([not d["flags"] for d in missed])) if missed else None,
        missed_pairs=len({d["pair"] for d in missed}),
        time_offset_control=dict(
            rate=float(np.mean(control)),
            positives_rate=float(np.mean([offset_hit(r, r["j"], r["segment"]["tb"], threshold) for r in rows])),
        ),
    )


def write_listening_sheet(path, missed, count):
    """Lowest melody scores first, at most two segments per song pair."""
    chosen, per_pair = [], {}
    for d in sorted(missed, key=lambda d: d["melody"]):
        if per_pair.get(d["pair"], 0) < 2 and len(chosen) < count:
            per_pair[d["pair"]] = per_pair.get(d["pair"], 0) + 1
            chosen.append(d)
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, SHEET_COLUMNS)
        writer.writeheader()
        for d in chosen:
            writer.writerow({**{c: d.get(c, "") for c in SHEET_COLUMNS}, "flags": " ".join(d["flags"])})
    print(f"wrote {path} ({len(chosen)} rows)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", default="results/full/songpair/features")
    p.add_argument("--encoder", default="checkpoints/full/melody_equivariant.pt")
    p.add_argument("--heads", default="checkpoints/full/heads_mix.pt")
    p.add_argument("--csv", default=SMP_CSV)
    p.add_argument("--key-elements", default="results/full/songpair/key_elements.json")
    p.add_argument("--fma-manifest", default="data/fma_eval_20261121/manifest.json")
    p.add_argument("--null", type=int, default=2000)
    p.add_argument("--listen", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/full/songpair/analysis.json")
    p.add_argument("--sheet", default="results/full/songpair/missed_plagiarism_listening.csv")
    args = p.parse_args()
    songs, _ = load_scorer(args.encoder, args.heads, args.features)
    have, rng = available_songs(args.features), np.random.default_rng(args.seed)
    pairs, segments = smp_pairs(args.csv, have)
    print(f"{len(pairs)} song pairs, {len(segments)} segments", flush=True)
    rows = segment_rows(segments, pairs, songs, rng)
    groups = {rel: [r for r in rows if rel in ("all", r["segment"]["relation"])] for rel in RELATIONS}
    located = {rel: {m: localisation(group, m) for m in MATRICES} for rel, group in groups.items()}
    print(json.dumps(located, indent=1), flush=True)

    null = vocal_rhythm_null(args.fma_manifest, songs, have, args.null, rng)
    q95 = float(np.percentile(null, 95))
    add_vocal_rhythm(rows)
    rhythm = dict(q95=q95, null_windows=len(null), **{rel: rhythm_summary(group, q95) for rel, group in groups.items()})
    print(json.dumps(rhythm, indent=1), flush=True)

    measured = json.loads(Path(args.key_elements).read_text())
    key_elements, thresholds = (
        {(x["a"], x["b"], x["ta"], x["tb"]): x for x in measured["segments"]},
        measured["thresholds"],
    )
    cases = [diagnose(r, pairs[r["segment"]["pair"]], songs, key_elements, thresholds, q95) for r in groups["plag"]]
    missed = [d for d in cases if d["melody"] < d["melody_q95"] and d["row_rank"] > 3]
    errors = error_summary(groups["plag"], missed, [d for d in cases if d not in missed], thresholds["melody"])
    print(json.dumps(errors, indent=1), flush=True)
    write_listening_sheet(args.sheet, missed, args.listen)
    save_json(args.out, dict(localisation=located, vocal_ioi_rhythm=rhythm, error_analysis=errors, missed=missed))


if __name__ == "__main__":
    main()
