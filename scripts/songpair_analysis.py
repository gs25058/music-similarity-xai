"""SMP follow-ups on the song-pair matrices (no training, constants fixed before looking at SMP):

1. Localisation from the alignment: a path-smoothed matrix (best local path *through* each cell =
   forward + backward Smith-Waterman - cell) replaces the single-cell row maximum.
2. Vocal IOI rhythm (src/vocal_rhythm.py) as a rhythm factor for the vocal route; threshold = q95 of
   unrelated FMA validation windows (different artists), as for the other factors.
3. Error analysis of missed plagiarism segments: automatic proxies (time offset, no vocal route,
   weak transcription, rhythm kept / harmony shared while the melody differs) and a listening sheet
   with YouTube links at the annotated times. The proxies are hints for listening, not labels.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

from songpair_eval import SCALES, THETA, RHYTHM_WEIGHT, HOP, Songs, auc, normalise, route_matrix, sw_table
from src.key_elements import track_to_notes
from src.vocal_rhythm import ioi_ratios, ratio_alignment

FPS, WIN = 20, 10.


def through(norm, shift):
    """Score of the best local path passing through each cell."""
    fwd = sw_table(norm, shift)[0]
    bwd = sw_table(np.ascontiguousarray(norm[::-1, ::-1]), np.ascontiguousarray(shift[::-1, ::-1]))[0][::-1, ::-1]
    return fwd+bwd-(norm-THETA)


def vocal_notes(track, start, seconds=WIN):
    with np.load(track) as d:
        midi, conf = d["midi"], d["confidence"]
    s = int(start*FPS)
    m, c = midi[s:s+int(seconds*FPS)], conf[s:s+int(seconds*FPS)]
    voiced = float(np.mean(np.isfinite(m) & (c >= .5))) if len(m) else 0.
    return track_to_notes(m, c), voiced


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="results/full/songpair/features")
    p.add_argument("--encoder", default="checkpoints/full/melody_equivariant.pt")
    p.add_argument("--heads", default="checkpoints/full/heads_mix.pt")
    p.add_argument("--csv", default="data/external/smp_dataset/smp_dataset.csv")
    p.add_argument("--key-elements", default="results/full/songpair/key_elements.json")
    p.add_argument("--fma-manifest", default="data/fma_eval_20261121/manifest.json")
    p.add_argument("--null", type=int, default=2000)
    p.add_argument("--listen", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/full/songpair/analysis.json")
    p.add_argument("--sheet", default="results/full/songpair/missed_plagiarism_listening.csv")
    args = p.parse_args()
    from src.melody_encoder import EquivariantMelodyEncoder
    from src.model import FactorModel
    torch.set_num_threads(8)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    e = torch.load(args.encoder, map_location=dev, weights_only=True)
    enc = EquivariantMelodyEncoder(**e["config"]).to(dev).eval()
    enc.load_state_dict(e["state_dict"])
    ck = torch.load(args.heads, map_location="cpu", weights_only=True)
    model = FactorModel(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    songs = Songs(args.features, enc, model.heads["rhythm"].to(dev).eval(), dev)
    fd = Path(args.features)
    have = {f.stem for f in fd.glob("*.npz")}
    vid = lambda u: re.search(r"(?:v=|youtu\.be/)([\w-]{11})", u).group(1)
    pairs, segs = {}, []
    for r in csv.DictReader(open(args.csv, encoding="utf-8")):
        a, b = f"smp_{vid(r['ori_link'])}", f"smp_{vid(r['comp_link'])}"
        if a not in have or b not in have:
            continue
        key = int(r["pair_number"])
        pairs.setdefault(key, dict(a=a, b=b, relation=r["relation"], ta_title=r["ori_title"], tb_title=r["comp_title"],
                                   a_link=r["ori_link"], b_link=r["comp_link"]))
        for ta, tb in zip(json.loads(r["ori_times"]), json.loads(r["comp_times"])):
            segs.append(dict(pair=key, a=a, b=b, ta=float(ta), tb=float(tb), relation=r["relation"]))
    track = lambda s: f"results/full/smp/pitch_tracks/crepe/{s.removeprefix('smp_')}_vocals.npz"
    print(f"{len(pairs)} song pairs, {len(segs)} segments", flush=True)

    # matrices per song pair (same construction as songpair_eval)
    mats = {}
    def mat(a, b):
        if (a, b) not in mats:
            A, B = songs.get(a), songs.get(b)
            raw, shift, both = route_matrix(A, B, 10.)
            multi = np.mean([normalise(*route_matrix(A, B, L)[::2]) for L in SCALES], 0)
            rh = np.mean([normalise(A["rhythm"][L] @ B["rhythm"][L].T) for L in SCALES], 0)
            mr = multi+RHYTHM_WEIGHT*rh
            mats[(a, b)] = dict(raw10=raw, multi=multi, multi_rhythm=mr, through=through(mr, shift), through_multi=through(multi, shift))
        return mats[(a, b)]

    rng = np.random.default_rng(args.seed)
    cell = lambda st, t: int(np.argmin(np.abs(st-t)))
    rows = []
    for s in segs:
        v = mat(s["a"], s["b"])
        A, B = songs.get(s["a"]), songs.get(s["b"])
        i, j = cell(A["starts"], s["ta"]), cell(B["starts"], s["tb"])
        annotated = [cell(B["starts"], x["tb"]) for x in segs if x["pair"] == s["pair"]]
        far = [q for q in range(len(B["starts"])) if all(abs(q-u)*HOP >= 20 for u in annotated)]
        qj = int(rng.choice(far)) if far else None
        others = [k for k in pairs if k != s["pair"]]
        o = pairs[int(rng.choice(others))]
        w = mat(s["a"], o["b"])
        oj = int(rng.integers(len(songs.get(o["b"])["starts"])))
        rows.append(dict(s=s, v=v, w=w, i=i, j=j, qj=qj, oj=oj))
        if len(rows) % 100 == 0:
            print(f"segments {len(rows)}/{len(segs)}", flush=True)

    # 1. localisation and segment AUC per matrix
    def evaluate(sel, m):
        pos = [r["v"][m][r["i"], r["j"]] for r in sel]
        within = [r["v"][m][r["i"], r["qj"]] for r in sel if r["qj"] is not None]
        cross = [r["w"][m][r["i"], r["oj"]] for r in sel]
        h1, h3, err = [], [], []
        for r in sel:
            st = songs.get(r["s"]["b"])["starts"]
            order = np.argsort(r["v"][m][r["i"]])[::-1][:3]
            ok = [abs(st[k]-r["s"]["tb"]) <= 5 for k in order]
            h1.append(ok[0]); h3.append(any(ok)); err.append(abs(st[order[0]]-r["s"]["tb"]))
        return dict(auc_within=auc(pos, within), auc_cross=auc(pos, cross), hit1=float(np.mean(h1)), hit3=float(np.mean(h3)),
                    median_error_s=float(np.median(err)), n=len(sel))
    loc = {rel: {m: evaluate([r for r in rows if rel == "all" or r["s"]["relation"] == rel], m)
                 for m in ("raw10", "multi", "multi_rhythm", "through", "through_multi")} for rel in ("all", "plag", "remake")}
    print(json.dumps(loc, indent=1, default=float), flush=True)

    # 2. vocal IOI rhythm: null from FMA validation originals, different artists
    man = json.load(open(args.fma_manifest))
    val = [x for x in man["songs"] if x["split"] == "validation"]
    ftrack = lambda x: f"results/full/window_eval/pitch_tracks/crepe/{x['track_id']:06d}_vocals.npz"
    val = [x for x in val if Path(ftrack(x)).exists() and f"fma_{x['track_id']}" in have]
    def ratios_at(tr, start):
        notes, voiced = vocal_notes(tr, start)
        return ioi_ratios(notes), voiced, len(notes)
    null = []
    tries = 0
    while len(null) < args.null and tries < args.null*20:
        tries += 1
        x, y = rng.choice(len(val), 2, replace=False)
        if val[x]["artist_id"] == val[y]["artist_id"]:
            continue
        sx, sy = songs.get(f"fma_{val[x]['track_id']}"), songs.get(f"fma_{val[y]['track_id']}")
        ix, iy = rng.integers(len(sx["starts"])), rng.integers(len(sy["starts"]))
        if not (sx["active"][ix] and sy["active"][iy]):
            continue
        sc = ratio_alignment(ratios_at(ftrack(val[x]), sx["starts"][ix])[0], ratios_at(ftrack(val[y]), sy["starts"][iy])[0])
        if sc is not None:
            null.append(sc)
    ioi_q95 = float(np.percentile(null, 95))
    print(f"IOI rhythm null: {len(null)} vocal windows from {len(val)} FMA validation songs, q95={ioi_q95:.3f}", flush=True)
    for r in rows:
        s = r["s"]
        ra, va, na = ratios_at(track(s["a"]), songs.get(s["a"])["starts"][r["i"]])
        rb, vb, nb = ratios_at(track(s["b"]), songs.get(s["b"])["starts"][r["j"]])
        r["ioi"] = ratio_alignment(ra, rb)
        r["voiced"], r["notes"] = (va, vb), (na, nb)
        if r["qj"] is not None:
            r["ioi_within"] = ratio_alignment(ra, ratios_at(track(s["b"]), songs.get(s["b"])["starts"][r["qj"]])[0])
    def ioi_summary(sel):
        pos = [r["ioi"] for r in sel if r["ioi"] is not None]
        within = [r["ioi_within"] for r in sel if r.get("ioi_within") is not None]
        return dict(n=len(sel), measurable=len(pos), above_q95=float(np.mean([x >= ioi_q95 for x in pos])) if pos else None,
                    auc_within=auc(pos, within), median=float(np.median(pos)) if pos else None)
    ioi = dict(q95=ioi_q95, null_windows=len(null), **{rel: ioi_summary([r for r in rows if rel == "all" or r["s"]["relation"] == rel])
                                                       for rel in ("all", "plag", "remake")})
    print(json.dumps(ioi, indent=1), flush=True)

    # 3. error analysis of missed plagiarism segments
    ke = {(x["a"], x["b"], x["ta"], x["tb"]): x for x in json.load(open(args.key_elements))["segments"]}
    th = json.load(open(args.key_elements))["thresholds"]
    def offset_hit(r, j, tb):
        """Does a cell within 3-20 s of (ta, tb) beat the threshold while (i, j) itself does not?"""
        s, v = r["s"], r["v"]
        A, B = songs.get(s["a"]), songs.get(s["b"])
        if v["raw10"][r["i"], j] >= th["melody"]:
            return False
        near_j = [q for q in range(len(B["starts"])) if 3 < abs(B["starts"][q]-tb) <= 20]
        near_i = [q for q in range(len(A["starts"])) if 3 < abs(A["starts"][q]-s["ta"]) <= 20]
        return bool(max([v["raw10"][r["i"], q] for q in near_j]+[v["raw10"][q, j] for q in near_i]+[-9]) >= th["melody"])

    def diagnose(r):
        s, v = r["s"], r["v"]
        A, B = songs.get(s["a"]), songs.get(s["b"])
        k = ke.get((s["a"], s["b"], s["ta"], s["tb"]), {})
        row = v["raw10"][r["i"]]
        rank = int((row > row[r["j"]]).sum())+1
        # best cell within +-20 s of the annotation (both songs), excluding +-3 s around it
        near_i = [q for q in range(len(A["starts"])) if 3 < abs(A["starts"][q]-s["ta"]) <= 20]
        near_j = [q for q in range(len(B["starts"])) if 3 < abs(B["starts"][q]-s["tb"]) <= 20]
        best_off, off = row[r["j"]], (0., 0.)
        for q in near_j:
            if v["raw10"][r["i"], q] > best_off:
                best_off, off = v["raw10"][r["i"], q], (0., float(B["starts"][q]-s["tb"]))
        for q in near_i:
            if v["raw10"][q, r["j"]] > best_off:
                best_off, off = v["raw10"][q, r["j"]], (float(A["starts"][q]-s["ta"]), 0.)
        both_vocal = bool(A["active"][r["i"]] and B["active"][r["j"]])
        flags = []
        if best_off >= th["melody"] and row[r["j"]] < th["melody"]:
            flags.append("time_offset")
        if not both_vocal:
            flags.append("no_vocal_route")
        if min(r["voiced"]) < .3 or min(r["notes"]) < 8:
            flags.append("weak_transcription")
        if r["ioi"] is not None and r["ioi"] >= ioi_q95:
            flags.append("rhythm_kept")
        if k.get("harmony_score") is not None and k["harmony_score"] >= th["harmony"]:
            flags.append("harmony_shared")
        return dict(pair=s["pair"], a_title=pairs[s["pair"]]["ta_title"], b_title=pairs[s["pair"]]["tb_title"],
                    ta=s["ta"], tb=s["tb"], melody=float(row[r["j"]]), melody_q95=th["melody"], row_rank=rank,
                    row_windows=len(row), best_nearby=float(best_off), offset_a_s=off[0], offset_b_s=off[1],
                    both_vocal=both_vocal, voiced_a=round(r["voiced"][0], 2), voiced_b=round(r["voiced"][1], 2),
                    notes_a=r["notes"][0], notes_b=r["notes"][1], ioi_rhythm=r["ioi"], harmony=k.get("harmony_score"),
                    flags=flags, link_a=f"https://www.youtube.com/watch?v={s['a'].removeprefix('smp_')}&t={int(s['ta'])}s",
                    link_b=f"https://www.youtube.com/watch?v={s['b'].removeprefix('smp_')}&t={int(s['tb'])}s")
    plag = [r for r in rows if r["s"]["relation"] == "plag"]
    diag = [diagnose(r) for r in plag]
    missed = [d for d in diag if d["melody"] < d["melody_q95"] and d["row_rank"] > 3]
    found = [d for d in diag if d not in missed]
    rate = lambda ds, f: float(np.mean([f in d["flags"] for d in ds])) if ds else None
    names = ("time_offset", "no_vocal_route", "weak_transcription", "rhythm_kept", "harmony_shared")
    errors = dict(plag_segments=len(diag), missed=len(missed), found=len(found),
                  flag_rates=dict(missed={f: rate(missed, f) for f in names}, found={f: rate(found, f) for f in names}),
                  no_flag_missed=float(np.mean([not d["flags"] for d in missed])) if missed else None,
                  missed_pairs=len({d["pair"] for d in missed}),
                  time_offset_control=dict(
                      note="same nearby search around a non-corresponding window of the same song pair (>= 20 s from every annotation)",
                      rate=float(np.mean([offset_hit(r, r["qj"], songs.get(r["s"]["b"])["starts"][r["qj"]]) for r in plag if r["qj"] is not None])),
                      positives_rate=float(np.mean([offset_hit(r, r["j"], r["s"]["tb"]) for r in plag]))))
    print(json.dumps(errors, indent=1), flush=True)
    # listening sheet: lowest melody score first, at most 2 per song pair
    sheet, per = [], {}
    for d in sorted(missed, key=lambda d: d["melody"]):
        if per.get(d["pair"], 0) >= 2:
            continue
        per[d["pair"]] = per.get(d["pair"], 0)+1
        sheet.append(d)
        if len(sheet) >= args.listen:
            break
    cols = ["pair", "a_title", "b_title", "ta", "tb", "link_a", "link_b", "melody", "melody_q95", "row_rank", "row_windows",
            "offset_a_s", "offset_b_s", "both_vocal", "voiced_a", "voiced_b", "notes_a", "notes_b", "ioi_rhythm", "harmony", "flags",
            "listen_category", "listen_note"]
    with open(args.sheet, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, cols)
        wr.writeheader()
        for d in sheet:
            wr.writerow({**{c: d.get(c, "") for c in cols}, "flags": " ".join(d["flags"]), "listen_category": "", "listen_note": ""})
    Path(args.out).write_text(json.dumps(dict(status="smp_songpair_followups_fixed_constants", localisation=loc, vocal_ioi_rhythm=ioi,
                                              error_analysis=errors, missed=missed), indent=1, ensure_ascii=False, default=float)+"\n")
    print(f"wrote {args.out} and {args.sheet} ({len(sheet)} rows)")


if __name__ == "__main__":
    main()
