"""Window-level evaluation on SMP with the front end, encoder and thresholds fixed beforehand.

Positives are 10 s windows at the annotated segment starts. Each gets one negative from the same song pair,
at least 20 s from every annotation, and one from another pair. Localisation scans the comparison song and
counts a hit within 5 s of the annotation.
"""

import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np

from src.audio import SAMPLE_RATE, Window
from src.models.backends import LearnedBackend, MeritBackend
from src.models.melody_encoder import load_melody_encoder
from src.models.melody_input import (
    WINDOW,
    best_shift_cosine,
    encode_window,
    pad_window,
    read_window,
    track_window,
    vocal_activity,
)
from src.songpair.scoring import SMP_CSV, video_id
from src.utils import auc, save_json

STEMS = Path("data/smp_stems_20261202")
TRACKS = Path("results/full/smp/pitch_tracks")
TOLERANCE = 5.0
FAR = 20.0


def load_segments(path, videos):
    ok = {v: e for v, e in videos.items() if e["status"] == "ok"}
    usable = {
        v for v in ok if (STEMS / f"{v}_vocals.flac").exists() and (TRACKS / "crepe" / f"{v}_vocals.npz").exists()
    }
    segments, skipped = [], collections.Counter()
    with open(path, encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            a, b = video_id(r["ori_link"]), video_id(r["comp_link"])
            for ta, tb in zip(json.loads(r["ori_times"]), json.loads(r["comp_times"])):
                if a not in usable or b not in usable:
                    skipped["audio_unavailable_or_not_separated"] += 1
                elif ta + 1 > ok[a]["duration"] or tb + 1 > ok[b]["duration"]:
                    skipped["time_beyond_audio"] += 1
                else:
                    segments.append(
                        dict(
                            pair=int(r["pair_number"]),
                            relation=r["relation"],
                            acoustic_idx=int(r["acoustic_idx"]),
                            a=a,
                            b=b,
                            ta=float(ta),
                            tb=float(tb),
                        )
                    )
    return segments, dict(skipped)


class WindowScorer:
    def __init__(self, args, videos):
        self.videos, self.tracks, self.confidence, self.gate = videos, TRACKS / args.tracker, args.confidence, args.gate
        self.backend = LearnedBackend(args.checkpoint, args.device)
        self.encoder = load_melody_encoder(args.encoder)
        self.merit = MeritBackend(args.device) if args.merit else None
        self.cache = {}

    def _cached(self, kind, video, start, compute):
        key = kind, video, round(start, 2)
        if key not in self.cache:
            self.cache[key] = compute()
        return self.cache[key]

    def activity(self, video, start):
        return self._cached(
            "activity",
            video,
            start,
            lambda: vocal_activity(
                read_window(STEMS / f"{video}_vocals.flac", start),
                read_window(STEMS / f"{video}_accompaniment.flac", start),
            ),
        )

    def vocal(self, video, start):
        return self._cached(
            "vocal", video, start, lambda: track_window(self.tracks / f"{video}_vocals.npz", start, self.confidence)
        )

    def mix(self, video, start):
        def compute():
            x = read_window(self.videos[video]["audio"], start)
            return self.backend.melody_posterior(pad_window(x), len(x))[0]

        return self._cached("mix", video, start, compute)

    def similarity(self, x, y):
        if x.sum() < 1 or y.sum() < 1:
            return None
        return best_shift_cosine(encode_window(self.encoder, x), encode_window(self.encoder, y))

    def merit_melody(self, video, start):
        x = read_window(self.videos[video]["audio"], start)
        embeddings, _ = self.merit.encode(Window(0, start, start + len(x) / SAMPLE_RATE, pad_window(x), len(x)))
        return embeddings.get("melody")

    def __call__(self, a, ta, b, tb):
        route = "vocal" if min(self.activity(a, ta), self.activity(b, tb)) >= self.gate else "mix"
        out = dict(
            route=route,
            mix_only=self.similarity(self.mix(a, ta), self.mix(b, tb)),
            vocal_only=self.similarity(self.vocal(a, ta), self.vocal(b, tb)),
        )
        out["gated"] = out[f"{route}_only"]
        if self.merit:
            x, y = self.merit_melody(a, ta), self.merit_melody(b, tb)
            out["merit"] = None if x is None or y is None else float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))
        return out


def score_segments(segments, scorer, videos, hop, seed):
    rng = np.random.default_rng(seed)
    annotated = collections.defaultdict(list)
    for s in segments:
        annotated[s["pair"], s["b"]].append(s["tb"])
    rows = []
    for i, s in enumerate(segments, 1):
        a, ta, b = s["a"], s["ta"], s["b"]
        rows.append(dict(s, kind="positive", **scorer(a, ta, b, s["tb"])))
        far = [
            t
            for t in np.arange(0, videos[b]["duration"] - WINDOW, hop)
            if all(abs(t - u) >= FAR for u in annotated[s["pair"], b])
        ]
        if far:
            t = float(rng.choice(far))
            rows.append(dict(s, kind="within_pair", tb=t, **scorer(a, ta, b, t)))
        others = [o for o in segments if o["pair"] != s["pair"] and not {o["a"], o["b"]} & {a, b}]
        if others:
            o = others[rng.integers(len(others))]
            rows.append(dict(s, kind="cross_pair", b=o["b"], tb=o["tb"], **scorer(a, ta, o["b"], o["tb"])))
        if i % 20 == 0:
            print(f"{i}/{len(segments)} segments scored", flush=True)
    return rows


def localise(segments, scorer, videos, hop):
    out = []
    for s in segments:
        starts = np.arange(0, max(videos[s["b"]]["duration"] - WINDOW, 0) + 1e-6, hop)
        scores = [scorer(s["a"], s["ta"], s["b"], float(t))["gated"] for t in starts]
        order = np.argsort([-1 if x is None else x for x in scores])[::-1]
        hit = [bool(abs(starts[k] - s["tb"]) <= TOLERANCE) for k in order[:3]]
        out.append(
            dict(
                pair=s["pair"],
                relation=s["relation"],
                hit1=hit[0],
                hit3=any(hit),
                candidates=len(starts),
                chance1=float(min(1.0, (2 * TOLERANCE + 1) / hop / len(starts))),
            )
        )
    return out


def summarise(rows, localisation, null, methods):
    def values(kind, method):
        return [r[method] for r in rows if r["kind"] == kind and r[method] is not None]

    def rate(kind, q):
        return float(
            np.mean(
                [
                    r["gated"] is not None and r["route"] in null and r["gated"] >= null[r["route"]][q]
                    for r in rows
                    if r["kind"] == kind
                ]
            )
        )

    out = {
        m: dict(
            **{f"auc_vs_{k}": auc(values("positive", m), values(k, m)) for k in ("within_pair", "cross_pair")},
            n_pos=len(values("positive", m)),
        )
        for m in methods
    }
    out.update(
        {f"gated_{q}": {k: rate(k, q) for k in ("positive", "within_pair", "cross_pair")} for q in ("q95", "q99")}
    )
    out["localization"] = dict(
        n=len(localisation),
        **{
            name: float(np.mean([r[key] for r in localisation]))
            for name, key in (("hit1", "hit1"), ("hit3", "hit3"), ("chance_hit1", "chance1"))
        },
    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=SMP_CSV)
    p.add_argument("--manifest", default="data/smp_audio_20261202/manifest.json")
    p.add_argument("--checkpoint", default="checkpoints/full/heads_mix.pt")
    p.add_argument("--encoder", default="checkpoints/full/melody_equivariant.pt")
    p.add_argument("--gated-report", default="results/full/window_eval/gated_report.json")
    p.add_argument("--device", default="cuda")
    p.add_argument("--tracker", default="crepe")
    p.add_argument("--confidence", type=float, default=0.5)
    p.add_argument("--gate", type=float, default=0.5)
    p.add_argument("--hop", type=float, default=2.5)
    p.add_argument("--merit", action="store_true", help="Also score the public MERIT melody head")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/full/smp/report.json")
    args = p.parse_args()
    videos = json.loads(Path(args.manifest).read_text())["videos"]
    null = json.loads(Path(args.gated_report).read_text())["null_thresholds"]
    segments, skipped = load_segments(args.csv, videos)
    print(f"{len(segments)} annotated segment pairs, skipped {skipped}", flush=True)
    scorer = WindowScorer(args, videos)
    rows = score_segments(segments, scorer, videos, args.hop, args.seed)
    localisation = localise(segments, scorer, videos, args.hop)
    methods = ("gated", "vocal_only", "mix_only") + (("merit",) if args.merit else ())
    report = dict(
        segments=len(segments),
        skipped=skipped,
        method=dict(
            tracker=f"{args.tracker}@{args.confidence}",
            gate=args.gate,
            encoder=args.encoder,
            thresholds=null,
            window_seconds=WINDOW,
        ),
        routes=collections.Counter(r["route"] for r in rows),
        results={
            rel: summarise(
                [r for r in rows if rel in ("all", r["relation"])],
                [r for r in localisation if rel in ("all", r["relation"])],
                null,
                methods,
            )
            for rel in ("all", "plag", "remake")
        },
    )
    save_json(args.out, dict(report, rows=rows, localization=localisation))
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
