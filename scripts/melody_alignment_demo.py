"""Note-alignment evidence on FMA window pairs (basic-pitch notes of separated vocals).

For every FMA window pair of scripts/window_eval.py, align the two note sequences inside the
windows with src.melody_alignment and record its score; report how well the score separates the
construction kinds and save a few full evidence examples for the explanation model.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from src.melody_alignment import align_melody
from window_eval import WIN, auc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--windows", default="results/full/window_eval/windows.json")
    p.add_argument("--out", default="results/full/window_eval/alignment_demo.json")
    args = p.parse_args()
    windows = json.loads(Path(args.windows).read_text())["windows"]
    notes = {}

    def load(path):
        if path not in notes:
            notes[path] = json.loads(Path(path).read_text())["notes"] if Path(path).exists() else None
        return notes[path]

    rows, examples = [], {}
    for w in windows:
        if w["dataset"] != "fma":
            continue
        na, nb = load(w["a"]["notes"]), load(w["b"]["notes"])
        if na is None or nb is None:
            continue
        ia = dict(start=w["a"]["start"], end=w["a"]["start"]+WIN)
        ib = dict(start=w["b"]["start"], end=w["b"]["start"]+WIN)
        r = align_melody(na, nb, ia, ib)
        score = r.get("score", 0.) if r["status"] == "aligned" else 0.
        rows.append(dict(split=w["split"], kind=w["kind"], target=w["target"], score=score, status=r["status"],
                         shift=r.get("transposition_semitones")))
        key = (w["split"], w["kind"])
        if w["split"] == "test" and r["status"] == "aligned" and key not in examples:
            examples[key] = dict(window=dict(kind=w["kind"], pair=w["pair"], a=ia, b=ib), alignment=r)
    report = {}
    for split in ("validation", "test"):
        sel = [r for r in rows if r["split"] == split]
        by = lambda k: [r["score"] for r in sel if r["kind"] == k]
        report[split] = dict(n=len(sel), status=dict(collections.Counter(r["status"] for r in sel)),
                             auc=auc([r["score"] for r in sel if r["target"] == 1], [r["score"] for r in sel if r["target"] == 0]),
                             borrow_vs_hard_negative_auc=auc(by("melody_borrow"), by("hard_negative")),
                             insertion_vs_control_auc=auc(by("insertion"), by("insertion_control")),
                             kind_mean={k: round(float(np.mean(by(k))), 3) for k in sorted({r["kind"] for r in sel})})
    Path(args.out).write_text(json.dumps(dict(status="silver_notes_alignment_evidence", report=report,
                                              examples={f"{s}/{k}": v for (s, k), v in examples.items()}), indent=1, ensure_ascii=False)+"\n")
    print(json.dumps(report, indent=1))
    for k, v in examples.items():
        print(k[1], "|", v["alignment"]["summary_ko"])


if __name__ == "__main__":
    main()
