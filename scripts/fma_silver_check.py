"""Construction check with silver notes: does each FMA pair kind show the melody relation it was built for?

A side: notes of the song's own vocal stem. B side: notes of the vocal stem
re-separated from the B mixture (same separator as A). The score oracle's
interval/note alignment gives a silver melody similarity; insertion pairs are
compared inside the truth windows, insertion controls inside the same B window.
Silver numbers are diagnostics of the data, not model metrics or ground truth.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from src.score_oracle import interval_similarity


def window(notes, interval):
    if interval is None:
        return notes
    return [n for n in notes if interval["start"] <= n["start"] < interval["end"]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--a-notes", required=True, help="Notes of original vocal stems (<tid>_vocals.notes.json)")
    p.add_argument("--b-notes", required=True, help="Notes of re-separated B vocals (<name>_vocals.notes.json)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    m = json.loads(Path(args.manifest).read_text())
    a_dir, b_dir = Path(args.a_notes), Path(args.b_notes)
    insertion_window = {int(q["original_ids"][0].removeprefix("fma_")): q["truth"]["a"]
                        for q in m["pairs"] if q["kind"] == "insertion"}
    rows = []
    for pair in m["pairs"]:
        tid = int(pair["original_ids"][0].removeprefix("fma_"))
        a_file = a_dir/f"{tid:06d}_vocals.notes.json"
        b_file = b_dir/f"{Path(pair['b']['audio']).stem}_vocals.notes.json"
        if not (a_file.exists() and b_file.exists()):
            continue
        a, b = json.loads(a_file.read_text()), json.loads(b_file.read_text())
        truth = pair["truth"]
        if pair["kind"] == "insertion":
            la, lb = window(a["melody_line"], truth["a"]), window(b["melody_line"], truth["b"])
        elif pair["kind"] == "insertion_control":
            # Same windows as the song's insertion pair: A's donor window vs the B window holding Z's segment.
            la, lb = window(a["melody_line"], insertion_window[tid]), window(b["melody_line"], truth["b"])
        else:
            la, lb = a["melody_line"], b["melody_line"]
        score = interval_similarity(la, lb)
        rows.append(dict(kind=pair["kind"], split=pair["split"], a=tid, b=Path(pair["b"]["audio"]).stem,
                         silver_melody_similarity=score["score"], interval_score=score.get("interval_score"),
                         a_reliable=a["check_vs_pyin"].get("reliable"), notes_a=len(la), notes_b=len(lb)))
    summary = {}
    for subset, keep in (("all", lambda r: True), ("a_reliable", lambda r: r["a_reliable"])):
        by = collections.defaultdict(list)
        for r in rows:
            if keep(r) and r["silver_melody_similarity"] is not None:
                by[r["kind"]].append(r["silver_melody_similarity"])
        summary[subset] = {k: dict(n=len(v), p10=float(np.percentile(v, 10)), median=float(np.median(v)),
                                   p90=float(np.percentile(v, 90)), mean=float(np.mean(v))) for k, v in sorted(by.items())}
    # separability of the built relation: melody_borrow vs hard_negative / unrelated
    def auc(pos, neg):
        if not pos or not neg:
            return None
        pos, neg = np.asarray(pos), np.asarray(neg)
        return float(((pos[:, None] > neg[None, :]).sum()+.5*(pos[:, None] == neg[None, :]).sum())/(len(pos)*len(neg)))
    get = lambda k: [r["silver_melody_similarity"] for r in rows if r["kind"] == k and r["silver_melody_similarity"] is not None]
    separability = dict(borrow_vs_hard_negative=auc(get("melody_borrow"), get("hard_negative")),
                        borrow_vs_unrelated=auc(get("melody_borrow"), get("unrelated")),
                        insertion_vs_control=auc(get("insertion"), get("insertion_control")))
    result = dict(status="silver_construction_check_not_ground_truth", pairs_checked=len(rows),
                  pairs_total=len(m["pairs"]), summary=summary, separability_auc=separability, rows=rows)
    Path(args.out).write_text(json.dumps(result, indent=1)+"\n")
    print(json.dumps(dict(pairs_checked=len(rows), summary=summary["all"], separability_auc=separability), indent=1))


if __name__ == "__main__":
    main()
