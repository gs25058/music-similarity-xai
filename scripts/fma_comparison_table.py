"""Side-by-side table of evaluate results: synthetic, POP909 v2 and FMA, per backend.

Rows: dataset x backend x factor -> TPR (detection), FPR, AUC at the shared
threshold, plus insertion localisation (IoU >= .5 rate, mean best IoU) and
per-kind rates for the FMA construction types.
"""
import argparse
import json
from pathlib import Path

DATASETS = ("synthetic", "pop909", "fma")
FMA_KINDS = ("melody_borrow", "hard_negative", "unrelated", "insertion", "insertion_control")


def fmt(x):
    return "—" if x is None else f"{x:.2f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--backends", nargs="+", default=["dsp", "merit", "ours_legacy_smoke"])
    p.add_argument("--out", required=True)
    args = p.parse_args()
    d = Path(args.eval_dir)
    lines = ["| 자료 | 백엔드 | 요소 | 탐지율(TPR) | 오탐률(FPR) | AUC | 양성/음성 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    loc = ["| 자료 | 백엔드 | 삽입 사례 | IoU≥0.5 비율 | 평균 최고 IoU | 평균 top-1 IoU |", "| --- | --- | --- | --- | --- | --- |"]
    kinds = ["| 백엔드 | 쌍 종류 | 요소 | 목표 | n | 임계값 이상 비율 | 평균 점수 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    summary = {}
    for ds in DATASETS:
        for be in args.backends:
            f = d/f"{ds}_{be}.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            summary[f"{ds}_{be}"] = dict(pairs=r["pair_count"], threshold=next(iter(r["factor_metrics"].values())).get("threshold"))
            for factor, m in r["factor_metrics"].items():
                if m.get("status") != "evaluated":
                    continue
                lines.append(f"| {ds} | {be} | {factor} | {fmt(m.get('true_positive_rate'))} | {fmt(m.get('false_positive_rate'))} | "
                             f"{fmt(m.get('roc_auc'))} | {m['positives']}/{m['negatives']} |")
            ins = r["insertion_localization"]
            if ins:
                hit = sum(c["detected_both_iou_05"] for c in ins)/len(ins)
                loc.append(f"| {ds} | {be} | {len(ins)} | {hit:.2f} | {sum(c['best_bilateral_min_iou'] for c in ins)/len(ins):.2f} | "
                           f"{sum(c['top1_bilateral_min_iou'] for c in ins)/len(ins):.2f} |")
            if ds == "fma":
                for kind in FMA_KINDS:
                    for factor, by_target in r.get("kind_metrics", {}).get(kind, {}).items():
                        for target, v in by_target.items():
                            kinds.append(f"| {be} | {kind} | {factor} | {target.removeprefix('target_')} | {v['n']} | "
                                         f"{v['rate_at_threshold']:.2f} | {v['mean_score']:.3f} |")
    text = "\n".join(["## 요소별 탐지율·오탐률", *lines, "", "## 삽입 구간 위치", *loc, "", "## FMA 쌍 종류별", *kinds, ""])
    Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
