"""Pair-level metrics and insertion localisation on a pair manifest."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from src.compare import analyze_song, compare_songs
from src.train import audit_manifest
from src.utils import save_json


def binary_metrics(targets, scores, threshold=0.8):
    y, s = np.asarray(targets), np.asarray(scores)
    if not len(y):
        return dict(status="unavailable", n=0)
    positives, negatives = int((y == 1).sum()), int((y == 0).sum())
    auc = (
        float(((rankdata(s)[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)))
        if positives and negatives
        else None
    )
    predicted = s >= threshold
    return dict(
        status="evaluated",
        n=len(y),
        positives=positives,
        negatives=negatives,
        roc_auc=auc,
        accuracy=float(np.mean(predicted == y)),
        threshold=threshold,
        true_positive_rate=float(np.mean(predicted[y == 1])) if positives else None,
        false_positive_rate=float(np.mean(predicted[y == 0])) if negatives else None,
        positive_mean_cosine=float(s[y == 1].mean()) if positives else None,
        negative_mean_cosine=float(s[y == 0].mean()) if negatives else None,
    )


def target_rates(measured, threshold):
    """Detection rate (target 1) and false-positive rate (target 0) of (target, score) pairs."""
    out = {}
    for target in sorted({t for t, _ in measured}):
        scores = [s for t, s in measured if t == target]
        out[f"target_{target}"] = dict(
            n=len(scores),
            rate_at_threshold=float(np.mean([s >= threshold for s in scores])),
            mean_score=float(np.mean(scores)),
        )
    return out


def interval_iou(a, b):
    intersection = max(0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
    union = max(a["end"], b["end"]) - min(a["start"], b["start"])
    return intersection / union if union else 0.0


def evaluate(
    manifest_path,
    backend,
    out,
    split="test",
    threshold=0.8,
    max_pairs=0,
    pairs_per_kind=0,
    max_insertion_cases=0,
    sample_seed=0,
):
    manifest = json.loads(Path(manifest_path).read_text())
    audit_manifest(manifest)
    pairs = [p for p in manifest["pairs"] if p["split"] == split]
    if pairs_per_kind:
        rng = np.random.default_rng(sample_seed)
        kept = []
        for kind in sorted({p["kind"] for p in pairs}):
            idx = [i for i, p in enumerate(pairs) if p["kind"] == kind]
            kept += sorted(rng.choice(idx, size=min(pairs_per_kind, len(idx)), replace=False).tolist())
        pairs = [pairs[i] for i in sorted(kept)]
    if max_pairs:
        pairs = pairs[:max_pairs]
    if not pairs:
        raise ValueError(f"No pairs in {split}")
    cache, measurements = {}, {f: ([], []) for f in backend.supported}
    by_kind = {}
    hard = []

    def analysis(path):
        if path not in cache:
            cache[path] = analyze_song(path, backend)
        return cache[path]

    for p in pairs:
        comparison = compare_songs(analysis(p["a"]["audio"]), analysis(p["b"]["audio"]), backend, threshold=threshold)
        for factor in backend.supported:
            target_key = "pitch_intervals" if factor == "melody" else factor
            target, score = p["targets"].get(target_key), comparison["matrix_maxima"].get(factor)
            if target is not None and score is not None:
                measurements[factor][0].append(target)
                measurements[factor][1].append(score)
                by_kind.setdefault((p["kind"], factor), []).append((target, score))
        if p["kind"] == "hard_negative":
            pitch_key = "melody" if backend.name == "merit" else "pitch_intervals"
            score = comparison["matrix_maxima"].get(pitch_key)
            hard.append(
                dict(pitch_cosine=score, pitch_false_positive=score >= threshold if score is not None else None)
            )
    insertions = []
    split_cases = [p for p in manifest.get("insertion_cases", []) if p["split"] == split]
    if max_insertion_cases:
        split_cases = split_cases[:max_insertion_cases]
    for case in split_cases:
        comparison = compare_songs(analysis(case["a"]), analysis(case["b"]), backend, threshold=threshold)
        candidates = comparison["evidence"]
        matches = [
            (min(interval_iou(e["a"], case["truth"]["a"]), interval_iou(e["b"], case["truth"]["b"])), e)
            for e in candidates
        ]
        best_iou, best = max(matches, key=lambda pair: pair[0], default=(0.0, None))
        top = candidates[0] if candidates else None
        insertions.append(
            dict(
                truth=case["truth"],
                best_bilateral_min_iou=best_iou,
                detected_both_iou_05=best_iou >= 0.5,
                top1_bilateral_min_iou=min(
                    interval_iou(top["a"], case["truth"]["a"]), interval_iou(top["b"], case["truth"]["b"])
                )
                if top
                else 0.0,
                best_evidence=best,
                boundary_absolute_error={
                    side: {key: abs(best[side][key] - case["truth"][side][key]) for key in ("start", "end")}
                    for side in ("a", "b")
                }
                if best
                else None,
            )
        )
    valid_hard_negatives = [v["pitch_false_positive"] for v in hard if v["pitch_false_positive"] is not None]
    result = dict(
        backend=backend.metadata(),
        split=split,
        pair_count=len(pairs),
        sampling=dict(
            pairs_per_kind=pairs_per_kind,
            max_pairs=max_pairs,
            sample_seed=sample_seed,
            max_insertion_cases=max_insertion_cases,
        ),
        manifest_usage=manifest.get("usage", "unspecified"),
        factor_metrics={factor: binary_metrics(*values, threshold) for factor, values in measurements.items()},
        kind_metrics={
            kind: {factor: target_rates(v, threshold) for (k, factor), v in by_kind.items() if k == kind}
            for kind in sorted({k for k, _ in by_kind})
        },
        insertion_localization=insertions,
        hard_negatives=hard,
        hard_negative_pitch_fpr=float(np.mean(valid_hard_negatives)) if valid_hard_negatives else None,
    )
    save_json(out, result)
    return result
