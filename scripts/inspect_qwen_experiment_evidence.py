"""Audit the fixed analyzer separately from Qwen, without new inference."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evidence import file_digest
from src.evaluate import binary_metrics
from src.qwen_data import read_jsonl,audit_source_groups


if __name__=="__main__":
    root=Path("data/qwen_experiment_20261106")
    rows=read_jsonl(root/"weak.jsonl");audit_source_groups(rows)
    original=[r for r in rows if r["split"]=="test" and r["variant"]=="original" and r["evaluation_truth"]["kind"]!="insertion"]
    measurements={f:([],[]) for f in ("pitch_intervals","rhythm","harmony","accompaniment_bass")}
    hard=[]
    for row in original:
        path=row["original_evidence"]["report_path"]
        assert file_digest(path)==row["original_evidence"]["report_sha256"]
        report=json.loads(Path(path).read_text())
        for factor,(labels,scores) in measurements.items():
            label=row["evaluation_truth"]["factor_labels"].get(factor)
            score=report["comparison"]["matrix_maxima"].get(factor)
            if label is not None and score is not None:labels.append(label);scores.append(score)
        if row["evaluation_truth"]["kind"]=="hard_negative":
            score=report["comparison"]["matrix_maxima"].get("pitch_intervals")
            hard.append(dict(base_case_id=row["base_case_id"],original_ids=row["original_ids"],cosine=score,false_positive_at_08=score>=.8))
    result=dict(evaluation_mode="fixed_predicted_analyzer_context",scope="controlled_factor_labels_not_human_verdicts",
        threshold=.8,calibration="uncalibrated",test_pair_count=len(original),
        factor_metrics={f:binary_metrics(*values) for f,values in measurements.items()},
        hard_negative_pitch=hard,hard_negative_pitch_false_positive_rate=sum(r["false_positive_at_08"] for r in hard)/len(hard),
        note="These are unchanged upstream analyzer errors; Qwen format improvements cannot correct musical features by themselves.")
    out=Path("results/qwen_experiment_20261106/upstream_analyzer.json")
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('hard_negative_pitch','factor_metrics')},ensure_ascii=False))
