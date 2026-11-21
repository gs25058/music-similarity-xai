"""Post-hoc semantic-validator correction; NEVER overwrite original experiments."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.qwen_data import read_jsonl
from src.evidence import digest,file_digest
from src.song_evaluation import measure_response,aggregate

ROOT=Path("results/song_reasoning_20261109")

if __name__=="__main__":
    rows={r["case_id"]:r for r in read_jsonl("data/song_reasoning_20261109/dataset.jsonl")}
    summary=dict(scope="post-hoc revalidation of unchanged outputs; no fresh generation or model selection",
        reason="partial local support can coexist with cited whole-song uncertainty",
        validator_sha256=file_digest("src/song_reasoning.py"),reports={})
    out=ROOT/"semantic_recheck";out.mkdir(exist_ok=True)
    for path in sorted(ROOT.glob("*.json")):
        original=json.loads(path.read_text())
        if original.get("protocol")!="song_reasoning_v1" or not original.get("results"):continue
        for result in original["results"]:
            row=rows[result["case_id"]]
            if result["input_sha256"]!=digest(row["input"]):raise ValueError("Frozen input changed")
            response=result["attempts"][-1].get("response")
            result["recorded_success"]=result["success"]
            result["recorded_measurement"]=result["measurement"]
            result["measurement"]=measure_response(response,row["input"])
            result["rescored_valid"]=result["measurement"]["validation"]["valid"]
        original["recorded_metrics"]=original["metrics"]
        original["metrics"]=aggregate(original["results"])
        original["post_hoc_revalidation"]=dict(source=str(path),sha256=file_digest(path),
            validator_sha256=summary["validator_sha256"],new_generation=False,raw_attempts_unchanged=True)
        (out/path.name).write_text(json.dumps(original,ensure_ascii=False,indent=2))
        summary["reports"][path.name]=dict(recorded_valid=original["recorded_metrics"]["valid"],
            rescored_valid=original["metrics"]["valid"],n=original["metrics"]["n"],
            counterevidence_coverage=original["metrics"]["counterevidence_coverage"],
            remaining_errors=original["metrics"]["errors"])
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
