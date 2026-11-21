"""Export completed trial measurements; human accuracy remains unmeasured."""
import csv
import json
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.qwen_metrics import aggregate_metrics
from src.qwen_data import read_jsonl
from src.claims import claim_catalog

ROOT=Path("results/qwen_experiment_20261106")
CHECKPOINTS=Path("checkpoints/qwen/experiment_20261106")


def table(name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (ROOT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


if __name__=="__main__":
    summary=json.loads((ROOT/"summary.json").read_text())
    trials={"B_fixed":summary["baseline"],**{name:v["metrics"] for name,v in summary["trials"].items()}}
    table("metrics.csv",[dict(trial=name,requested=m["requested_cases"],valid=m["successful_cases"],
        predicate_support=m["automatically_supported_claim_rate"],contradiction=m["automatic_contradiction_response_rate"],
        unsupported_citation=m["unsupported_or_wrong_citation_response_rate"],json_failure=m["json_failure_rate"],
        fallback_required=m["fallback_required_rate"],fallback_used=m["fallback_used_rate"],
        mean_input_tokens=m["mean_input_tokens"],mean_output_tokens=m["mean_output_tokens"],
        mean_generation_seconds=m["mean_generation_seconds"],human_music_accuracy=m["judgment_accuracy"],
        human_semantic_accuracy=m["human_semantic_supported_claim_rate"]) for name,m in trials.items()])
    curves,validation=[],[]
    for name in ("seed_42","seed_43","seed_44","masked_42","soft_42"):
        meta=json.loads((CHECKPOINTS/name/"training_meta.json").read_text())
        for r in meta["history"]:
            curves.append(dict(trial=name,step=r["step"],case_id=r["case_id"],loss=r["loss"],
                gradient_norm=r["gradient_norm"],prompt_tokens=r["prompt_tokens"],output_tokens=r["output_tokens"],
                connector_gradient_l1=r["connector_gradient_l1"]))
        validation += [dict(trial=name,step=r["step"],mean_response_loss=r["mean_response_loss"],rows=r["rows"]) for r in meta["validation_history"]]
    table("training_curves.csv",curves);table("validation.csv",validation)
    reports={name:json.loads((ROOT/(name+".json")).read_text()) for name in ("seed_42","seed_43","seed_44","masked_42","soft_42","baseline_A")}
    baseline=[]
    for shard in range(4):baseline+=json.loads((ROOT/f"baseline_B_{shard}.json").read_text())["results"]
    case_types=[]
    for name,results in [("B_fixed",baseline),*[(n,r["results"]) for n,r in reports.items()]]:
        rows=[r for r in results if not r["variant"].startswith("soft_")]
        for axis,values in [("variant",{r["variant"] for r in rows}),("kind",{r["evaluation_truth"]["kind"] for r in rows})]:
            for value in sorted(values):
                selected=[r for r in rows if (r["variant"] if axis=="variant" else r["evaluation_truth"]["kind"])==value]
                condition=selected[0]["condition"];m=aggregate_metrics(selected,[condition])[condition]
                case_types.append(dict(trial=name,axis=axis,value=value,source_groups=len({r["source_group_id"] for r in selected}),
                    n=len(selected),valid=sum(r["success"] for r in selected),predicate_support=m["automatically_supported_claim_rate"]))
    table("metrics_by_case_type.csv",case_types)
    counterfactuals=[]
    for name in ("counterfactual_B","counterfactual_C","counterfactual_C43","counterfactual_C44"):
        for r in json.loads((ROOT/(name+".json")).read_text())["results"]:
            response=r["attempts"][-1].get("response") or {}
            counterfactuals.append(dict(trial=name,change=r["intervention"]["change"],valid=r["success"],
                verdict=response.get("verdict"),errors="|".join(sorted({e["code"] for e in r["validation"]["automatic_errors"]}))))
    table("counterfactuals.csv",counterfactuals)
    dataset=read_jsonl("data/qwen_experiment_20261106/evaluation.jsonl")
    byid={r["case_id"]:r for r in dataset}
    temporal=[]
    for name,report in reports.items():
        if name=="baseline_A":continue
        for r in report["results"]:
            if r["variant"]!="original":continue
            available={c["factor"] for c in claim_catalog(byid[r["case_id"]]["input"]) if c["predicate"]=="temporal_pattern_difference"}
            response=r["attempts"][-1].get("response") or {}
            selected={c.get("factor") for c in response.get("claims",[]) if c.get("predicate")=="temporal_pattern_difference"}
            temporal.append(dict(trial=name,case_id=r["case_id"],source_group_id=r["source_group_id"],
                available_difference_factors="|".join(sorted(available)),selected_difference_factors="|".join(sorted(selected)),
                available_n=len(available),selected_available_n=len(available&selected)))
    table("temporal_information_use.csv",temporal)
    train=read_jsonl("data/qwen_experiment_20261106/weak.jsonl")
    predicates=Counter(c["predicate"] for r in train if r["split"]=="train" for c in r["target"]["claims"])
    (ROOT/"target_predicate_coverage.json").write_text(json.dumps(dict(counts=predicates,
        note="Typed temporal difference use is descriptive, not a human completeness/semantic score. Available temporal comparisons are uncalibrated."),indent=2))
    print(json.dumps(dict(metrics=len(trials),training_steps=len(curves),validation_records=len(validation),
                         counterfactual_responses=len(counterfactuals),output=str(ROOT))))
