"""Supplementary text-faithfulness challenge, never a musical ground truth.

Primary trial inputs stay immutable. Scores/availability/context are explicitly
intervened upon to detect a model merely repeating the same four claims.
"""
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.claims import draft_response,validate_claim_response
from src.qwen_data import read_jsonl,write_jsonl,audit_source_groups
from src.evidence import digest


if __name__=="__main__":
    root=Path("data/qwen_experiment_20261106")
    originals=sorted([r for r in read_jsonl(root/"evaluation.jsonl") if r["split"]=="test" and r["variant"]=="original"],key=lambda r:r["source_group_id"])
    kinds=["drop_pitch_intervals","drop_rhythm","drop_harmony","drop_accompaniment_bass",
           "low_pitch","low_all","rename_evidence","same_structure_context"]
    result=[]
    for base,kind in zip(originals,kinds):
        row=copy.deepcopy(base);row["base_case_id"]+="_counterfactual";row["case_id"]=row["base_case_id"]+"_"+kind
        row["variant"]="counterfactual_"+kind
        row["intervention"]=dict(kind="synthetic_text_evidence_counterfactual",change=kind,source_payload_sha256=digest(base["input"]),
            musical_truth=False,note="Not an actual audio/analyzer change; test conditional use of supplied facts only")
        for e in row["input"]["evidence"]:
            if kind.startswith("drop_"):
                factor=kind.removeprefix("drop_");value=e["factors"][factor]
                value.update(status="unavailable",raw_cosine=None,provenance=dict(status="missing",kinds=[]))
                value["persistence"]=dict(status="unavailable",n_windows=0,above_threshold=0,mismatches=[])
                e["temporal_comparison"].pop(factor,None)
                for w in e["alignment"]["windows"]:w["factors"].pop(factor,None)
            elif kind in ("low_pitch","low_all"):
                factors=["pitch_intervals"] if kind=="low_pitch" else [f for f,v in e["factors"].items() if v["status"]!="unavailable"]
                for f in factors:
                    value=e["factors"][f];value["raw_cosine"]=.2
                    value["provenance"]=dict(status="counterfactual_intervention",kinds=["synthetic_supplied_score_not_measured"])
                    value["persistence"]["above_threshold"]=0
                    value["persistence"]["mismatches"]=list(range(value["persistence"]["n_windows"]))
                    for w in e["alignment"]["windows"]:w["factors"][f]=.2
            elif kind=="rename_evidence":e.update(evidence_id="E037",aliases=[])
            elif kind=="same_structure_context":
                e["structure_context"]=dict(a=[dict(label="chorus")],b=[dict(label="chorus")],a_status="counterfactual_context",
                    b_status="counterfactual_context",role="context_only_not_similarity_evidence")
        row["input"]["retrieval"]=dict(status="counterfactual_text_test",matrix_maxima={},threshold=None)
        row["input"]["experimental_intervention"]=row["intervention"]
        row["target"]=draft_response(row["input"])
        assert validate_claim_response(row["target"],row["input"])["valid"]
        row["evaluation_truth"].update(verdict=None,verdict_source="no_human_gold_counterfactual_text_only")
        result.append(row)
    audit_source_groups(result);write_jsonl(root/"counterfactuals.jsonl",result)
    print(json.dumps(dict(rows=len(result),source_groups=8,not_for_training=True,changes=kinds)))
