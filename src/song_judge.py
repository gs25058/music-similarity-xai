"""Opt-in full-song assessment retaining the public selected report fields."""
import json
from pathlib import Path
import subprocess

from .song_scope import whole_song_evidence
from .song_reasoning import draft_song_response,validate_song_response,project_song_response,fact_catalog


def judge_whole_song(comparison,backend,qwen_python,device,cfg,context):
    reference=json.loads(Path(cfg["reference_corpus"]).read_text()) if cfg.get("reference_corpus") else None
    payload=whole_song_evidence(comparison,context.get("songs"),context.get("backend"),
        cfg.get("evidence_limit",6),cfg.get("time_bins",6),reference,cfg.get("source_original_ids"))
    payload["language_mode"]=cfg.get("language_mode","ko_ko")
    response=draft_song_response(payload);validation=validate_song_response(response,payload)
    if not validation["valid"]:raise ValueError(validation)
    from .judge import rule_judge
    baseline=rule_judge(comparison)
    status=dict(backend="rule",status="automatic_reasoning_proposal",fallback_used=False)
    trace=None;model_validation=None
    if backend=="qwen":
        if not qwen_python:raise ValueError("--qwen-python is required")
        try:
            proc=subprocess.run([qwen_python,"scripts/qwen_claim_worker.py"],
                input=json.dumps(dict(device=device,config=cfg,payload=payload)),text=True,
                capture_output=True,timeout=3600,check=True)
            trace=json.loads(proc.stdout)["results"][0]
            model_validation=validate_song_response(trace.get("result"),payload)
            if trace["success"] and model_validation["valid"]:
                response=trace["result"];status=dict(backend="qwen",status="executed_validated",fallback_used=False,metadata=trace["metadata"])
            else:status=dict(backend="qwen",status="failed_reasoning_fallback",fallback_used=True,error="reasoning_validation_failed")
        except (OSError,subprocess.SubprocessError,ValueError,KeyError) as error:
            status=dict(backend="qwen",status="failed_reasoning_fallback",fallback_used=True,
                        error=(getattr(error,"stderr",None) or str(error))[-6000:])
    selected=project_song_response(response);byid={e["evidence_id"]:e for e in payload["evidence"]}
    selected["cited_intervals"]=[dict(evidence_id=i,a=byid[i]["a"],b=byid[i]["b"]) for i in selected["evidence_ids"]]
    return dict(selected=selected,rule_baseline=baseline,execution=status,claim_response=response,
        claim_validation=validate_song_response(response,payload),model_validation=model_validation,
        generation_trace=trace,evidence_input=payload,fact_catalog=fact_catalog(payload),
        evaluation_scope="structured validity only; human musical judgment and logical adequacy require review")
