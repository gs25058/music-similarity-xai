"""Frozen full-song evidence evaluation; one model, selected language conditions."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evidence import digest,file_digest
from src.qwen_data import read_jsonl,write_jsonl,audit_source_groups
from src.song_evaluation import measure_response,aggregate,RATING_FIELDS


def evaluate(dataset,out,config,adapter=None,model_tag="qwen08",language="ko_ko",split="test",
             max_originals=3,device="cpu",qwen_python=".venv-qwen/bin/python",reviews=None):
    data=read_jsonl(dataset);audit=audit_source_groups(data)
    original=[r for r in data if r["split"]==split and r["language_mode"]==language and r["variant"]=="original"]
    # Diversify types without inspecting responses. Select sorted original case IDs per kind.
    order=[]
    for kind in ("insertion","hard_negative","different_original","tempo","instrument","transpose"):
        candidates=sorted([r for r in original if r["evaluation_truth"]["kind"]==kind],key=lambda r:r["case_id"])
        if candidates:order.append(candidates[0])
    order += [r for r in sorted(original,key=lambda r:r["case_id"]) if r not in order]
    if max_originals:order=order[:max_originals]
    bases={r["base_case_id"] for r in order}
    rows=[r for r in data if r["split"]==split and r["language_mode"]==language and r["base_case_id"] in bases and r["variant"]=="original"]
    # One availability intervention is sufficient for this acceptance run.
    missing=next((r for r in data if r["split"]==split and r["language_mode"]==language and
                  r["base_case_id"] in bases and r["variant"]=="information_removed"),None)
    if missing:rows.append(missing)
    if not rows:raise ValueError("No evaluation rows")
    if adapter:
        meta=json.loads((Path(adapter)/"training_meta.json").read_text())
        if set(meta["train_original_ids"])&{i for r in rows for i in r["original_ids"]}:raise ValueError("Train/test original leakage")
        if set(meta["train_source_groups"])&{r["source_group_id"] for r in rows}:raise ValueError("Train/test group leakage")
    cfg=json.loads(Path(config).read_text());cfg.pop("adapter",None)
    if adapter:cfg["adapter"]=adapter
    request=dict(device=device,config=cfg,requests=[dict(case_id=r["case_id"],payload=r["input"]) for r in rows],
                 progress_file=str(out)+".progress.jsonl")
    Path(out).parent.mkdir(parents=True,exist_ok=True);Path(request["progress_file"]).write_text("")
    proc=subprocess.run([qwen_python,"scripts/qwen_claim_worker.py"],input=json.dumps(request),text=True,
        capture_output=True,timeout=7200,check=True)
    result=json.loads(proc.stdout);byid={r["case_id"]:r for r in rows}
    for r in result["results"]:
        row=byid[r["case_id"]];response=r["attempts"][-1].get("response")
        r.update(model_tag=model_tag,language_mode=language,input_sha256=digest(row["input"]),
            paired_fact_sha256=digest({k:v for k,v in row["input"].items() if k!="language_mode"}),
            original_evidence=row["original_evidence"],source_group_id=row["source_group_id"],variant=row["variant"],
            measurement=measure_response(response,row["input"]),fallback_used=False)
    human=read_jsonl(reviews) if reviews else None
    result.update(schema_version=1,protocol="song_reasoning_v1",evaluation_mode="fixed_full_song_evidence",
        model_tag=model_tag,language_mode=language,dataset_sha256=file_digest(dataset),source_audit=audit,
        decoding_sha256=digest(cfg["decoding"]),metrics=aggregate(result["results"],human),
        scope="Automatic proposal/coverage acceptance, not a human musical-judgment evaluation")
    Path(out).write_text(json.dumps(result,ensure_ascii=False,indent=2))
    write_jsonl(str(out)+".human_review.jsonl",[dict(case_id=r["case_id"],model_tag=model_tag,
        input_sha256=r["input_sha256"],response_sha256=digest(r["attempts"][-1]["raw_response"]),
        review_status="unreviewed",reviewer=None,**{f:None for f in RATING_FIELDS},overclaiming=None,notes="")
        for r in result["results"]])
    print(json.dumps(result["metrics"],ensure_ascii=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--dataset",required=True);p.add_argument("--out",required=True)
    p.add_argument("--config",required=True);p.add_argument("--adapter");p.add_argument("--model-tag",default="qwen08")
    p.add_argument("--language",choices=["ko_ko","en_ko","en_en"],default="ko_ko");p.add_argument("--split",choices=["validation","test"],default="test")
    p.add_argument("--max-originals",type=int,default=3);p.add_argument("--device",default="cpu")
    p.add_argument("--qwen-python",default=".venv-qwen/bin/python");p.add_argument("--reviews")
    evaluate(**vars(p.parse_args()))
