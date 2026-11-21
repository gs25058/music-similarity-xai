"""Reproducible automatic-evidence trial; no human labels or test tuning.

Init freezes data/configs before execution. Run uses explicit GPU lanes, leaves
logs/checkpoints intact, and skips a stage only with a matching command record.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evidence import digest,file_digest
from src.qwen_data import read_jsonl,write_jsonl,audit_source_groups,dataset_coverage
from src.qwen_metrics import aggregate_metrics

DATA=Path("data/qwen_experiment_20261106")
OUT=Path("results/qwen_experiment_20261106")
CKPT=Path("checkpoints/qwen/experiment_20261106")
SPEC=Path("configs/qwen/experiment_20261106.json")


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2))


def initialize():
    if (OUT/"frozen_plan.json").exists():raise ValueError("Plan already frozen; use run/summarize")
    spec=json.loads(SPEC.read_text());rows=read_jsonl(DATA/"predictions/pilot.jsonl")
    coverage=dataset_coverage(rows)
    expected=dict(train=spec["train_groups"],validation=spec["validation_groups"],test=spec["test_groups"])
    assert coverage["groups_by_split"]==expected
    masked=copy.deepcopy(rows)
    for r in masked:
        if r["target_sources"]["verdict"]=="rule_provisional":r["supervision"]["verdict"]=False
    write_jsonl(DATA/"weak.jsonl",rows);write_jsonl(DATA/"masked.jsonl",masked)
    originals=[r for r in rows if r["split"]=="test" and r["variant"]=="original"]
    groups=sorted({r["source_group_id"] for r in originals})
    selected=[]
    for group,kind in zip(groups,spec["test_kinds"]):
        candidates=[r for r in originals if r["source_group_id"]==group and r["evaluation_truth"]["kind"]==kind]
        selected.append(sorted(candidates,key=lambda r:r["case_id"])[0])
    bases={r["base_case_id"] for r in selected}
    selected_rows=[r for r in rows if r["split"]!="test" or r["base_case_id"] in bases]
    write_jsonl(DATA/"evaluation.jsonl",selected_rows)
    for shard in range(4):
        keep=set(groups[shard::4])
        write_jsonl(DATA/f"evaluation_shard_{shard}.jsonl",[r for r in selected_rows if r["split"]!="test" or r["source_group_id"] in keep])
    for seed in spec["seeds"]:
        cfg={**spec["training"],"seed":seed};save(DATA/f"train_seed_{seed}.json",cfg)
    cfg={**spec["training"],"seed":42,"allow_weak_verdict_supervision":False}
    save(DATA/"train_masked_42.json",cfg)
    save(DATA/"inference.json",dict(evidence_format="compact",response_format="claims",decoding=spec["decoding"],
         legacy_decoding={**spec["decoding"],"forbid_numeric_prose":True,"no_repeat_ngram":4,"repetition_penalty":1.1}))
    audit_source_groups(selected_rows)
    frozen_files=[DATA/"weak.jsonl",DATA/"masked.jsonl",DATA/"evaluation.jsonl",DATA/"inference.json",SPEC,
        *DATA.glob("train_*.json"),*DATA.glob("evaluation_shard_*.jsonl")]
    plan=dict(spec=spec,coverage=coverage,selected_test_cases=[dict(case_id=r["base_case_id"],kind=r["evaluation_truth"]["kind"],
        source_group_id=r["source_group_id"],original_ids=r["original_ids"]) for r in selected],
        file_sha256={str(p):file_digest(p) for p in frozen_files},music_checkpoint_sha256=file_digest(spec["music_checkpoint"]),
        git_head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        exclusions=["no human verdict/semantic gold","SongFormer is not rerun; missing structure is explicit",
                    "fixed smoke-trained music analyzer; this trial cannot validate its musical accuracy",
                    "final 96 steps predeclared, validation monitoring does not select on test"])
    save(OUT/"frozen_plan.json",plan)
    print(json.dumps(dict(coverage=coverage,test_groups=len(groups),test_rows=7*len(bases)),ensure_ascii=False))


def check_plan():
    plan=json.loads((OUT/"frozen_plan.json").read_text())
    for p,sha in plan["file_sha256"].items():
        if file_digest(p)!=sha:raise ValueError(f"Frozen input changed: {p}")
    if file_digest(plan["spec"]["music_checkpoint"])!=plan["music_checkpoint_sha256"]:raise ValueError("Music checkpoint changed")
    return plan


def stage(name,gpu,command):
    state=OUT/"stages"/(name+".json");record=dict(command=command,gpu=gpu)
    if state.exists():
        old=json.loads(state.read_text())
        if old.get("returncode")==0 and all(old.get(k)==v for k,v in record.items()):return
    started=time.time();env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2","TOKENIZERS_PARALLELISM":"false"}
    log=OUT/"logs"/(name+".log");log.parent.mkdir(parents=True,exist_ok=True)
    save(state,{**record,"status":"running","started":started})
    print(json.dumps(dict(stage=name,status="running",gpu=gpu)),flush=True)
    with log.open("w") as stream:
        process=subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT)
    save(state,{**record,"returncode":process.returncode,"status":"complete" if process.returncode==0 else "failed",
                "seconds":time.time()-started,"log":str(log)})
    print(json.dumps(dict(stage=name,status="complete" if process.returncode==0 else "failed",seconds=time.time()-started)),flush=True)
    if process.returncode:raise RuntimeError(f"{name} failed; see {log}")


def train_command(dataset,config,out,soft=False):
    command=[".venv-qwen/bin/python","scripts/train_qwen.py","--dataset",str(dataset),"--config",str(config),"--out",str(out),"--device","cuda"]
    if soft:command += ["--soft-config","configs/qwen/soft_tokens.json"]
    return command


def eval_command(dataset,out,condition="C",adapter=None,soft_adapter=None):
    command=[".venv/bin/python","scripts/evaluate_qwen.py","--dataset",str(dataset),"--out",str(out),
        "--conditions",condition,"--config",str(DATA/"inference.json"),"--device","cuda"]
    if adapter:command += ["--adapter",str(adapter)]
    if soft_adapter:command += ["--soft-adapter",str(soft_adapter)]
    return command


def train_lane(seed,gpu,masked=False):
    name="masked_42" if masked else f"seed_{seed}"
    dataset=DATA/("masked.jsonl" if masked else "weak.jsonl")
    config=DATA/("train_masked_42.json" if masked else f"train_seed_{seed}.json")
    stage("train_"+name,gpu,train_command(dataset,config,CKPT/name))
    stage("evaluate_"+name,gpu,eval_command(DATA/"evaluation.jsonl",OUT/(name+".json"),adapter=CKPT/name))


def baseline_lane(shard,gpu):
    stage(f"baseline_B_{shard}",gpu,eval_command(DATA/f"evaluation_shard_{shard}.jsonl",OUT/f"baseline_B_{shard}.json",condition="B"))
    if shard==0:
        stage("baseline_A",gpu,eval_command(DATA/"evaluation.jsonl",OUT/"baseline_A.json",condition="A"))
    if shard==1:
        stage("soft_features",gpu,[".venv/bin/python","scripts/prepare_soft_cache.py","--dataset",str(DATA/"weak.jsonl"),
            "--out",str(DATA/"soft"),"--checkpoint",json.loads(SPEC.read_text())["music_checkpoint"],"--device","cuda"])
        stage("train_soft_42",gpu,train_command(DATA/"soft/pilot_with_soft.jsonl",DATA/"train_seed_42.json",CKPT/"soft_42",True))
        # Add only the same held-out cases, preserving prefix-cache metadata.
        selected={r["case_id"] for r in read_jsonl(DATA/"evaluation.jsonl")}
        write_jsonl(DATA/"soft/evaluation.jsonl",[r for r in read_jsonl(DATA/"soft/pilot_with_soft.jsonl") if r["case_id"] in selected])
        stage("evaluate_soft_42",gpu,eval_command(DATA/"soft/evaluation.jsonl",OUT/"soft_42.json",condition="D",
              adapter=CKPT/"seed_42",soft_adapter=CKPT/"soft_42"))


def run():
    check_plan()
    # Explicit lanes: never touch GPUs 2 and 9 used by other jobs.
    jobs=[(train_lane,(42,0)),(train_lane,(43,1)),(train_lane,(44,7)),(train_lane,(42,8,True)),
          *[(baseline_lane,(shard,gpu)) for shard,gpu in enumerate((3,4,5,6))]]
    errors=[]
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures=[pool.submit(fn,*args) for fn,args in jobs]
        for f in as_completed(futures):
            try:f.result()
            except Exception as e:errors.append(str(e));print(str(e),flush=True)
    if errors:raise RuntimeError(errors)
    summarize()


def summarize():
    plan=check_plan()
    baseline=[]
    for shard in range(4):
        report=json.loads((OUT/f"baseline_B_{shard}.json").read_text())
        if report["conditions"].get("B")!="executed":raise ValueError("Incomplete baseline")
        baseline += report["results"]
    assert len({r["case_id"] for r in baseline})==56
    summary=dict(plan=plan,baseline=aggregate_metrics(baseline,["B"])["B"],trials={})
    bmap={r["case_id"]:r for r in baseline}
    from random import Random
    for name in ["seed_42","seed_43","seed_44","masked_42","soft_42","baseline_A"]:
        report=json.loads((OUT/(name+".json")).read_text())
        condition="D" if name=="soft_42" else "A" if name=="baseline_A" else "C"
        if report["conditions"].get(condition)!="executed":raise ValueError(f"Incomplete {name}")
        rows=[r for r in report["results"] if not r["variant"].startswith("soft_")]
        controls=[]
        if condition!="A":
            for r in rows:
                b=bmap[r["case_id"]]
                equal=dict(input=r["input_sha256"]==b["input_sha256"],
                    prompt=r["metadata"]["rendered_prompt_sha256"]==b["metadata"]["rendered_prompt_sha256"],
                    decoding=r["decoding_sha256"]==b["decoding_sha256"],
                    implementation=r["metadata"]["implementation_sha256"]==b["metadata"]["implementation_sha256"])
                if not all(equal.values()):raise ValueError(f"Unmatched comparison {name}: {equal}")
                controls.append(equal)
        groups=sorted({r["source_group_id"] for r in rows})
        per_group={g:statistics.mean(int(r["success"])-int(bmap[r["case_id"]]["success"]) for r in rows if r["source_group_id"]==g) for g in groups}
        rng=Random(20261106);bootstrap=sorted(statistics.mean(per_group[rng.choice(groups)] for _ in groups) for _ in range(2000))
        summary["trials"][name]=dict(metrics=report["metrics"][condition],matched_controls_n=len(controls),
            per_group_validation_rate_difference=per_group,exploratory_group_bootstrap_95=[bootstrap[49],bootstrap[1949]],
            note="eight source groups, correlated interventions; automatic contract validity, not musical/semantic accuracy")
        if name!="baseline_A":
            summary["trials"][name]["training_meta"]=str(CKPT/name/"training_meta.json")
        if "cd_training_controls" in report:summary["cd_training_controls"]=report["cd_training_controls"]
    rates=[summary["trials"][f"seed_{s}"]["metrics"]["successful_cases"]/56 for s in (42,43,44)]
    summary["three_seed_validation_rate"]=dict(mean=statistics.mean(rates),sample_std=statistics.stdev(rates),values=rates)
    summary["human_music_accuracy"]=None;summary["human_semantic_accuracy"]=None
    save(OUT/"summary.json",summary)
    print(json.dumps(dict(three_seed_validation_rate=summary["three_seed_validation_rate"],human_music_accuracy=None),ensure_ascii=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["init","run","summarize"])
    args=p.parse_args();globals()[{"init":"initialize"}.get(args.phase,args.phase)]()
