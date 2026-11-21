"""Acceptance runner: train 0.8B -> validation gate -> optional 4B -> held-out test.

The size gate measures implementation/grounding sufficiency, not human musical
quality. Language and model choices are never selected using test responses.
"""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evidence import digest,file_digest

ROOT=Path("results/song_reasoning_20261109")
DATA="data/song_reasoning_20261109/dataset.jsonl"
BASE=Path("checkpoints/qwen/song_reasoning_20261109")
LANGUAGES=("ko_ko","en_ko","en_en")


def execute(name,command,gpu=None):
    print(json.dumps(dict(stage=name,status="running",gpu=gpu)),flush=True)
    env={**os.environ,"OMP_NUM_THREADS":"2","TOKENIZERS_PARALLELISM":"false"}
    if gpu is not None:env["CUDA_VISIBLE_DEVICES"]=str(gpu)
    started=time.perf_counter()
    with (ROOT/(name+".log")).open("w") as stream:
        result=subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT)
    record=dict(command=command,gpu=gpu,exit_code=result.returncode,seconds=time.perf_counter()-started)
    (ROOT/(name+".stage.json")).write_text(json.dumps(record,indent=2))
    if result.returncode:raise RuntimeError(f"{name} failed; see {ROOT/(name+'.log')}")
    print(json.dumps(dict(stage=name,status="complete",seconds=record["seconds"])),flush=True)


def evaluate_set(tag,split,adapter):
    def job(language,gpu):
        out=ROOT/f"{tag}_{split}_{language}.json"
        command=[".venv/bin/python","scripts/evaluate_song_reasoning.py","--dataset",DATA,"--out",str(out),
            "--config","configs/qwen/song_reasoning.json","--adapter",str(adapter),"--model-tag",tag,
            "--split",split,"--language",language,"--max-originals","2" if split=="validation" else "0","--device","cuda"]
        execute(f"{tag}_{split}_{language}",command,gpu)
    with ThreadPoolExecutor(max_workers=3) as pool:
        fs=[pool.submit(job,lang,gpu) for lang,gpu in zip(LANGUAGES,(1,4,7))]
        for f in fs:f.result()
    return {lang:json.loads((ROOT/f"{tag}_{split}_{lang}.json").read_text()) for lang in LANGUAGES}


def gate(reports):
    m=[v["metrics"] for v in reports.values()]
    ok=all(x["valid"]==x["n"] and x["automatic_priority_coverage"]>=.8 and
        (x["counterevidence_coverage"] is None or x["counterevidence_coverage"]>=.75) and
        x["automatic_scope_overreach_rate"]==0 for x in m)
    return dict(passed=ok,definition="all validation contracts; heuristic priority >= .8, counter coverage >= .75, no detected scope overreach",
                scope="engineering sufficiency only; no human semantic/music guarantee")


def main():
    # Training was launched separately; wait for its fully written stage result.
    started=time.time()
    while not (BASE/"qwen08/training_meta.json").exists():
        if time.time()-started>10800:raise TimeoutError("0.8B training")
        time.sleep(5)
    time.sleep(1)
    frozen=dict(dataset_sha256=file_digest(DATA),
        inference_sha256=file_digest("configs/qwen/song_reasoning.json"),
        implementation_sha256={p:file_digest(p) for p in
            ("src/song_scope.py","src/song_reasoning.py","src/song_evaluation.py","src/qwen_protocol.py",
             "scripts/qwen_claim_worker.py","scripts/qwen_runtime.py","scripts/qwen_decoding.py")},
        gate_definition="all valid, auto-priority >= .8, counter >= .75, scope errors zero",
        languages=list(LANGUAGES),training_budget=32,human_gold=0)
    (ROOT/"frozen_plan.json").write_text(json.dumps(frozen,indent=2))
    small=evaluate_set("qwen08","validation",BASE/"qwen08");decision=gate(small)
    summary=dict(validation_gate=decision,validation=dict(qwen08={k:v["metrics"] for k,v in small.items()}),
                 model_choice="qwen08",human_logic_quality=None,human_language_preference=None)
    if not decision["passed"]:
        execute("prepare_qwen4b",[".venv-qwen/bin/python","scripts/prepare_models.py","qwen4b"])
        cfg=json.loads(Path("configs/qwen/song_lora_pilot.json").read_text());cfg["model_key"]="qwen4b"
        path=ROOT/"train_qwen4b.json";path.write_text(json.dumps(cfg,indent=2))
        execute("train_qwen4b",[".venv-qwen/bin/python","scripts/train_qwen.py","--dataset",DATA,
            "--config",str(path),"--out",str(BASE/"qwen4b"),"--device","cuda"],6)
        large=evaluate_set("qwen4b","validation",BASE/"qwen4b")
        summary["validation"]["qwen4b"]={k:v["metrics"] for k,v in large.items()}
        summary["larger_gate"]=gate(large)
        # Select using validation only. A failure stays explicit; no success
        # claim is manufactured from a more fluent paragraph.
        if summary["larger_gate"]["passed"]:summary["model_choice"]="qwen4b"
        else:summary["model_choice"]="no_model_passed_all_engineering_checks"
    (ROOT/"model_decision.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    chosen="qwen4b" if summary["model_choice"]=="qwen4b" else "qwen08"
    test=evaluate_set(chosen,"test",BASE/chosen)
    summary["test"]={k:v["metrics"] for k,v in test.items()}
    summary["paired_languages"]={}
    for split,reports in (("validation",small),("test",test)):
        maps={lang:{r["case_id"].rsplit("_"+lang,1)[0]:r for r in report["results"]} for lang,report in reports.items()}
        common=set.intersection(*(set(m) for m in maps.values()))
        summary["paired_languages"][split]=dict(cases=len(common),
            identical_underlying_facts=all(len({maps[l][cid]["paired_fact_sha256"] for l in LANGUAGES})==1 for cid in common))
    for path,sha in frozen["implementation_sha256"].items():
        if file_digest(path)!=sha:raise ValueError("Implementation changed during language/size comparison: "+path)
    if file_digest(DATA)!=frozen["dataset_sha256"]:raise ValueError("Dataset changed during comparison")
    summary["limitations"]=["small automatic-proposal acceptance run","four-class human judgment accuracy unmeasured",
        "English/Korean quality significance requires independent paired human ratings",
        "a larger-model gate is not proof that model size alone caused every error",
        "reported test model was selected before viewing test responses"]
    (ROOT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=="__main__":main()
