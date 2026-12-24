"""Batched runner for songpair_synthesis_v3: all cases of an arm share one GPU (vLLM, run with .venv-vllm).

synthesis_qwen.py generates one case and one token at a time and checks the JSON grammar in Python after every
token, so the GPU mostly waits. Here the cases are decoded together and llguidance (Rust) checks the grammar. Not
xgrammar: with a length limit on a pattern, version 0.2.9 offers tokens (such as ".\\") that it then rejects.
Unchanged, because the same functions are called: prompt, facts, checks, seeds, arms, the thinking budget, the
single retry without thinking, and the row format that `report`, `show` and `sheet` read.
Different: kernels and batching change the last bits of the logits, so texts are not identical to a transformers
run, and `seconds` is the batch time divided by its cases. Do not mix the two runners inside one arm.
"""
import argparse
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.evidence import digest, file_digest  # noqa: E402
from src.songpair_synthesis import ARMS, DEV_CASES, feedback, messages, response_schema, validate  # noqa: E402
from synthesis_qwen import arm_payload, read_rows, seed_of  # noqa: E402

DECODING = dict(prose_filter="korean", repetition_penalty=1.05, max_new_tokens=2600, max_retries=1)  # as in synthesis_qwen.worker
# PROSE_ALPHABET of qwen_decoding.py without the quote, the backslash, "_" and every Latin letter except the song names
# A and B. One of twelve trial answers was entirely in English and one quoted field names; the grammar now rules both out
# without a retry, which would replace a verdict reached after thinking.
PROSE = r"[ !#-@AB\[\]^`{-~가-힣ㄱ-ㆎ·‘’“”…—]"


def with_alphabet(schema):
    """The schema with every free string limited to Korean prose; its length moves into the pattern."""
    if isinstance(schema, list):
        return [with_alphabet(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    if schema.get("type") == "string" and "maxLength" in schema:
        return dict(type="string", pattern=f"^{PROSE}{{{schema.get('minLength', 0)},{schema['maxLength']}}}$")
    return {k: with_alphabet(v) for k, v in schema.items()}


def parallel_grammar():
    """vLLM fills the grammar masks in threads only above 128 requests, so a batch of 128 is served by one thread."""
    from vllm.v1.structured_output import StructuredOutputManager as Manager
    original = Manager.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if hasattr(self, "executor_for_fillmask"):
            self.fill_bitmask_parallel_threshold, self.fill_bitmask_parallel_batch_size = 8, 8
    Manager.__init__ = init


def prompt_ids(tok, chat, thinking):
    out = tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, enable_thinking=thinking, return_dict=True)["input_ids"]
    return list(out[0]) if out and isinstance(out[0], (list, tuple)) else list(out)


def think_batch(llm, tok, prompts, seeds, budget):
    """Sampled thinking for every prompt, closed with </think> (synthesis_qwen.think)."""
    from vllm import SamplingParams
    close = tok.convert_tokens_to_ids("</think>")
    params = [SamplingParams(max_tokens=budget, temperature=1., top_p=.95, top_k=20, seed=s, ignore_eos=True,
                             stop_token_ids=[tok.eos_token_id, close], detokenize=False) for s in seeds]
    outs = llm.generate([dict(prompt_token_ids=p) for p in prompts], params)
    tail, full, thoughts = [close]+tok.encode("\n\n", add_special_tokens=False), [], []
    for p, o in zip(prompts, outs):
        new = list(o.outputs[0].token_ids)
        finished = close in new or o.outputs[0].stop_reason == close
        kept = [t for t in (new[:new.index(close)] if close in new else new) if t != tok.eos_token_id]
        full.append(p+kept+tail)
        thoughts.append(dict(tokens=len(kept), finished=finished, text=tok.decode(kept, skip_special_tokens=True)))
    return full, thoughts


def run_arm(llm, tok, cases, ids, arm, args, emit):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    relations, thinking, _ = ARMS[arm]
    jobs = []
    for cid in ids:
        payload = arm_payload(cases[cid]["payload"], arm)
        jobs.append(dict(cid=cid, payload=payload, chat=messages(payload, relations), attempts=[], seed=seed_of(cid, arm)))
    for attempt in range(DECODING["max_retries"]+1):
        if not jobs:
            return
        started = time.perf_counter()
        with_thought = thinking and attempt == 0
        prompts = [prompt_ids(tok, j["chat"], with_thought) for j in jobs]
        full, thoughts = think_batch(llm, tok, prompts, [j["seed"] for j in jobs], args.think_tokens) if with_thought else (prompts, [None]*len(jobs))
        params = [SamplingParams(max_tokens=DECODING["max_new_tokens"], temperature=0., repetition_penalty=DECODING["repetition_penalty"],
                                 stop_token_ids=[tok.eos_token_id],
                                 structured_outputs=StructuredOutputsParams(json=with_alphabet(response_schema(j["payload"], relations)))) for j in jobs]
        outs = llm.generate([dict(prompt_token_ids=p) for p in full], params)
        share, again = round((time.perf_counter()-started)/len(jobs), 2), []
        for j, p, t, o in zip(jobs, prompts, thoughts, outs):
            raw = tok.decode(o.outputs[0].token_ids, skip_special_tokens=True).strip()
            try:
                value = json.loads(raw)
                validation = validate(value, j["payload"], relations)
            except json.JSONDecodeError as error:
                value, validation = None, dict(valid=False, errors=[dict(code="json_parse_failure", detail=str(error))])
            j["attempts"].append(dict(raw=raw, response=value, validation=validation, thought=t, prompt_tokens=len(p),
                                      output_tokens=len(o.outputs[0].token_ids), seconds=share))
            if validation["valid"] or attempt == DECODING["max_retries"]:
                emit(j)
                continue
            j["chat"] = j["chat"]+[
                {"role": "assistant", "content": [{"type": "text", "text": raw}]},
                {"role": "user", "content": [{"type": "text", "text": feedback(validation["errors"])}]}]
            again.append(j)
        jobs = again


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", default="think,direct,flip,nocontext,think2,think3")
    p.add_argument("--out", type=Path, default=Path("results/synthesis_20261224c"))
    p.add_argument("--dev-only", action="store_true")
    p.add_argument("--think-tokens", type=int, default=16000)
    p.add_argument("--model-key", default="qwen4b")
    p.add_argument("--batch", type=int, default=128, help="cases decoded together")
    args = p.parse_args()
    cases = {c["case_id"]: c for c in json.loads((args.out/"cases_v3.json").read_text())}
    plan = []
    for arm in args.arms.split(","):
        done = read_rows(args.out/arm)
        other = {r["metadata"].get("runner", "transformers") for r in done.values()}-{"vllm"}
        if other:
            raise SystemExit(f"{arm} already holds rows of another runner {other}; move them away first")
        budget = args.think_tokens if ARMS[arm][1] else 0
        stale = [k for k, r in done.items() if r["metadata"]["think_tokens"] != budget or r["metadata"]["decoding"] != DECODING or
                 r["metadata"]["prompt_sha256"] != digest(messages(arm_payload(cases[k]["payload"], arm), ARMS[arm][0]))]
        if stale:
            raise SystemExit(f"{arm} holds {len(stale)} rows of another prompt, thinking budget or decoding; move {args.out/arm} away first")
        ids = [k for k, c in cases.items() if k not in done and arm_payload(c["payload"], arm) and (not args.dev_only or k in DEV_CASES)]
        ids.sort(key=lambda k: k not in DEV_CASES)
        print(f"{arm}: {len(done)} done, {len(ids)} to run", flush=True)
        if ids:
            plan.append((arm, ids))
    if not plan:
        return
    spec = json.loads(Path("configs/model_versions.json").read_text())[args.model_key]
    actual = json.loads((Path(spec["local_dir"])/"artifact_version.json").read_text())
    if any(actual[k] != spec[k] for k in ("repo_id", "revision")):
        raise SystemExit("Qwen artifact revision mismatch")
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # engine in this process, so that parallel_grammar applies
    from vllm import LLM
    parallel_grammar()
    started = time.perf_counter()
    llm = LLM(model=spec["local_dir"], dtype="bfloat16", max_model_len=24576, max_num_seqs=max(args.batch, 129), gpu_memory_utilization=.85,
              generation_config="vllm", limit_mm_per_prompt=dict(image=0, video=0), seed=0,
              structured_outputs_config=dict(backend="guidance", disable_any_whitespace=True))
    tok = llm.get_tokenizer()
    load = dict(base_model=spec, adapter=None, model_load_seconds=round(time.perf_counter()-started, 1),
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                versions={k: importlib.metadata.version(k) for k in ("vllm", "torch", "transformers", "llguidance")})
    code = {k: file_digest(k) for k in ("src/songpair_synthesis.py", "scripts/synthesis_qwen.py", "scripts/synthesis_vllm.py")}
    for arm, ids in plan:
        (args.out/arm).mkdir(parents=True, exist_ok=True)
        started, thinking = time.perf_counter(), ARMS[arm][1]
        with (args.out/arm/"progress_0.jsonl").open("a") as stream:
            def emit(j):
                meta = dict(runner="vllm", load=load, decoding=DECODING, think_tokens=args.think_tokens if thinking else 0, seed=j["seed"],
                            prompt_sha256=digest(messages(j["payload"], ARMS[arm][0])), code_sha256=code)
                stream.write(json.dumps(dict(case_id=j["cid"], arm=arm, attempts=j["attempts"], metadata=meta), ensure_ascii=False)+"\n")
                stream.flush()
            for i in range(0, len(ids), args.batch):  # finished batches survive an interruption
                run_arm(llm, tok, cases, ids[i:i+args.batch], arm, args, emit)
        print(f"{arm}: {len(ids)} cases in {time.perf_counter()-started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
