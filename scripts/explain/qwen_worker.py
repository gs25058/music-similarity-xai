"""Batch worker: song-pair payloads on stdin, validated Qwen responses on stdout."""

import contextlib
import json
import sys
import time
from pathlib import Path

import torch

from src.explain.decoding import build_schema_decoder, build_tokenizer_data
from src.explain.reasoning import messages, response_schema, validate_response
from src.explain.runtime import generation_stop_args, load_qwen
from src.utils import digest, file_digest

IMPLEMENTATION = (
    "scripts/explain/qwen_worker.py",
    "src/explain/decoding.py",
    "src/explain/reasoning.py",
    "src/explain/rag_context.py",
    "src/explain/rag_corpus.py",
)


def generate(model, processor, data, chat, payload, decoding):
    started = time.perf_counter()
    inputs = processor.apply_chat_template(
        chat, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True, enable_thinking=False
    ).to(model.device)
    length = inputs["input_ids"].shape[-1]
    prefix = build_schema_decoder(data, response_schema(payload, decoding["max_claims"]), decoding["prose_filter"])
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=decoding["max_new_tokens"],
            do_sample=False,
            repetition_penalty=decoding["repetition_penalty"],
            prefix_allowed_tokens_fn=prefix,
            **generation_stop_args(processor),
        )[0, length:]
    raw = processor.decode(output, skip_special_tokens=True).strip()
    try:
        value = json.loads(raw)
        validation = validate_response(value, payload)
    except json.JSONDecodeError as error:
        value, validation = (
            None,
            dict(valid=False, automatic_errors=[dict(code="json_parse_failure", detail=str(error))], claims=[]),
        )
    except (ValueError, TypeError, KeyError) as error:
        value, validation = (
            None,
            dict(valid=False, automatic_errors=[dict(code="json_or_schema_failure", detail=str(error))], claims=[]),
        )
    return dict(
        raw_response=raw,
        response=value,
        validation=validation,
        input_tokens=length,
        output_tokens=len(output),
        generation_seconds=round(time.perf_counter() - started, 4),
    )


def answer(model, processor, data, payload, decoding):
    chat, attempts = messages(payload), []
    for _ in range(decoding["max_retries"] + 1):
        attempts.append(generate(model, processor, data, chat, payload, decoding))
        errors = attempts[-1]["validation"]["automatic_errors"]
        if attempts[-1]["validation"]["valid"]:
            break
        chat += [
            {"role": "assistant", "content": [{"type": "text", "text": attempts[-1]["raw_response"]}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "검증 오류를 원본 근거에 따라 고치세요: " + json.dumps(errors, ensure_ascii=False),
                    }
                ],
            },
        ]
    return attempts


def run_requests(request):
    decoding = request["config"]["decoding"]
    model, processor, load = load_qwen(request["device"], request["config"]["model_key"])
    data = build_tokenizer_data(processor.tokenizer, decoding["prose_filter"], decoding["forbid_numeric_prose"])
    implementation = {path: file_digest(path) for path in IMPLEMENTATION}
    progress = Path(request["progress_file"])
    results = []
    for item in request["requests"]:
        started, payload = time.perf_counter(), item["payload"]
        attempts = answer(model, processor, data, payload, decoding)
        last = attempts[-1]
        success = last["validation"]["valid"]
        results.append(
            dict(
                case_id=item["case_id"],
                result=last["response"] if success else None,
                validation=last["validation"],
                attempts=attempts,
                success=success,
                metadata=dict(
                    load,
                    thinking=False,
                    decoding=decoding,
                    generation_stop=generation_stop_args(processor),
                    input_tokens=attempts[0]["input_tokens"],
                    output_tokens=sum(a["output_tokens"] for a in attempts),
                    case_seconds=round(time.perf_counter() - started, 4),
                    rendered_prompt_sha256=digest(messages(payload)),
                    implementation_sha256=implementation,
                    rag=payload.get("rag_meta") or dict(enabled=False),
                ),
            )
        )
        with progress.open("a") as stream:
            stream.write(json.dumps(results[-1], ensure_ascii=False) + "\n")
    return dict(results=results, load=load)


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        response = run_requests(json.load(sys.stdin))
    print(json.dumps(response, ensure_ascii=False))
