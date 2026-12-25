"""Controlled-evidence test of the Qwen explainer.

build   write the synthetic cases
run     answer them with constrained greedy decoding (resumable)
report  automatic scores and responses to single-factor changes
sheet   blinded rating sheet (Qwen versus rule template) with a separate key
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

from src.explain.controlled import (
    FACTOR_KO,
    FACTORS,
    VERDICT_KO,
    VERDICTS,
    build_cases,
    messages,
    response_schema,
    summarize,
    template_response,
)

RATINGS = (
    "근거와 맞는가(1-5)",
    "중요한 근거를 빠뜨리지 않았는가(1-5)",
    "이해하기 쉬운가(1-5)",
    "과장이 있는가(예/아니오)",
    "메모",
)


def read_cases(out):
    return json.loads((out / "cases.json").read_text(encoding="utf-8"))


def read_outputs(out):
    path = out / "outputs.jsonl"
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:  # truncated by an interruption
            continue
        rows[row["case_id"]] = row
    return rows


def build(args):
    cases = build_cases(args.replicates, args.seed)
    path = args.out / "cases.json"
    text = json.dumps(cases, ensure_ascii=False, indent=1) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != text and (args.out / "outputs.jsonl").exists():
        raise SystemExit(f"{path} differs and outputs exist; use a new --out")
    path.write_text(text, encoding="utf-8")
    print(f"{len(cases)} cases -> {path}")


def generate(model, processor, data, case, max_new_tokens):
    import torch

    from src.explain.decoding import build_schema_decoder
    from src.explain.runtime import generation_stop_args

    inputs = processor.apply_chat_template(
        messages(case),
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=False,
    ).to(model.device)
    length = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.05,
            prefix_allowed_tokens_fn=build_schema_decoder(data, response_schema(case), "korean"),
            **generation_stop_args(processor),
        )[0, length:]
    raw = processor.decode(output, skip_special_tokens=True).strip()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = None
    return raw, value, length, len(output)


def run(args):
    from src.explain.decoding import build_tokenizer_data
    from src.explain.runtime import load_qwen

    done = read_outputs(args.out)
    todo = [c for c in read_cases(args.out) if c["case_id"] not in done]
    todo = todo[: args.limit] if args.limit else todo
    print(f"{len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        return
    model, processor, meta = load_qwen(args.device, model_key=args.model_key)
    data = build_tokenizer_data(processor.tokenizer, "korean", False)
    path = args.out / "outputs.jsonl"
    if path.exists() and path.read_bytes()[-1:] not in (b"", b"\n"):
        with path.open("a", encoding="utf-8") as f:
            f.write("\n")
    for i, case in enumerate(todo, 1):
        started = time.perf_counter()
        raw, value, n_in, n_out = generate(model, processor, data, case, args.max_new_tokens)
        row = dict(
            case_id=case["case_id"],
            response=value,
            raw=raw,
            input_tokens=n_in,
            output_tokens=n_out,
            seconds=round(time.perf_counter() - started, 1),
            model=meta["base_model"],
            gpu=meta["gpu_name"],
        )
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"[{i}/{len(todo)}] {case['case_id']} {row['seconds']}s verdict={value and value.get('verdict')} rule={case['target']}",
            flush=True,
        )


def report(args):
    cases, rows = read_cases(args.out), read_outputs(args.out)
    if not rows:
        raise SystemExit("no outputs yet")
    summary, scores = summarize(cases, {k: r["response"] for k, r in rows.items()})
    summary["median_seconds"] = sorted(r["seconds"] for r in rows.values())[len(rows) // 2]
    summary["model"] = next(iter(rows.values()))["model"]
    (args.out / "report.json").write_text(
        json.dumps(dict(summary=summary, scores=scores), ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )

    def show(r):
        return f"{r['count']}/{r['n']}" + (f" ({r['rate']:.0%})" if r["n"] else "")

    lines = [
        "# 통제 근거 실험 결과",
        "",
        "실제 곡의 측정값이 아니라 근거를 하나씩 바꾼 가상 근거표로 잰 값이다.",
        "",
        f"- 응답 {summary['answered']}/{summary['cases']}, 해석 가능 {summary['parsed']}",
        f"- 판정이 미리 정한 규칙과 일치: {show(summary['verdict_matches_rule'])}, 가장 흔한 등급만 찍을 때 {summary['majority_guess'] or 0:.0%}",
        f"- 가락·화성 근거를 모두 올바른 쪽에 인용: {show(summary['key_facts_correct'])}",
        f"- 지지·제한 방향을 틀린 근거가 없음: {show(summary['no_side_error'])}",
        f"- 입력에 없는 숫자가 없음: {show(summary['no_unsupported_number'])}",
        f"- 표절이라고 단정한 의심 문장: {summary['accusations']}건",
        "",
        "| 바꾼 근거 | 판정이 바뀌어야 할 때 올바르게 바뀜 | 판정이 그대로여야 할 때 그대로임 |",
        "|---|---|---|",
    ]
    lines += [
        f"| {FACTOR_KO[f]} | {show(summary['interventions'][f]['verdict_should_change_and_did_correctly'])} | {show(summary['interventions'][f]['verdict_should_stay_and_did'])} |"
        for f in FACTORS
    ]
    lines += ["", "| 규칙 판정 \\ Qwen 판정 | " + " | ".join(VERDICT_KO[v] for v in VERDICTS) + " |", "|---" * 5 + "|"]
    lines += [
        f"| {VERDICT_KO[t]} | " + " | ".join(str(summary["confusion"][t][v]) for v in VERDICTS) + " |" for t in VERDICTS
    ]
    by_id = {c["case_id"]: c for c in cases}
    parsed = [k for k in rows if scores[k]["parsed"]]
    good = [
        k
        for k in parsed
        if scores[k]["verdict_matches_rule"] and scores[k]["key_facts_correct"] and not scores[k]["unsupported_numbers"]
    ]
    bad = [
        k
        for k in parsed
        if not scores[k]["verdict_matches_rule"]
        or not scores[k]["key_facts_correct"]
        or scores[k]["unsupported_numbers"]
    ]
    for title, keys in (("자동 검사를 모두 통과한 예", good), ("자동 검사에서 걸린 예", bad)):
        lines += ["", f"## {title} ({len(keys)}건 중 앞의 {min(3, len(keys))}건)"]
        for k in keys[:3]:
            lines += ["", f"### {k}", ""] + [f"- {f['id']}: {f['statement']}" for f in by_id[k]["facts"]]
            v = rows[k]["response"]
            lines += [
                "",
                f"지지 {v['primary_fact_ids']}, 제한 {v['counter_fact_ids']}, 판정 {VERDICT_KO[v['verdict']]} (규칙: {VERDICT_KO[by_id[k]['target']]})",
                "",
                "> " + v["explanation"].replace("\n", " "),
            ]
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:26]))


def sheet(args):
    """Two explanations per case in random order; the source is stored in the key only."""
    cases, rows = {c["case_id"]: c for c in read_cases(args.out)}, read_outputs(args.out)
    rng = random.Random(args.seed)
    usable = [
        k for k, r in sorted(rows.items()) if isinstance(r["response"], dict) and r["response"].get("explanation")
    ]
    groups = {t: [k for k in usable if cases[k]["target"] == t] for t in VERDICTS}
    for g in groups.values():
        rng.shuffle(g)
    chosen = []
    while len(chosen) < min(args.rate, len(usable)):
        for g in groups.values():
            if g and len(chosen) < args.rate:
                chosen.append(g.pop())
    rating, key = [], []
    for n, k in enumerate(chosen, 1):
        pair = [("qwen", rows[k]["response"]), ("template", template_response(cases[k]))]
        rng.shuffle(pair)
        evidence = "\n".join(f["statement"] for f in cases[k]["facts"])
        for letter, (source, value) in zip("가나", pair):
            rating.append(
                [f"{n}-{letter}", evidence, VERDICT_KO[value["verdict"]], value["explanation"]] + [""] * len(RATINGS)
            )
            key.append([f"{n}-{letter}", k, source, value["verdict"], cases[k]["target"]])
    for name, head, body in (
        ("human_rating.csv", ("번호", "근거", "판정", "설명") + RATINGS, rating),
        ("human_rating_key.csv", ("번호", "case_id", "source", "verdict", "rule_verdict"), key),
    ):
        with (args.out / name).open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows([head] + body)
    print(
        f"{len(rating)} explanations for {len(chosen)} cases -> {args.out / 'human_rating.csv'} (do not open the key before rating)"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["build", "run", "report", "sheet"])
    p.add_argument("--out", type=Path, default=Path("results/controlled_qwen"))
    p.add_argument("--replicates", type=int, default=3, help="32 cases each")
    p.add_argument("--seed", type=int, default=20261223)
    p.add_argument("--model-key", default="qwen4b")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-new-tokens", type=int, default=1400)
    p.add_argument("--limit", type=int, default=0, help="run: at most this many new cases")
    p.add_argument("--rate", type=int, default=10, help="sheet: cases to rate (two explanations each)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dict(build=build, run=run, report=report, sheet=sheet)[args.command](args)


if __name__ == "__main__":
    main()
