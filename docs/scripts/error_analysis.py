import argparse
import ast
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "finetuning"))
from data import load_samples, parts_from_config, prompt_and_answer

BODY_MISMATCH = re.compile(r"step \d+ \(([^)]*)\): body (\{.*\}), expected (\{.*\})$")


def loose(value):
    if isinstance(value, str):
        return re.sub(r"(t\d\d:\d\d:\d\d)(z|\+00:00)$", r"\1", value.strip().lower())
    return value


def body_mismatch(error: str):
    match = BODY_MISMATCH.match(error)
    if not match:
        return None
    try:
        return ast.literal_eval(match.group(2)), ast.literal_eval(match.group(3))
    except (ValueError, SyntaxError):
        return None


def category(row: dict) -> str:
    if not row["syntax_valid"]:
        return "syntax error"
    error = row["errors"][0] if row["errors"] else ""
    mismatch = body_mismatch(error)
    if mismatch:
        got, expected = mismatch
        if set(got) != set(expected):
            return "body: other fields than planned (execution)"
        if all(loose(got[k]) == loose(expected[k]) for k in expected):
            return "body: format only (case, trailing Z)"
        return "body: wrong value"
    for needle, name in [("unknown body field", "body: unknown field (static)"),
                         ("misses required body field", "body: required field missing (static)"),
                         ("needs a JSON body", "body: missing entirely"),
                         ("unknown query parameter", "query: unknown parameter"),
                         ("): query ", "query: other parameters than planned (execution)"),
                         ("matches no operation", "endpoint/path does not exist"),
                         ("unknown host", "endpoint/path does not exist"),
                         ("no pending planned step", "call not in plan (wrong endpoint or order)"),
                         ("Error", "runtime error (Python)")]:
        if needle in error:
            return name
    return "other"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, help="directory with training_config.json and evaluation_*_test.jsonl")
    parser.add_argument("--tokens", action="store_true", help="token lengths of all samples (loads the tokenizer)")
    args = parser.parse_args()
    config = json.loads((args.run / "training_config.json").read_text())
    data = load_samples((ROOT / "src" / "finetuning" / config["data"]).resolve())
    samples = {sample["id"]: sample for sample in data}

    print("== split (by ecosystem)")
    parts = parts_from_config(data, config)
    for name, part in parts.items():
        tasks = Counter(sample["task_id"] for sample in part)
        print(f"  {name:10} samples {len(part):4} | ecosystems {len({s['ecosystem'] for s in part}):2} | "
              f"tasks {len(tasks):3} | samples per task {len(part) / len(tasks):.1f}")

    if args.tokens:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config["model"])
        lengths = sorted(len(tokenizer("".join(prompt_and_answer(s, config["target"], config["spec_format"])))["input_ids"])
                         for s in data)
        print(f"== token lengths: median {lengths[len(lengths) // 2]}, p90 {lengths[int(0.9 * len(lengths))]}, "
              f"max {lengths[-1]}, > {config['max_tokens']}: {sum(n > config['max_tokens'] for n in lengths)}")

    print("== request-body schemas without properties (create/update operations)")
    empty, total = set(), set()
    for sample in data:
        for key, spec in sample["specs"].items():
            for name, schema in spec.get("components", {}).get("schemas", {}).items():
                if name.endswith(("Input", "Update")):
                    ident = (sample["ecosystem"], key, json.dumps(spec.get("info", {}), sort_keys=True), name)
                    total.add(ident)
                    if not schema.get("properties"):
                        empty.add(ident)
    print(f"  {len(empty)} of {len(total)} distinct Input/Update schemas are empty ({len(empty) / len(total):.1%})")

    rows = {}
    for label in ("base", "instruct", "finetuned"):
        path = args.run / f"evaluation_{label}_test.jsonl"
        if path.exists():
            rows[label] = [json.loads(line) for line in path.open(encoding="utf-8")]
    if rows:
        summaries = {label: json.loads((args.run / f"evaluation_{label}_test.json").read_text()) for label in rows}
        print("== metrics (" + " | ".join(summaries) + ")")
        names = [n for n, v in next(iter(summaries.values())).items() if isinstance(v, float)]
        for name in names:
            print(f"  {name:20} " + " | ".join(f"{summary.get(name, float('nan')):.3f}" for summary in summaries.values()))

    for label, part in rows.items():
        failed = [row for row in part if not row["execution_passed"]]
        print(f"== {label}: {len(part)} samples, execution passed {len(part) - len(failed)}")
        syntax_errors = [r for r in part if not r["syntax_valid"]]
        print(f"  mean answer length {statistics.mean(len(r['answer']) for r in part):.0f} chars | syntax errors "
              f"{len(syntax_errors)}, of which without closing code fence (cut off at max_new_tokens): "
              f"{sum(r['answer'].count('```') < 2 for r in syntax_errors)}")
        for name, count in Counter(category(row) for row in failed).most_common():
            print(f"  {count:4} {name}")
        by_task = {}
        for row in part:
            by_task.setdefault(row["task_id"], []).append(row["execution_passed"])
        print(f"  tasks {len(by_task)}: all samples passed {sum(all(v) for v in by_task.values())}, "
              f"none passed {sum(not any(v) for v in by_task.values())}")

    for label in [label for label in ("instruct", "finetuned") if label in rows]:
        print(f"== {label}: format-only value errors")
        kinds, literal, z_in_range = Counter(), Counter(), Counter()
        for row in rows[label]:
            mismatch = body_mismatch(row["errors"][0]) if row["errors"] else None
            if not mismatch:
                continue
            got, expected = mismatch
            task = samples[row["id"]]["task"]
            for key, value in expected.items():
                if key not in got or got[key] == value or loose(got[key]) != loose(value):
                    continue
                dropped_z = isinstance(value, str) and value.endswith("Z") and got[key] == value[:-1]
                kinds["trailing Z dropped" if dropped_z else "case"] += 1
                literal["expected value literally in task" if str(value) in task else "not literally in task"] += 1
                if dropped_z:
                    in_range = re.search(re.escape(value) + r"\s*[–-]|[–-]\s*" + re.escape(value), task)
                    z_in_range["inside a time range 'Z–'" if in_range else "elsewhere"] += 1
        print(f"  {dict(kinds)} | {dict(literal)} | dropped Z: {dict(z_in_range)}")
        ranges = sum(bool(re.search(r"\dZ\s*[–-]\s*\d", samples[r["id"]]["task"])) for r in rows[label])
        print(f"  test samples whose task contains a time range '...Z–...': {ranges}")


if __name__ == "__main__":
    main()
