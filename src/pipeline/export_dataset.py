from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from step3_tasks_and_plans import describe_specs

SYSTEM = {
    "code": ("You compose REST services. Given a task and the OpenAPI specifications of the available "
             "services, write a Python function with the given signature that performs exactly the "
             "required API calls in a valid order. Return only the code."),
    "sequence": ("You compose REST services. Given a task and the OpenAPI specifications of the available "
                 "services, return the JSON list of API calls (service, operationId, method, path) that "
                 "solves the task, in execution order. Return only the JSON."),
}


def signature(code: str) -> str:
    match = re.search(r"^def run\(.*\):$", code, re.MULTILINE)
    return match.group(0)[4:-1] if match else ""


def record(row: dict, target: str, spec_format: str) -> dict:
    if spec_format == "json":
        specs = "\n\n".join(f"SERVICE {key}:\n{json.dumps(spec, ensure_ascii=False, separators=(',', ':'))}"
                            for key, spec in row["specs"].items())
    else:
        specs = describe_specs(row["specs"])
    user = f"TASK: {row['task']}\n\n"
    if target == "code":
        user += f"SIGNATURE: {signature(row['code'])}\n\n"
    user += f"SERVICES:\n{specs}"
    answer = row["code"] if target == "code" else json.dumps(row["sequence"], ensure_ascii=False)
    return {
        "messages": [{"role": "system", "content": SYSTEM[target]},
                     {"role": "user", "content": user},
                     {"role": "assistant", "content": answer}],
        "meta": {"id": row["id"], "ecosystem": row["ecosystem"], "task_id": row["task_id"],
                 "sequence": row["sequence"], "services_used": row["services_used"]},
    }


def export(run_dir: Path, target: str = "code", spec_format: str = "compact") -> Path:
    target_file = run_dir / "export" / f"{target}_{spec_format}.jsonl"
    target_file.parent.mkdir(parents=True, exist_ok=True)
    lengths = []
    with (run_dir / "samples.jsonl").open(encoding="utf-8") as rows, target_file.open("w", encoding="utf-8") as handle:
        for line in rows:
            entry = record(json.loads(line), target, spec_format)
            lengths.append(sum(len(m["content"]) for m in entry["messages"]) // 4)
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    if lengths:
        print(f"{len(lengths)} records, ~tokens median {int(statistics.median(lengths))}, max {max(lengths)} -> {target_file}")
    return target_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--target", choices=["code", "sequence"], default="code")
    parser.add_argument("--spec-format", choices=["compact", "json"], default="compact",
                        help="compact: operation/schema summary (~4x fewer tokens); json: full OpenAPI documents")
    args = parser.parse_args()
    export(args.run_dir, args.target, args.spec_format)


if __name__ == "__main__":
    main()
