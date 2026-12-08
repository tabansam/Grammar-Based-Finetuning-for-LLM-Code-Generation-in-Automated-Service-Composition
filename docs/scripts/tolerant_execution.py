import argparse
import ast
import gzip
import json
import re
from pathlib import Path

MISMATCH = re.compile(r"step \d+ \(([^.]+)\.([^)]+)\): (body|query) (\{.*\}), expected (\{.*\})$")


def loose(value):
    if isinstance(value, str):
        return re.sub(r"(t\d\d:\d\d:\d\d)(z|\+00:00)$", r"\1", value.strip().lower())
    return value


def implied_literals(sample: dict, service: str, operation: str, location: str) -> set[str]:
    task = sample["task"].lower()
    names = set()
    for step in sample["plan"]["steps"]:
        if step["service"] == service and step["operation_id"] == operation:
            for name, arg in step["arguments"].get(location, {}).items():
                if arg.get("source") == "literal" and str(arg.get("value")).lower() not in task:
                    names.add(name)
    return names


def tolerable(error: str, sample: dict, level: int) -> bool:
    match = MISMATCH.match(error)
    if not match:
        return False
    service, operation, location = match.group(1), match.group(2), match.group(3)
    try:
        got, expected = ast.literal_eval(match.group(4)), ast.literal_eval(match.group(5))
    except (ValueError, SyntaxError):
        return False
    free = implied_literals(sample, service, operation, location) if level == 2 else set()
    return all(key in free or (key in got and loose(got[key]) == loose(value)) for key, value in expected.items())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path, help="dataset file (jsonl.gz) with plans")
    parser.add_argument("results", type=Path, nargs="+", help="per-sample evaluation results (jsonl)")
    parser.add_argument("--suffix", default="", help="if set, write each result file again with the fields "
                        "execution_t1 and execution_t2 to <name><suffix>.jsonl")
    args = parser.parse_args()
    samples = {row["id"]: row for row in map(json.loads, gzip.open(args.dataset, "rt", encoding="utf-8"))}
    for path in args.results:
        rows = [json.loads(line) for line in path.open(encoding="utf-8")]
        counts = [0, 0, 0]
        for row in rows:
            for level in range(3):
                passed = bool(row["execution_passed"]) or (
                    level > 0 and row["syntax_valid"] and bool(row["errors"])
                    and all(tolerable(e, samples[row["id"]], level) for e in row["errors"]))
                counts[level] += passed
                if level:
                    row[f"execution_t{level}"] = passed
        if args.suffix:
            with path.with_name(path.stem + args.suffix + ".jsonl").open("w", encoding="utf-8") as out:
                out.writelines(json.dumps(row) + "\n" for row in rows)
        n = len(rows)
        print(f"{path}: strict {counts[0] / n:.3f}  T1 {counts[1] / n:.3f}  T2 {counts[2] / n:.3f}  (n={n})")


if __name__ == "__main__":
    main()
