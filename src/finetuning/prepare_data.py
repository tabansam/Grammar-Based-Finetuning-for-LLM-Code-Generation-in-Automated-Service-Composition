from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


def pack(run_dir: Path, target: Path, prefix: str = "", include: list[Path] = ()) -> int:
    count = 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(target, "wt", encoding="utf-8") as handle:
        for packed in include:
            with gzip.open(packed, "rt", encoding="utf-8") as source:
                for line in source:
                    handle.write(line)
                    count += 1
        for line in (run_dir / "samples.jsonl").open(encoding="utf-8"):
            row = json.loads(line)
            ecosystem, task = row["task_id"].split("/")
            row["plan"] = json.loads((run_dir / ecosystem / "tasks" / task / "plan.json").read_text())
            for key in ("id", "ecosystem", "task_id"):
                row[key] = prefix + row[key]
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--prefix", default="", help="prefix for ecosystem, task and sample ids, e.g. v2_")
    parser.add_argument("--include", type=Path, nargs="*", default=[], help="packed files to copy in first")
    args = parser.parse_args()
    print(f"{pack(args.run_dir, args.target, args.prefix, args.include)} samples -> {args.target}")


if __name__ == "__main__":
    main()
