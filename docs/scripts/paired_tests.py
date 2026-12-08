import argparse
import json
import math
import random
from pathlib import Path


def load(path: Path) -> dict[str, dict]:
    return {row["id"]: row for row in map(json.loads, path.open(encoding="utf-8"))}


def sign_test(better: int, worse: int) -> float:
    n, k = better + worse, min(better, worse)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def bootstrap(differences: list[float], resamples: int = 10000, seed: int = 0) -> tuple[float, float]:
    rnd, n = random.Random(seed), len(differences)
    means = sorted(sum(differences[rnd.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("a", type=Path, help="per-query results of model A (jsonl)")
    parser.add_argument("b", type=Path, help="per-query results of model B (jsonl)")
    parser.add_argument("metrics", nargs="+", help="fields to compare, e.g. f1 exact endpoint_f1 execution_passed")
    args = parser.parse_args()
    a, b = load(args.a), load(args.b)
    ids = sorted(set(a) & set(b))
    print(f"{len(ids)} paired queries (B - A)")
    for metric in args.metrics:
        differences = [float(b[i][metric]) - float(a[i][metric]) for i in ids]
        better, worse = sum(d > 0 for d in differences), sum(d < 0 for d in differences)
        low, high = bootstrap(differences)
        print(f"  {metric:18} mean {sum(differences) / len(differences):+.3f}  95% CI [{low:+.3f}, {high:+.3f}]  "
              f"B better {better} / worse {worse}  sign test p={sign_test(better, worse):.4f}")


if __name__ == "__main__":
    main()
