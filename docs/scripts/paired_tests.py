import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def load(path: Path) -> dict[str, dict]:
    return {row["id"]: row for row in map(json.loads, path.open(encoding="utf-8"))}


def sign_test(better: int, worse: int) -> float:
    n, k = better + worse, min(better, worse)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def cluster_key(sample_id: str, row: dict, cluster: str) -> str:
    if cluster == "task":
        return row.get("task_id") or sample_id.rsplit("/", 1)[0]
    if cluster == "ecosystem":
        return sample_id.split("/")[0]
    return sample_id


def bootstrap(clusters: list[list[float]], resamples: int = 10000, seed: int = 0) -> tuple[float, float]:
    rnd, n = random.Random(seed), len(clusters)
    means = []
    for _ in range(resamples):
        drawn = [clusters[rnd.randrange(n)] for _ in range(n)]
        means.append(sum(map(sum, drawn)) / sum(map(len, drawn)))
    means.sort()
    return means[int(0.025 * resamples)], means[int(0.975 * resamples)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("a", type=Path, help="per-query results of model A (jsonl)")
    parser.add_argument("b", type=Path, help="per-query results of model B (jsonl)")
    parser.add_argument("metrics", nargs="+", help="fields to compare, e.g. f1 exact endpoint_f1 execution_passed")
    parser.add_argument("--cluster", choices=["none", "task", "ecosystem"], default="none",
                        help="resample and count whole tasks or ecosystems instead of single samples")
    args = parser.parse_args()
    a, b = load(args.a), load(args.b)
    ids = sorted(set(a) & set(b))
    print(f"{len(ids)} paired queries (B - A), cluster: {args.cluster}")
    for metric in args.metrics:
        groups = defaultdict(list)
        for i in ids:
            groups[cluster_key(i, a[i], args.cluster)].append(float(b[i][metric]) - float(a[i][metric]))
        clusters = list(groups.values())
        cluster_means = [sum(c) / len(c) for c in clusters]
        better, worse = sum(d > 0 for d in cluster_means), sum(d < 0 for d in cluster_means)
        low, high = bootstrap(clusters)
        mean = sum(map(sum, clusters)) / len(ids)
        print(f"  {metric:18} mean {mean:+.3f}  95% CI [{low:+.3f}, {high:+.3f}]  "
              f"B better {better} / worse {worse} of {len(clusters)}  sign test p={sign_test(better, worse):.4f}")


if __name__ == "__main__":
    main()
