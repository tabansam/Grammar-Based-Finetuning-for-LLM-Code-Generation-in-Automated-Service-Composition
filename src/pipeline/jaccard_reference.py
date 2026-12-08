from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics
import sys
from pathlib import Path

from grammar_metrics import operations
from step2_openapi_grammar import fuzz_spec, grammar_from_json, variant_count, variant_grammar


def jaccard_distance(a: frozenset, b: frozenset) -> float:
    return 1 - len(a & b) / len(a | b) if a | b else 0.0


def shared_fraction_distance(share: float) -> float:
    return 1 - share / (2 - share)


def full_operations(grammar: dict, rng: random.Random) -> frozenset:
    full = dict(grammar)
    for rule, alternatives in grammar.items():
        if rule.startswith("<popt-"):
            full[rule] = [a[0] if isinstance(a, tuple) else a for a in alternatives if (a[0] if isinstance(a, tuple) else a)]
    return operations(fuzz_spec(full, rng))


def measure_grammar(grammar: dict, apis: int, rng: random.Random) -> dict:
    by_variant, same, null, universe_sizes = [], [], [], []
    for variant in range(variant_count(grammar)):
        sub = variant_grammar(grammar, variant)
        universe = sorted(full_operations(sub, rng))
        sets = [operations(fuzz_spec(sub, rng)) for _ in range(apis)]
        by_variant.append(sets)
        universe_sizes.append(len(universe))
        for a, b in itertools.combinations(sets, 2):
            same.append(jaccard_distance(a, b))
            null.append(jaccard_distance(frozenset(rng.sample(universe, min(len(a), len(universe)))),
                                         frozenset(rng.sample(universe, min(len(b), len(universe))))))
    everything = [s for sets in by_variant for s in sets]
    return {
        "sets": everything,
        "all_pairs": statistics.mean(jaccard_distance(a, b) for a, b in itertools.combinations(everything, 2)),
        "same_variant": statistics.mean(same),
        "random_subsets": statistics.mean(null),
        "operations_per_api": statistics.mean(map(len, everything)),
        "operations_in_grammar": statistics.mean(universe_sizes),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--apis", type=int, default=10, help="fuzzed APIs per variant")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    results, per_ecosystem = [], {}
    for path in sorted(args.run.glob("eco*/services/*/grammar.json")):
        result = measure_grammar(grammar_from_json(json.loads(path.read_text())), args.apis, rng)
        per_ecosystem.setdefault(path.parts[-4], []).append(result.pop("sets"))
        results.append(result)
        print(f"{path.parts[-4]}/{path.parts[-2]}: all {result['all_pairs']:.3f}, same variant "
              f"{result['same_variant']:.3f}, random {result['random_subsets']:.3f}", file=sys.stderr, flush=True)
    other = [jaccard_distance(a, b) for services in per_ecosystem.values()
             for first, second in itertools.combinations(services, 2)
             for a, b in zip(first, second)]

    summary = {key: round(statistics.mean(r[key] for r in results), 3) for key in results[0]}
    summary["other_service"] = round(statistics.mean(other), 3) if other else None
    summary["grammars"] = len(results)
    summary["analytic"] = {f"{int(share * 100)}% shared operations": round(shared_fraction_distance(share), 3)
                           for share in (1.0, 0.9, 0.75, 0.5, 0.25, 0.1, 0.0)}
    print(json.dumps(summary, indent=1))
    (args.run / "jaccard_reference.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
