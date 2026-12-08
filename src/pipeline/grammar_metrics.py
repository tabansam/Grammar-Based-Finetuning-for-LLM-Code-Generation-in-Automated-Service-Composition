from __future__ import annotations

import itertools
import math
import re

from step2_openapi_grammar import NONTERMINAL_PATTERN, Grammar, fuzz_spec
from step3_tasks_and_plans import HTTP_METHODS


def _probabilities(alternatives) -> list[float]:
    given = [a[1].get("prob") if isinstance(a, tuple) else None for a in alternatives]
    rest = [p for p in given if p is None]
    remaining = max(0.0, 1.0 - sum(p for p in given if p is not None))
    return [p if p is not None else remaining / len(rest) for p in given]


STRUCTURAL_RULE = re.compile(r"<(?:v\d+\.)?(?:start|paths|popt-\d+|path-[^<>]*)>")


def grammar_entropy(grammar: Grammar, start: str = "<start>") -> dict:
    shannon: dict[str, float] = {}
    structural: dict[str, float] = {}
    log_count: dict[str, float] = {}
    active: set[str] = set()

    def visit(rule: str) -> None:
        if rule in shannon:
            return
        if rule in active:
            raise ValueError(f"Recursive grammar at {rule}")
        active.add(rule)
        alternatives = grammar[rule]
        entropies, structures, counts = [], [], []
        for alternative in alternatives:
            text = alternative[0] if isinstance(alternative, tuple) else alternative
            children = re.findall(NONTERMINAL_PATTERN, text)
            for child in children:
                visit(child)
            entropies.append(sum(shannon[c] for c in children))
            structures.append(sum(structural[c] for c in children))
            counts.append(sum(log_count[c] for c in children))
        probabilities = _probabilities(alternatives)
        shannon[rule] = sum(p * (-math.log2(p) + h) for p, h in zip(probabilities, entropies) if p > 0)
        own = bool(STRUCTURAL_RULE.fullmatch(rule))
        structural[rule] = sum(p * (-math.log2(p) * own + h) for p, h in zip(probabilities, structures) if p > 0)
        top = max(counts)
        log_count[rule] = top + math.log2(sum(2 ** (c - top) for c in counts))
        active.discard(rule)

    visit(start)
    return {"shannon_bits": round(shannon[start], 1), "structural_bits": round(structural[start], 1),
            "log2_derivations": round(log_count[start], 1)}


def operations(spec: dict) -> frozenset:
    return frozenset((path, method) for path, item in spec["paths"].items() for method in item if method in HTTP_METHODS)


def spec_diversity(specs: list[dict]) -> dict:
    sets = [operations(spec) for spec in specs]
    distances = [1 - len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2) if a | b]
    return {
        "apis": len(specs),
        "distinct_apis": len(set(sets)),
        "mean_jaccard_distance": round(sum(distances) / len(distances), 3) if distances else 0.0,
        "mean_operations": round(sum(map(len, sets)) / len(sets), 1) if sets else 0.0,
    }


def measure(grammar: Grammar, samples: int = 20, rng=None) -> dict:
    return {**grammar_entropy(grammar), **spec_diversity([fuzz_spec(grammar, rng) for _ in range(samples)])}
