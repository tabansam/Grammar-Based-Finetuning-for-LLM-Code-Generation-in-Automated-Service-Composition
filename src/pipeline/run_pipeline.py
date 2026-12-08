from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from openapi_spec_validator import validate as validate_spec

import llm_client
from check_code import validate_composition
from check_execution import execute_composition
from check_spec import check_api_consistency
from grammar_metrics import measure
from step1_domain_models import SCENARIOS, generate_ecosystem
from step2_openapi_grammar import (
    DEFAULT_TARGET_PATHS, DEFAULT_VARIANTS, choose_style, compile_grammar, fuzz, fuzz_service, grammar_from_json,
    grammar_paths, grammar_to_json, prune_unused_components, variant_grammar,
)
from step3_tasks_and_plans import generate_tasks, operation_index
from step4_task_grammar import STYLES, build_task_grammar

ROOT = Path(__file__).resolve().parents[2]
MIN_API_PATHS = 4


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fuzz_api(grammar: dict, rng: random.Random, attempts: int = 30) -> tuple[dict, int]:
    best = None
    for _ in range(attempts):
        spec, variant = fuzz_service(grammar, rng)
        validate_spec(spec)
        if len(spec["paths"]) < MIN_API_PATHS:
            continue
        if not check_api_consistency(spec)["findings"]:
            return spec, variant
        best = best or (spec, variant)
    if best is None:
        raise ValueError("grammar produced no API of sufficient size")
    return best


def fuzz_task_sample(task_grammar: dict, plan: dict, rng: random.Random) -> dict:
    sample = json.loads(fuzz(task_grammar, rng=rng))
    sample["specs"] = {key: prune_unused_components(spec) for key, spec in sample["specs"].items()}
    for spec in sample["specs"].values():
        validate_spec(spec)
    indexes = {key: operation_index(spec) for key, spec in sample["specs"].items()}
    for step in plan["steps"]:
        if step["operation_id"] not in indexes[step["service"]]:
            raise ValueError(f"spec lost required operation {step['service']}.{step['operation_id']}")
    static = validate_composition(sample["code"], sample["specs"], sample["sequence"])
    if not (static["structurally_valid"] and static["endpoint_f1"] == 1 and static["exact_sequence"]):
        raise ValueError(f"static code check failed: {static['errors'] or static['calls']}")
    execution = execute_composition(sample["code"], sample["specs"], plan)
    if not execution["passed"]:
        raise ValueError(f"execution check failed: {execution['errors']}")
    return sample


def code_style(code: str) -> str:
    if "def _call(" in code:
        return "helper"
    if "httpx" in code:
        return "httpx"
    return "session" if "requests.Session()" in code else "requests"


class Ecosystem:

    def __init__(self, directory: Path, info: dict, models: dict, grammars: dict):
        self.directory, self.info, self.models, self.grammars = directory, info, models, grammars
        self.spec_sets: list[dict] = []
        self.variants: list[dict] = []
        self.plans: list[list[dict]] = []
        self.reports: list[dict] = []
        self.metrics: dict[str, dict] = {}

    @property
    def name(self) -> str:
        return self.directory.name

    @classmethod
    def create(cls, run_dir: Path, number: int, args, rng: random.Random, log=print,
               scenario: str | None = None) -> "Ecosystem":
        info = generate_ecosystem(scenario or args.scenario, args.services, args.resources, args.actions, rng)
        slug = "_".join(re.findall(r"[a-z0-9]+", info["scenario"].lower())[:5])
        ecosystem = cls(run_dir / f"eco{number:02d}_{slug}", info, {}, {})
        for service in info["services"]:
            key, model = service["key"], service.pop("model")
            model["style"] = choose_style(rng)
            grammar = compile_grammar(model, rng, variants=args.variants, target_paths=args.api_size)
            ecosystem.models[key], ecosystem.grammars[key] = model, grammar
            ecosystem.metrics[key] = measure(grammar, 20, rng)
            write_json(ecosystem.directory / "services" / key / "domain_model.json", model)
            write_json(ecosystem.directory / "services" / key / "grammar.json", grammar_to_json(grammar))
            write_json(ecosystem.directory / "services" / key / "grammar_metrics.json", ecosystem.metrics[key])
        write_json(ecosystem.directory / "ecosystem.json", info)
        ecosystem.describe(log)
        return ecosystem

    @classmethod
    def load(cls, source: Path, run_dir: Path) -> "Ecosystem":
        info = read_json(source / "ecosystem.json")
        keys = [service["key"] for service in info["services"]]
        ecosystem = cls(run_dir / source.name, info, {}, {})
        for key in keys:
            folder = source / "services" / key
            ecosystem.models[key] = read_json(folder / "domain_model.json")
            ecosystem.grammars[key] = grammar_from_json(read_json(folder / "grammar.json"))
            write_json(ecosystem.directory / "services" / key / "domain_model.json", ecosystem.models[key])
            write_json(ecosystem.directory / "services" / key / "grammar.json", grammar_to_json(ecosystem.grammars[key]))
            if (folder / "grammar_metrics.json").exists():
                ecosystem.metrics[key] = read_json(folder / "grammar_metrics.json")
        write_json(ecosystem.directory / "ecosystem.json", info)
        for set_dir in sorted((source / "sets").glob("set_*"), key=lambda d: int(d.name[4:])):
            ecosystem.add_spec_set({k: read_json(set_dir / f"{k}.json") for k in keys}, read_json(set_dir / "variants.json"))
            number = set_dir.name[4:]
            ecosystem.plans.append([read_json(f) for f in sorted(
                (source / "tasks").glob(f"set{number}_task*/plan.json"), key=lambda f: int(f.parent.name.rsplit("task", 1)[1]))])
        report = source.parent / "reports" / f"{source.name}_rejected_tasks.json"
        if report.exists():
            ecosystem.reports.append({"rejected": [r for r in read_json(report) if r["stage"] != "6_execution"]})
        return ecosystem

    def add_spec_set(self, specs: dict, variants: dict) -> None:
        self.spec_sets.append(specs)
        self.variants.append(variants)
        folder = self.directory / "sets" / f"set_{len(self.spec_sets)}"
        for key, spec in specs.items():
            write_json(folder / f"{key}.json", spec)
        write_json(folder / "variants.json", variants)

    def generate(self, args, rng: random.Random, log=print) -> None:
        for _ in range(args.spec_sets):
            apis = {key: fuzz_api(grammar, rng) for key, grammar in self.grammars.items()}
            self.add_spec_set({k: spec for k, (spec, _) in apis.items()}, {k: v for k, (_, v) in apis.items()})
        for number, specs in enumerate(self.spec_sets, start=1):
            log(f"set {number}: " + ", ".join(f"{k} {len(s['paths'])} paths/{len(operation_index(s))} ops"
                                              for k, s in specs.items()))
        for specs in self.spec_sets:
            plans, report = generate_tasks(specs, args.tasks_per_set, judge=not args.no_judge,
                                           context=self.context(), log=log, cross_share=args.cross_service_share,
                                           lookup_share=args.lookup_share, abstract_share=args.abstract_share)
            self.plans.append(plans)
            self.reports.append(report)
        for set_number, plans in enumerate(self.plans, start=1):
            for task_number, plan in enumerate(plans, start=1):
                write_json(self.directory / "tasks" / f"set{set_number}_task{task_number}" / "plan.json", plan)
        log(f"{sum(map(len, self.plans))} tasks accepted")

    def context(self) -> str:
        keys = {service["key"] for service in self.info["services"]}
        if len(keys) < 2:
            return ""
        flows = [f"- {service['key']}: {flow}" for service in self.info["services"] for flow in service["interactions"]]
        return (f"ECOSYSTEM: {self.info['scenario']} - {self.info['description']}\n"
                f"Services: {', '.join(sorted(keys))} (no others exist)\n"
                "Data flows between the services:\n" + "\n".join(flows) + "\n\n")

    def describe(self, log=print) -> None:
        log(f"scenario: {self.info['scenario']}")
        for service in self.info["services"]:
            key = service["key"]
            base = variant_grammar(self.grammars[key], 0)
            metrics = self.metrics.get(key, {})
            log(f"  {key:10} {service['name']}: {len(grammar_paths(base))} endpoints, "
                f"{sum(1 for r in base if r.startswith('<op-'))} operations, "
                f"structural entropy {metrics.get('structural_bits')} bits, "
                f"{metrics.get('distinct_apis')}/{metrics.get('apis')} distinct APIs")


def prepare(run_dir: Path, number: int, args, seed: int, scenario: str | None = None) -> Ecosystem:
    rng = random.Random(seed)
    def log(message):
        print(f"[eco{number:02d}] {message}", flush=True)
    ecosystem = Ecosystem.create(run_dir, number, args, rng, log, scenario)
    ecosystem.generate(args, rng, log)
    return ecosystem


def build_samples(ecosystem: Ecosystem, args, rng: random.Random) -> tuple[list[dict], Counter, list[dict]]:
    rows, stats, rejected = [], Counter(), []
    styles = tuple(args.code_styles)
    for set_number, (specs, variants, plans) in enumerate(
            zip(ecosystem.spec_sets, ecosystem.variants, ecosystem.plans), start=1):
        for task_number, plan in enumerate(plans, start=1):
            task_id = f"set{set_number}_task{task_number}"
            task_dir = ecosystem.directory / "tasks" / task_id
            task_grammar = build_task_grammar(ecosystem.grammars, specs, plan, args.distractors, styles, variants)
            write_json(task_dir / "plan.json", plan)
            write_json(task_dir / "task_grammar.json", grammar_to_json(task_grammar))
            seen, errors = set(), []
            for _ in range(args.samples_per_task):
                try:
                    sample = fuzz_task_sample(task_grammar, plan, rng)
                except Exception as error:
                    stats["samples_rejected"] += 1
                    errors.append(str(error))
                    print(f"  {task_id}: sample rejected: {error}")
                    continue
                key = hashlib.sha256(json.dumps(sample, sort_keys=True).encode()).hexdigest()
                if key in seen:
                    stats["samples_duplicate"] += 1
                    continue
                seen.add(key)
                stats[f"style_{code_style(sample['code'])}"] += 1
                stats["spec_paths_total"] += sum(len(s["paths"]) for s in sample["specs"].values())
                rows.append({
                    "id": f"{ecosystem.name}/{task_id}/{len(seen)}",
                    "ecosystem": ecosystem.name, "scenario": ecosystem.info["scenario"],
                    "task_id": f"{ecosystem.name}/{task_id}", "task": plan["task"], "inputs": plan["inputs"],
                    "services_used": plan["services"], "specs": sample["specs"],
                    "sequence": sample["sequence"], "code": sample["code"],
                })
            if seen:
                stats["tasks"] += 1
                stats["cross_service_tasks"] += len(plan["services"]) > 1
                write_json(task_dir / "example_sample.json", rows[-1])
            else:
                shutil.rmtree(task_dir, ignore_errors=True)
                rejected.append({"stage": "6_execution", "task": plan["task"], "reasons": sorted(set(errors))})
            print(f"[{ecosystem.name}] {task_id} [{'+'.join(plan['services'])}]: {len(seen)} samples | {plan['task']}")
    return rows, stats, rejected


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ecosystems", type=int, default=1, help="number of ecosystems (ignored with --target-tasks)")
    parser.add_argument("--target-tasks", type=int, help="create ecosystems until this many tasks passed all checks")
    parser.add_argument("--max-ecosystems", type=int, default=40, help="upper limit for --target-tasks")
    parser.add_argument("--parallel", type=int, default=3, help="ecosystems generated at the same time")
    parser.add_argument("--services", type=int, default=3, help="services per ecosystem (1 = single API)")
    parser.add_argument("--scenario", help="business scenario; random from SCENARIOS if omitted")
    parser.add_argument("--scenarios-file", type=Path,
                        help="text file with one business scenario per line, used instead of SCENARIOS")
    parser.add_argument("--resources", type=int, default=14, help="approximate resources per service")
    parser.add_argument("--actions", type=int, default=8, help="approximate non-CRUD actions per service")
    parser.add_argument("--variants", type=int, default=DEFAULT_VARIANTS, help="API variants per service grammar")
    parser.add_argument("--api-size", type=float, default=DEFAULT_TARGET_PATHS, help="expected endpoints per fuzzed API")
    parser.add_argument("--spec-sets", type=int, default=3, help="fuzzed API sets per ecosystem")
    parser.add_argument("--tasks-per-set", type=int, default=6)
    parser.add_argument("--samples-per-task", type=int, default=5)
    parser.add_argument("--lookup-share", type=float, default=0.0,
                        help="share of tasks that name entities only by a human-readable attribute (lookup first)")
    parser.add_argument("--abstract-share", type=float, default=0.0,
                        help="share of tasks without concrete values (selection by status and position only)")
    parser.add_argument("--cross-service-share", type=float, default=0.85,
                        help="share of task slots that must combine several services")
    parser.add_argument("--distractors", type=float, default=6, help="expected distractor endpoints per service")
    parser.add_argument("--code-styles", nargs="+", default=list(STYLES), choices=STYLES)
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM stages (sense, unambiguity)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--reuse", type=Path, help="previous run directory: reuse ecosystems, grammars, specs and "
                        "plans (no LLM calls) and only rebuild task grammars and samples")
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    args = parser.parse_args(argv)

    seed = args.seed if args.seed is not None else random.randrange(10**6)
    run_dir = args.out / f"run_{datetime.now():%Y%m%d_%H%M%S}"
    write_json(run_dir / "config.json", {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                                         "seed": seed, "model": llm_client.MODEL})
    llm_client.set_log_file(run_dir / "llm_log.jsonl")
    try:
        return run_pipeline(args, run_dir, random.Random(seed))
    finally:
        llm_client.set_log_file(None)


def create_ecosystems(args, run_dir: Path, rng: random.Random) -> list[Ecosystem]:
    ecosystems: list[Ecosystem] = []
    total = args.target_tasks and args.max_ecosystems or args.ecosystems
    pool_of_scenarios = SCENARIOS
    if args.scenarios_file:
        pool_of_scenarios = [line.strip() for line in args.scenarios_file.read_text().splitlines()
                             if line.strip() and not line.startswith("#")]
    scenarios = [] if args.scenario else rng.sample(pool_of_scenarios, len(pool_of_scenarios))
    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        while len(ecosystems) < total:
            accepted = sum(len(plans) for e in ecosystems for plans in e.plans)
            if args.target_tasks and accepted >= args.target_tasks:
                break
            batch = min(args.parallel, total - len(ecosystems))
            if args.target_tasks and ecosystems:
                per_ecosystem = max(1.0, accepted / len(ecosystems))
                batch = min(batch, max(1, round((args.target_tasks - accepted) / per_ecosystem)))
            numbers = range(len(ecosystems) + 1, len(ecosystems) + batch + 1)
            futures = [pool.submit(prepare, run_dir, n, args, rng.randrange(2**32),
                                   scenarios[(n - 1) % len(scenarios)] if scenarios else None) for n in numbers]
            for future in futures:
                try:
                    ecosystems.append(future.result())
                except Exception:
                    print("ecosystem failed:\n" + traceback.format_exc(limit=8))
                    total -= 1
            print(f"--- {sum(len(p) for e in ecosystems for p in e.plans)} tasks accepted in {len(ecosystems)} ecosystems")
    return ecosystems


def run_pipeline(args, run_dir: Path, rng: random.Random) -> Path:
    rows, stats, rejected = [], Counter(), {}
    if args.reuse:
        ecosystems = [Ecosystem.load(d, run_dir) for d in sorted(args.reuse.glob("eco*_*"))]
        if (args.reuse / "stats.json").exists():
            stats.update({k: v for k, v in read_json(args.reuse / "stats.json").items()
                          if k in ("tasks_proposed", "tasks_repaired", "tasks_accepted")})
    else:
        ecosystems = create_ecosystems(args, run_dir, rng)

    for ecosystem in ecosystems:
        ecosystem_rows, ecosystem_stats, execution_rejected = build_samples(ecosystem, args, rng)
        rows.extend(ecosystem_rows)
        stats.update(ecosystem_stats)
        ecosystem.reports.append({"rejected": execution_rejected})
        for report in ecosystem.reports:
            for key in ("proposed", "repaired", "accepted"):
                stats[f"tasks_{key}"] += report.get(key, 0)
            for entry in report.get("rejected", []):
                stats[f"tasks_rejected_{entry['stage']}"] += 1
                if entry["stage"] == "6_execution":
                    stats["tasks_accepted"] -= 1
            rejected.setdefault(ecosystem.name, []).extend(report.get("rejected", []))
    for name, entries in rejected.items():
        write_json(run_dir / "reports" / f"{name}_rejected_tasks.json", entries)

    with (run_dir / "samples.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    metrics = [m for e in ecosystems for m in e.metrics.values()]
    summary = {
        "ecosystems": [e.name for e in ecosystems],
        "services": sum(len(e.grammars) for e in ecosystems),
        "samples": len(rows),
        "average_spec_paths_per_sample": round(stats["spec_paths_total"] / len(rows), 1) if rows else 0,
        "grammar_mean_structural_bits": round(sum(m["structural_bits"] for m in metrics) / len(metrics), 1) if metrics else None,
        "grammar_mean_jaccard_distance": round(sum(m["mean_jaccard_distance"] for m in metrics) / len(metrics), 3) if metrics else None,
        **{k: v for k, v in sorted(stats.items()) if k != "spec_paths_total"},
    }
    write_json(run_dir / "stats.json", summary)
    print(f"\nDataset: {summary['samples']} samples from {stats['tasks']} tasks, "
          f"{stats['cross_service_tasks']} cross-service -> {run_dir}")
    print(json.dumps(summary, indent=1))
    return run_dir


if __name__ == "__main__":
    main()
