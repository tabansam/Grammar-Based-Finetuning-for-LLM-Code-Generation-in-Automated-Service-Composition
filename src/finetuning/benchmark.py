from __future__ import annotations

import argparse
import ast
import copy
import json
import logging
import re
import statistics
import sys
from pathlib import Path

from tqdm.auto import tqdm

from evaluate import chat_prompt_ids, extract_code, few_shot_examples, generate, load_generator, raw_prompt_ids
from data import prompt_and_answer
from check_code import validate_composition
from export_dataset import record
from step3_tasks_and_plans import HTTP_METHODS
from step4_task_grammar import base_url_names

DUMMY_ARGUMENTS = {"int": "1", "float": "1.0", "bool": "True", "list": "[]", "dict": "{}"}


def service_key(folder: str) -> str:
    words = re.findall(r"[a-z0-9]+", re.sub(r"^\d+-", "", folder).lower())
    words = [w for w in words if w not in {"service", "services", "api", "system", "and", "the", "for", "of"}]
    return "_".join(words[:3]) or "service"


def load_socbenchd(root: Path) -> list[dict]:
    cases = []
    for instance in sorted((root / "socbench-d" / "benchmark").glob("socbenchd_*")):
        for domain in sorted(d for d in instance.iterdir() if d.is_dir()):
            specs = {}
            for folder in sorted(d for d in domain.iterdir() if (d / "openapi.json").exists()):
                key = service_key(folder.name)
                while key in specs:
                    key += "_2"
                specs[key] = json.loads((folder / "openapi.json").read_text())
            for index, query in enumerate(json.loads((domain / "queries.json").read_text())["queries"]):
                cases.append({"id": f"{instance.name}/{domain.name}/{index:02d}", "group": domain.name,
                              "query": query["query"], "expected": list(dict.fromkeys(query["endpoints"])), "specs": specs})
    return cases


def load_restbench(root: Path) -> list[dict]:
    data = root / "socbench-d" / "code" / "src" / "benchmark" / "restbench" / "data"
    cases = []
    for name in ("spotify", "tmdb"):
        spec = json.loads((data / "specs" / f"{name}_oas.json").read_text())
        for index, query in enumerate(json.loads((data / "datasets" / f"{name}.json").read_text())):
            cases.append({"id": f"{name}/{index:03d}", "group": name, "query": query["query"],
                          "expected": list(dict.fromkeys(query["solution"])), "specs": {name: spec}})
    return cases


def _operation_id(method: str, path: str) -> str:
    words = []
    for segment in path.strip("/").split("/"):
        parameter = re.fullmatch(r"\{(.+)\}", segment)
        words += ["by"] + re.findall(r"[A-Za-z0-9]+", parameter.group(1)) if parameter else re.findall(r"[A-Za-z0-9]+", segment)
    return method + "".join(w[:1].upper() + w[1:] for w in words)


def normalize_spec(spec: dict) -> dict:
    spec = copy.deepcopy(spec)
    schemas = spec.setdefault("components", {}).setdefault("schemas", {})
    used = set()

    def hoist(container: dict, name: str) -> None:
        schema = container.get("schema")
        if not isinstance(schema, dict) or "$ref" in schema:
            return
        if schema.get("type") == "array" and isinstance(schema.get("items"), dict) and "properties" in schema["items"]:
            hoist(schema, name[:-len("Response")] + "Item" if name.endswith("Response") else name + "Item")
        elif "properties" in schema:
            while name in schemas:
                name += "_"
            schemas[name] = schema
            container["schema"] = {"$ref": f"#/components/schemas/{name}"}

    for path, item in spec.get("paths", {}).items():
        shared = item.get("parameters", [])
        for method in HTTP_METHODS:
            operation = item.get(method)
            if not isinstance(operation, dict):
                continue
            if shared:
                names = {(p.get("name"), p.get("in")) for p in operation.get("parameters", [])}
                operation["parameters"] = operation.get("parameters", []) + [
                    p for p in shared if (p.get("name"), p.get("in")) not in names]
            operation_id = operation.get("operationId") or _operation_id(method, path)
            while operation_id in used:
                operation_id += "_"
            used.add(operation_id)
            operation["operationId"] = operation_id
            title = operation_id[:1].upper() + operation_id[1:]
            body = operation.get("requestBody", {}).get("content", {}).get("application/json")
            if body:
                hoist(body, f"{title}Input")
            for code, response in operation.get("responses", {}).items():
                media = response.get("content", {}).get("application/json") if isinstance(response, dict) else None
                if str(code).startswith("2") and media:
                    hoist(media, f"{title}Response")
    return spec


def as_sample(case: dict, spec_format: str) -> dict:
    specs = {key: normalize_spec(spec) if spec_format == "compact" else spec for key, spec in case["specs"].items()}
    bases = base_url_names(list(specs))
    signature = ", ".join(f"{bases[key]}: str" for key in specs)
    return {"id": case["id"], "ecosystem": case["group"], "task_id": case["id"], "task": case["query"],
            "code": f"def run({signature}):\n", "specs": specs, "sequence": [], "services_used": list(specs)}


def convert_to_regex(endpoint: str, benchmark_name: str) -> str:
    if benchmark_name == "restbench.json":
        endpoint_regex = re.sub(r"{(.*?)}", "([^/]*?)", endpoint)
        endpoint_regex = re.sub(r" /", " ((/3|/v1)?)/", endpoint_regex)
    else:
        endpoint_regex = re.sub(r"{(.*?)}", "(.*?)", endpoint)
        endpoint_regex = re.sub(r" /", " ((/v1)?)/", endpoint_regex)
    endpoint_regex = re.sub(r"(/)$", "(/?)", endpoint_regex)
    return "^" + endpoint_regex + "$"


def invocation(code: str, case: dict) -> str:
    tree = ast.parse(code)
    function = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run"), None)
    if function is None:
        return ""
    keys = list(case["specs"])
    servers = {name: (case["specs"][key].get("servers") or [{"url": f"https://{key}.example.com"}])[0]["url"]
               for key, name in base_url_names(keys).items()}
    arguments = []
    for argument in function.args.args:
        if argument.arg in servers:
            arguments.append(repr(servers[argument.arg]))
        elif argument.arg.endswith("_url") or argument.arg == "base_url":
            arguments.append(repr(next(iter(servers.values()))))
        else:
            annotation = ast.unparse(argument.annotation) if argument.annotation else "str"
            arguments.append(DUMMY_ARGUMENTS.get(annotation, repr("value")))
    return f"\n\nrun({', '.join(arguments)})\n"


_NORMALIZED: dict[int, dict] = {}


def score(answer: str, case: dict, benchmark: str) -> dict:
    from socbenchsc import Analysis
    code = extract_code(answer)
    result = {"syntax_valid": True, "analysable": True, "found": [], "error": None}
    try:
        ast.parse(code)
    except SyntaxError as error:
        result.update(syntax_valid=False, analysable=False, error=f"SyntaxError: {error}")
    specs = _NORMALIZED.setdefault(id(case["specs"]), {k: normalize_spec(s) for k, s in case["specs"].items()})
    static = validate_composition(code, specs)
    result.update(structurally_valid=static["structurally_valid"], static_errors=static["errors"][:3])
    if result["syntax_valid"]:
        try:
            result["found"] = sorted(Analysis(code + invocation(code, case)).perform_analysis())
        except Exception as error:
            result.update(analysable=False, error=f"{type(error).__name__}: {error}"[:300])
    name = "restbench.json" if benchmark == "restbench" else "socbenchd"
    patterns = {endpoint: re.compile(convert_to_regex(endpoint, name)) for endpoint in case["expected"]}
    hit_expected = [e for e, pattern in patterns.items() if any(pattern.match(f) for f in result["found"])]
    hit_found = [f for f in result["found"] if any(pattern.match(f) for pattern in patterns.values())]
    precision = len(hit_found) / len(result["found"]) if result["found"] else 0.0
    recall = len(hit_expected) / len(patterns)
    result.update(precision=precision, recall=recall,
                  f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                  complete=recall == 1.0, exact=recall == 1.0 and precision == 1.0)
    return result


METRICS = ("syntax_valid", "structurally_valid", "analysable", "precision", "recall", "f1", "complete", "exact")


def summarize(rows: list[dict]) -> dict:
    return {"queries": len(rows), **{m: round(statistics.mean(float(r[m]) for r in rows), 4)
                                     for m in METRICS if m in rows[0]}} if rows else {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socbench", type=Path, required=True, help="clone of https://github.com/IAAS/SOCBench")
    parser.add_argument("--benchmark", choices=["socbenchd", "restbench"], required=True)
    parser.add_argument("--run", type=Path, required=True, help="output directory of train.py")
    parser.add_argument("--base", action="store_true", help="evaluate the base model without fine-tuning")
    parser.add_argument("--instruct", metavar="MODEL", help="evaluate this instruction-tuned model (prompted baseline)")
    parser.add_argument("--shots", type=int, default=1, help="solved training samples in the prompt with --instruct")
    parser.add_argument("--spec-format", choices=["compact", "json"], default="compact")
    parser.add_argument("--limit", type=int, default=0, help="evaluate only the first n queries")
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--max-prompt-tokens", type=int, default=32000, help="longer prompts are skipped")
    parser.add_argument("--rescore", action="store_true", help="score the saved answers again (no generation)")
    parser.add_argument("--restart", action="store_true", help="discard saved answers of this configuration")
    args = parser.parse_args()
    sys.path.insert(0, str(args.socbench / "socbenchsc" / "src"))
    logging.getLogger().setLevel(logging.ERROR)

    config = json.loads((args.run / "training_config.json").read_text())
    cases = load_socbenchd(args.socbench) if args.benchmark == "socbenchd" else load_restbench(args.socbench)
    cases = cases[:args.limit] if args.limit else cases
    label = "instruct" if args.instruct else "base" if args.base else "finetuned"
    stem = args.run / f"benchmark_{args.benchmark}_{args.spec_format}_{label}"
    answers = stem.with_suffix(".jsonl")
    saved = {}
    if answers.exists() and not args.restart:
        saved = {row["id"]: row for row in map(json.loads, answers.open(encoding="utf-8"))}

    if args.rescore:
        rows = [{**saved[c["id"]], **score(saved[c["id"]]["answer"], c, args.benchmark)} for c in cases if c["id"] in saved]
        with answers.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        todo = [case for case in cases if case["id"] not in saved]
        if todo:
            if args.instruct:
                model, tokenizer = load_generator(args.instruct)
            elif args.base:
                model, tokenizer = load_generator(config["model"])
            elif config["full"]:
                model, tokenizer = load_generator(str(args.run / "model"))
            else:
                model, tokenizer = load_generator(config["model"], args.run / "model")
            shots = few_shot_examples(config, args.shots) if args.instruct else []
            chat = bool(args.instruct) or config.get("chat", False)
            with answers.open("w" if args.restart else "a", encoding="utf-8") as handle:
                for case in tqdm(todo):
                    sample = as_sample(case, args.spec_format)
                    if chat:
                        prompt_ids = chat_prompt_ids(tokenizer, record(sample, "code", args.spec_format)["messages"], shots)
                    else:
                        prompt_ids = raw_prompt_ids(tokenizer, prompt_and_answer(sample, "code", args.spec_format)[0])
                    if len(prompt_ids) > args.max_prompt_tokens:
                        answer = ""
                        result = {**score("", case, args.benchmark), "syntax_valid": False, "analysable": False,
                                  "error": f"prompt too long ({len(prompt_ids)} tokens)"}
                    else:
                        answer = generate(model, tokenizer, prompt_ids, args.max_new_tokens)
                        result = score(answer, case, args.benchmark)
                    row = {"id": case["id"], "group": case["group"], "query": case["query"], "expected": case["expected"],
                           "prompt_tokens": len(prompt_ids), "answer": answer, **result}
                    saved[case["id"]] = row
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
        rows = [saved[c["id"]] for c in cases if c["id"] in saved]

    summary = {"benchmark": args.benchmark, "spec_format": args.spec_format, "variant": label,
               "model": args.instruct or config["model"], **({"shots": args.shots} if args.instruct else {}),
               "overall": summarize(rows),
               "groups": {g: summarize([r for r in rows if r["group"] == g]) for g in dict.fromkeys(r["group"] for r in rows)}}
    stem.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "groups"}, indent=1))


if __name__ == "__main__":
    main()
