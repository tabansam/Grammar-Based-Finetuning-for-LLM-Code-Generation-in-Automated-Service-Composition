from __future__ import annotations

import copy
import itertools
import json
import re

from fuzzingbook.Grammars import is_valid_grammar, opts, trim_grammar

from step2_openapi_grammar import (
    PATHS_RULE, Grammar, grammar_paths, inclusion_probability,
    lit, namespace, obj, parent_path, referenced_schemas, variant_grammar, with_parents,
)

MUTATING = {"post", "put", "patch", "delete"}
MAX_ORDERINGS = 6
STYLES = ("session", "requests", "httpx", "helper")
NAMINGS = ("semantic", "numbered")
_NT = "\x00"


def _pinned_operation(grammar: Grammar, method: str, operation: dict) -> str:
    operation_id = operation["operationId"]
    pairs = []
    for key, value in operation.items():
        rule = {"summary": f"<sum-{operation_id}>", "description": f"<desc-{operation_id}>"}.get(key)
        pairs.append((key, f'"{rule}"' if rule in grammar else lit(value)))
    return f'"{method}":' + obj(*pairs)


def _schema_names(grammar: Grammar) -> list[str]:
    return [json.loads(name) for name in re.findall(r'("(?:\\.|[^"\\])*")\s*:\s*<schema-', grammar["<schemas>"][0])]


def _spec_rules(grammar: Grammar, source: dict, plan_ops: set[tuple[str, str]], distractors: float) -> Grammar:
    rules: Grammar = {}
    all_paths = grammar_paths(grammar)
    plan_paths = {path for path, _ in plan_ops}
    anchor_paths = plan_paths or set(source["paths"])
    missing = anchor_paths - set(all_paths)
    if missing:
        raise ValueError(f"Paths outside the domain grammar: {sorted(missing)}")
    required = with_parents(anchor_paths, all_paths)

    item_rules = dict(all_paths)
    for index, path in enumerate(sorted(plan_paths)):
        fragments = []
        for method, operation in source["paths"][path].items():
            if (path, method) in plan_ops:
                fragments.append(_pinned_operation(grammar, method, operation))
            else:
                fragments.append(f"<op-{operation['operationId']}>")
        item_rules[path] = f"<task-item-{index}>"
        rules[item_rules[path]] = ["{" + ",".join(fragments) + "}"]

    def parent_of(path: str) -> str | None:
        return parent_path(path, all_paths)

    ordered = sorted(all_paths, key=lambda p: (p not in required, p))
    node = {path: f"<task-node-{i}>" for i, path in enumerate(ordered)}
    children: dict[str | None, list[str]] = {}
    for path in ordered:
        children.setdefault(parent_of(path), []).append(path)
    probability = inclusion_probability(ordered, parent_of, required, distractors)

    def slot(path: str) -> str:
        if path in required:
            return "," + node[path]
        rule = f"<task-opt-{node[path][11:-1]}>"
        rules[rule] = [("", opts(prob=1 - probability)), ("," + node[path], opts(prob=probability))]
        return rule

    for path in ordered:
        rules[node[path]] = [f"{lit(path)}:{item_rules[path]}" + "".join(slot(c) for c in children.get(path, []))]
    roots = children[None]
    if roots[0] not in required:
        raise ValueError("No required root endpoint")
    rules["<task-paths>"] = ["{" + node[roots[0]] + "".join(slot(r) for r in roots[1:]) + "}"]

    source_schemas = source["components"]["schemas"]
    pinned = referenced_schemas([source["paths"][p][m] for p, m in plan_ops], source_schemas)
    names = list(dict.fromkeys(_schema_names(grammar) + sorted(pinned)))
    rules["<task-schemas>"] = ["{" + ",".join(
        f"{lit(name)}:{lit(source_schemas[name]) if name in pinned else f'<schema-{name}>'}" for name in names
    ) + "}"]
    rules["<task-spec>"] = [
        alternative.replace(f'"paths":{PATHS_RULE}', '"paths":<task-paths>').replace('"schemas":<schemas>', '"schemas":<task-schemas>')
        for alternative in grammar["<spec>"]
    ]
    return rules


def dependencies(plan: dict) -> set[tuple[int, int]]:
    edges = set()
    for after, step in enumerate(plan["steps"]):
        for bindings in step["arguments"].values():
            for binding in bindings.values():
                if binding["source"] == "step":
                    edges.add((binding["step"], after))
        for before in range(after):
            if step["method"] in MUTATING or plan["steps"][before]["method"] in MUTATING:
                edges.add((before, after))
    return edges


def valid_orderings(plan: dict, limit: int = MAX_ORDERINGS) -> list[tuple[int, ...]]:
    edges = dependencies(plan)
    orderings = []
    for order in itertools.permutations(range(len(plan["steps"]))):
        position = {step: i for i, step in enumerate(order)}
        if all(position[a] < position[b] for a, b in edges):
            orderings.append(order)
            if len(orderings) == limit:
                break
    return orderings


def _snake(text: str) -> str:
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text).lower()


def base_url_names(services: list[str]) -> dict[str, str]:
    if len(services) == 1:
        return {services[0]: "base_url"}
    return {key: f"{key}_url" for key in services}


def client_names(services: list[str]) -> dict[str, str]:
    if len(services) == 1:
        return {services[0]: "client"}
    return {key: f"{key}_client" for key in services}


def variable_names(plan: dict, naming: str) -> list[str]:
    reserved = set(plan["inputs"]) | set(base_url_names(plan["services"]).values()) | set(
        client_names(plan["services"]).values()) | {"response", "session", "requests", "httpx", "run"}
    names = []
    for index, step in enumerate(plan["steps"]):
        if naming == "numbered":
            names.append(f"result_{index + 1}")
            continue
        base = _snake(step["operation_id"])
        base = re.sub(r"^(get|list|create|update|replace|delete)_", lambda m: {
            "get": "", "list": "", "create": "new_", "update": "updated_", "replace": "replaced_", "delete": "deleted_"}[m.group(1)], base)
        base = base or "result"
        candidate, suffix = base, 2
        while candidate in names or candidate in reserved:
            candidate, suffix = f"{base}_{suffix}", suffix + 1
        names.append(candidate)
    return names


def _expression(binding: dict, names: list[str]) -> str:
    if binding["source"] == "input":
        return binding["input"]
    if binding["source"] == "literal":
        return repr(binding["value"])
    return names[binding["step"]] + "".join(f"[{t}]" if isinstance(t, int) else f"['{t}']" for t in binding["path"])


def _url(step: dict, names: list[str], base: str | None) -> str:
    path = step["path"]
    for name, binding in step["arguments"]["path"].items():
        path = path.replace("{" + name + "}", "{" + _expression(binding, names) + "}")
    if base:
        return f'f"{{{base}}}{path}"'
    return f'f"{path}"' if step["arguments"]["path"] else f'"{path}"'


def _dict_literal(bindings: dict, names: list[str]) -> str:
    return "{" + ", ".join(f'"{key}": {_expression(b, names)}' for key, b in bindings.items()) + "}"


def _step_code(plan: dict, index: int, names: list[str], style: str) -> str:
    step = plan["steps"][index]
    base = base_url_names(plan["services"])[step["service"]]
    indent = " " * (8 if style == "httpx" else 4)
    comment = f"{_NT}<task-comment-{style}-{index}>{_NT}"
    kwargs = []
    if step["arguments"]["query"]:
        kwargs.append(f"params={_dict_literal(step['arguments']['query'], names)}")
    if step["arguments"]["body"] or step.get("has_body"):
        kwargs.append(f"json={_dict_literal(step['arguments']['body'], names)}")
    method, var = step["method"], names[index]
    keep = step["returns_content"]
    if style == "helper":
        call = f'_call({base}, "{method.upper()}", {_url(step, names, None)}' + "".join(f", {k}" for k in kwargs) + ")"
        return comment + indent + (f"{var} = {call}\n" if keep else f"{call}\n")
    if style == "session":
        arguments = [_url(step, names, base)] + kwargs + ["timeout=30"]
        call = f"session.{method}(\n" + "".join(f"{indent}    {a},\n" for a in arguments) + f"{indent})"
    elif style == "requests":
        call = f"requests.{method}(" + ", ".join([_url(step, names, base)] + kwargs + ["timeout=30"]) + ")"
    else:
        client = client_names(plan["services"])[step["service"]]
        call = f"{client}.{method}(" + ", ".join([_url(step, names, None)] + kwargs) + ")"
    code = f"{comment}{indent}response = {call}\n{indent}response.raise_for_status()\n"
    if keep:
        code += f"{indent}{var} = response.json()\n"
    return code


def _python_type(value) -> str:
    return {bool: "bool", int: "int", float: "float", str: "str", list: "list", dict: "dict"}.get(type(value), "object")


_HEADERS = {
    "session": "import requests\n\n\n",
    "requests": "import requests\n\n\n",
    "httpx": "import httpx\n\n\n",
    "helper": ("import requests\n\n\n"
               "def _call(base_url: str, method: str, path: str, **kwargs):\n"
               "    response = requests.request(method, base_url + path, timeout=30, **kwargs)\n"
               "    response.raise_for_status()\n"
               "    return response.json() if response.content else None\n\n\n"),
}


def _setup(style: str, services: list[str]) -> str:
    if style == "session":
        return "    session = requests.Session()\n"
    if style == "httpx":
        bases, clients = base_url_names(services), client_names(services)
        managers = ", ".join(f"httpx.Client(base_url={bases[k]}, timeout=30.0) as {clients[k]}" for k in services)
        return f"    with {managers}:\n"
    return ""


def _encode(raw: str) -> str:
    parts = raw.split(_NT)
    return "".join(part if i % 2 else lit(part)[1:-1] for i, part in enumerate(parts))


def _composition_rules(plan: dict, styles=STYLES) -> Grammar:
    rules: Grammar = {}
    steps = plan["steps"]
    orderings = valid_orderings(plan)
    rules["<composition>"] = [
        '"sequence":' + lit([
            {"service": steps[i]["service"], "operationId": steps[i]["operation_id"],
             "method": steps[i]["method"].upper(), "path": steps[i]["path"]}
            for i in order]) + f',"code":"<code-{k}>"'
        for k, order in enumerate(orderings)]
    bases = base_url_names(plan["services"])
    signature = ", ".join([f"{bases[k]}: str" for k in plan["services"]]
                          + [f"{name}: {_python_type(value)}" for name, value in plan["inputs"].items()])
    doc = plan["task"].replace("\\", "\\\\").replace('"""', "'''")
    rules["<task-docstring>"] = ["", _encode(f'    """{doc}"""\n')]
    alternatives = {k: [] for k in range(len(orderings))}
    for style in styles:
        indent = " " * (8 if style == "httpx" else 4)
        for index, step in enumerate(steps):
            rules[f"<task-comment-{style}-{index}>"] = ["", _encode(f"{indent}# {step['purpose']}\n")]
        for naming in NAMINGS:
            names = variable_names(plan, naming)
            for index in range(len(steps)):
                rules[f"<task-step-{style}-{naming}-{index}>"] = [_encode(_step_code(plan, index, names, style))]
            final = names[len(steps) - 1] if steps[-1]["returns_content"] else "None"
            for k, order in enumerate(orderings):
                raw = (_HEADERS[style] + f"def run({signature}):\n" + f"{_NT}<task-docstring>{_NT}"
                       + _setup(style, plan["services"])
                       + "".join(f"{_NT}<task-step-{style}-{naming}-{i}>{_NT}" for i in order)
                       + f"{indent}return {final}\n")
                alternatives[k].append(_encode(raw))
    for k, code in alternatives.items():
        rules[f"<code-{k}>"] = code
    return rules


def build_task_grammar(grammars: dict[str, Grammar], source_specs: dict[str, dict], plan: dict,
                       distractors: float = 6, styles=STYLES, variants: dict[str, int] | None = None) -> Grammar:
    task_grammar: Grammar = {}
    for key, domain_grammar in grammars.items():
        grammar = variant_grammar(domain_grammar, (variants or {}).get(key, 0))
        plan_ops = {(s["path"], s["method"]) for s in plan["steps"] if s["service"] == key}
        service = copy.deepcopy(grammar)
        service.update(_spec_rules(grammar, source_specs[key], plan_ops, distractors))
        task_grammar.update(namespace(service, key))
    task_grammar.update(_composition_rules(plan, styles))
    specs = ",".join(f"{lit(key)}:<{key}.task-spec>" for key in grammars)
    task_grammar["<start>"] = ['{"specs":{' + specs + '},<composition>}']
    task_grammar = trim_grammar(task_grammar)
    if not is_valid_grammar(task_grammar, supported_opts={"prob"}):
        raise ValueError("Task grammar is not a valid FuzzingBook grammar")
    return task_grammar
