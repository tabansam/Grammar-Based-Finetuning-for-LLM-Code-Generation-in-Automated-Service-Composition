from __future__ import annotations

import itertools
import json
import math
import re
from urllib.parse import unquote

from jsonschema import Draft202012Validator

from llm_client import structured_completion

HTTP_METHODS = ("get", "post", "put", "patch", "delete")

_VALUE = {"anyOf": [
    {"type": "string"}, {"type": "number"}, {"type": "boolean"},
    {"type": "array", "items": {"type": "string"}}, {"type": "null"},
]}
MAX_INPUTS = 6
PAGING_PARAMETERS = {"limit", "offset", "page", "pagesize", "page_size", "cursor"}
MAX_TASK_LENGTH = 450

def tasks_schema(services: list[str]) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["tasks"],
        "properties": {"tasks": {"type": "array", "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["task", "inputs", "steps"],
            "properties": {
                "task": {"type": "string"},
                "inputs": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["name", "description", "value"],
                    "properties": {
                        "name": {"type": "string", "description": "snake_case"},
                        "description": {"type": "string"},
                        "value": _VALUE,
                    },
                }},
                "steps": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["service", "operation_id", "purpose", "arguments"],
                    "properties": {
                        "service": {"type": "string", "enum": services},
                        "operation_id": {"type": "string"},
                        "purpose": {"type": "string"},
                        "arguments": {"type": "array", "items": {
                            "type": "object", "additionalProperties": False,
                            "required": ["location", "name", "source", "input_name", "step_index",
                                         "response_path", "literal"],
                            "properties": {
                                "location": {"type": "string", "enum": ["path", "query", "body"]},
                                "name": {"type": "string"},
                                "source": {"type": "string", "enum": ["input", "step", "literal"]},
                                "input_name": {"type": "string"},
                                "step_index": {"type": "integer", "description": "0-based earlier step, -1 if unused"},
                                "response_path": {"type": "string", "description": "e.g. id, items[0].id, [0].id"},
                                "literal": _VALUE,
                            },
                        }},
                    },
                }},
            },
        }}},
    }


REVIEW_CRITERIA = {
    "sensible": "the task is a realistic request a real user or business process would make",
    "achieves_goal": "the plan achieves exactly what the task asks for, nothing less",
    "minimal": "the plan contains no call and sets no value the task does not need",
    "values_correct": "every value goes into the field that means the same thing in the task, and "
                      "picking a list element is justified by the wording or by filters",
}

REVIEW_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verdicts"],
    "properties": {"verdicts": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["index", *REVIEW_CRITERIA, "issues"],
        "properties": {
            "index": {"type": "integer"},
            **{name: {"type": "boolean", "description": text} for name, text in REVIEW_CRITERIA.items()},
            "issues": {"type": "array", "items": {"type": "string"}},
        },
    }}},
}


def solver_schema(services: list[str]) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["solutions"],
        "properties": {"solutions": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["index", "steps"],
            "properties": {
                "index": {"type": "integer"},
                "steps": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["service", "operation_id"],
                    "properties": {"service": {"type": "string", "enum": services},
                                   "operation_id": {"type": "string"}},
                }},
            },
        }}},
    }


def resolve(value, spec: dict):
    seen = set()
    while isinstance(value, dict) and "$ref" in value:
        reference = value["$ref"]
        if reference in seen or not reference.startswith("#/"):
            return {}
        seen.add(reference)
        target = spec
        for token in unquote(reference[2:]).split("/"):
            target = target.get(token.replace("~1", "/").replace("~0", "~"), {}) if isinstance(target, dict) else {}
        value = target
    return value


def _ref_name(schema: dict) -> str:
    return schema.get("$ref", "").rsplit("/", 1)[-1] if isinstance(schema, dict) else ""


def operation_index(spec: dict) -> dict[str, dict]:
    index = {}
    for path, item in spec.get("paths", {}).items():
        for method in HTTP_METHODS:
            operation = item.get(method)
            if not operation:
                continue
            parameters = {"path": {}, "query": {}}
            for parameter in operation.get("parameters", []):
                parameter = resolve(parameter, spec)
                if parameter.get("in") in parameters:
                    parameters[parameter["in"]][parameter["name"]] = {
                        "required": bool(parameter.get("required")), "schema": parameter.get("schema", {}),
                    }
            body_schema, body_name = None, ""
            content = resolve(operation.get("requestBody", {}), spec).get("content", {})
            if "application/json" in content:
                raw = content["application/json"].get("schema", {})
                body_name, body_schema = _ref_name(raw), resolve(raw, spec)
            status, response_schema, response_name = None, None, ""
            for code, response in operation.get("responses", {}).items():
                if str(code).startswith("2"):
                    status = int(code)
                    media = resolve(response, spec).get("content", {}).get("application/json")
                    if media and "schema" in media:
                        response_name = _ref_name(media["schema"])
                        response_schema = media["schema"]
                    break
            index[operation["operationId"]] = {
                "operation_id": operation["operationId"], "method": method, "path": path,
                "summary": operation.get("summary", ""), "parameters": parameters,
                "body_schema": body_schema, "body_name": body_name,
                "status": status, "response_schema": response_schema, "response_name": response_name,
            }
    return index


def _type_label(schema: dict, spec: dict) -> str:
    name = _ref_name(schema)
    schema = resolve(schema, spec)
    if name:
        return name
    if schema.get("type") == "array":
        return f"[{_type_label(schema.get('items', {}), spec)}]"
    label = schema.get("type", "object")
    if isinstance(label, list):
        label = "|".join(label)
    if "enum" in schema:
        label = "enum(" + "|".join(map(str, schema["enum"])) + ")"
    elif schema.get("format"):
        label += f":{schema['format']}"
    if schema.get("pattern"):
        label += f" pattern {schema['pattern']}"
    return label


def describe_specs(specs: dict[str, dict]) -> str:
    return "\n\n".join(
        f"SERVICE {key}: {spec['info']['title']} - {spec['info'].get('description', '')}\n{describe_spec(spec)}"
        for key, spec in specs.items())


def describe_spec(spec: dict) -> str:
    lines = ["OPERATIONS:"]
    for op in operation_index(spec).values():
        parts = [f"{op['operation_id']}: {op['method'].upper()} {op['path']} - {op['summary']}"]
        for location in ("path", "query"):
            if op["parameters"][location]:
                parts.append(f"{location}: " + ", ".join(
                    f"{n}{'*' if p['required'] else ''} ({_type_label(p['schema'], spec)})"
                    for n, p in op["parameters"][location].items()))
        if op["body_schema"] is not None:
            parts.append(f"body: {op['body_name'] or 'object'}")
        parts.append(f"returns {op['status']}: " + (_type_label(op["response_schema"], spec) if op["response_schema"] else "no content"))
        lines.append("- " + " | ".join(parts))
    lines.append("SCHEMAS (* = required, ro = read-only):")
    for name, schema in spec.get("components", {}).get("schemas", {}).items():
        properties = schema.get("properties", {})
        required = set(schema.get("required", []))
        fields = ", ".join(
            f"{field}{'*' if field in required else ''}{' ro' if resolve(value, spec).get('readOnly') else ''} "
            f"({_type_label(value, spec)})" for field, value in properties.items())
        lines.append(f"- {name}: {{{fields}}}")
    return "\n".join(lines)


def parse_response_path(path: str) -> list:
    tokens = []
    for part in re.findall(r"\[(\d+)\]|([A-Za-z_][A-Za-z0-9_]*)", path):
        tokens.append(int(part[0]) if part[0] else part[1])
    if "".join(f"[{t}]" if isinstance(t, int) else f".{t}" for t in tokens).lstrip(".") != path.replace(" ", "").lstrip("."):
        raise ValueError(f"Malformed response path '{path}'")
    return tokens


def schema_at(schema: dict, tokens: list, spec: dict) -> dict:
    for token in tokens:
        schema = resolve(schema, spec)
        if isinstance(token, int):
            if schema.get("type") != "array":
                raise ValueError(f"index [{token}] applied to a non-array")
            schema = schema.get("items", {})
        else:
            properties = schema.get("properties", {})
            if token not in properties:
                raise ValueError(f"field '{token}' does not exist")
            schema = properties[token]
    return resolve(schema, spec)


def _types(schema: dict) -> set:
    kind = schema.get("type")
    kinds = set(kind) if isinstance(kind, list) else {kind} if kind else set()
    return kinds | ({"number"} if "integer" in kinds else set())


def _check_value(value, schema: dict, spec: dict, label: str, errors: list) -> None:
    schema = dict(resolve(schema, spec))
    schema.pop("readOnly", None)
    for error in Draft202012Validator(schema).iter_errors(value):
        errors.append(f"{label}: value {json.dumps(value)} is invalid ({error.message})")
        break


def _echoed_identifier(position: int, step: dict | None, steps: list) -> str:
    if not step or step["method"] != "get" or not step["path"].endswith("}"):
        return ""
    uses = [binding["path"] for later in steps[position + 1:] if later
            for bindings in later["arguments"].values() for binding in bindings.values()
            if binding["source"] == "step" and binding["step"] == position]
    if not uses or any(path != ["id"] for path in uses):
        return ""
    last_parameter = step["path"].rsplit("{", 1)[1][:-1]
    binding = step["arguments"]["path"].get(last_parameter, {})
    if binding.get("source") == "input":
        return f"input {binding['input']}"
    if binding.get("source") == "literal":
        return f"constant {binding['value']!r}"
    return ""


def validate_plan(task: dict, specs: dict[str, dict],
                  required_services: list[str] | None = None) -> tuple[dict | None, list[str]]:
    indexes = {key: operation_index(spec) for key, spec in specs.items()}
    errors: list[str] = []
    inputs = {}
    for entry in task["inputs"]:
        inputs[entry["name"]] = {"value": entry["value"], "description": entry["description"]}
        if entry["value"] is None:
            errors.append(f"input {entry['name']}: value is missing")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", entry["name"]):
            errors.append(f"input {entry['name']}: name must be snake_case")
    if len(inputs) > MAX_INPUTS:
        errors.append(f"{len(inputs)} inputs; a realistic request states at most {MAX_INPUTS} values")
    if len(task["task"]) > MAX_TASK_LENGTH:
        errors.append(f"task text has {len(task['task'])} characters; keep it under {MAX_TASK_LENGTH}")
    text = task["task"].lower()
    for name, entry in inputs.items():
        value = entry["value"]
        if isinstance(value, (str, int, float)) and not isinstance(value, bool) and str(value).lower() not in text:
            errors.append(f"input {name}: value {value!r} is not stated verbatim in the task text")

    def lookup(step):
        return indexes.get(step["service"], {}).get(step["operation_id"])

    steps, used_inputs, consumed = [], set(), set()
    if not 2 <= len(task["steps"]) <= 6:
        errors.append("a composition needs 2-6 steps")
    for position, step in enumerate(task["steps"]):
        op = lookup(step)
        label = f"step {position} ({step['service']}.{step['operation_id']})"
        if op is None:
            errors.append(f"{label}: operation does not exist in service '{step['service']}'")
            steps.append(None)
            continue
        spec = specs[step["service"]]
        body_schema = op["body_schema"] or {}
        body_properties = body_schema.get("properties", {})
        bound = {"path": {}, "query": {}, "body": {}}
        for argument in step["arguments"]:
            location, name = argument["location"], argument["name"]
            target = (op["parameters"][location].get(name, {}).get("schema") if location != "body"
                      else body_properties.get(name))
            if target is None:
                errors.append(f"{label}: unknown {location} argument '{name}'")
                continue
            if name in bound[location]:
                errors.append(f"{label}: argument '{name}' bound twice")
            if location == "query" and name.lower() in PAGING_PARAMETERS:
                errors.append(f"{label}: paging parameter '{name}' must not be part of a task")
            if location == "body" and resolve(target, spec).get("readOnly"):
                errors.append(f"{label}: body field '{name}' is read-only")
            source = argument["source"]
            if source == "input":
                if argument["input_name"] not in inputs:
                    errors.append(f"{label}: unknown input '{argument['input_name']}'")
                    continue
                used_inputs.add(argument["input_name"])
                _check_value(inputs[argument["input_name"]]["value"], target, spec, f"{label} {name}", errors)
                binding = {"source": "input", "input": argument["input_name"]}
            elif source == "literal":
                value = argument["literal"]
                _check_value(value, target, spec, f"{label} {name}", errors)
                free = isinstance(value, (str, int, float)) and not isinstance(value, bool) and "enum" not in resolve(target, spec)
                if free and str(value).lower() not in text:
                    errors.append(f"{label}: literal {value!r} for '{name}' is not stated in the task text")
                binding = {"source": "literal", "value": value}
            else:
                source_index = argument["step_index"]
                if not 0 <= source_index < position:
                    errors.append(f"{label}: '{name}' must come from an earlier step")
                    continue
                source_step = task["steps"][source_index]
                source_op = lookup(source_step)
                if not source_op or not source_op["response_schema"]:
                    errors.append(f"{label}: step {source_index} returns no content")
                    continue
                try:
                    tokens = parse_response_path(argument["response_path"])
                    leaf = schema_at(source_op["response_schema"], tokens, specs[source_step["service"]])
                except ValueError as error:
                    errors.append(f"{label}: response path '{argument['response_path']}' of step {source_index}: {error}")
                    continue
                target_types, leaf_types = _types(resolve(target, spec)), _types(leaf)
                if target_types and leaf_types and not (target_types & leaf_types):
                    errors.append(f"{label}: '{name}' expects {sorted(target_types)} but step {source_index} "
                                  f"'{argument['response_path']}' is {sorted(leaf_types)}")
                target_schema = resolve(target, spec)
                for keyword in ("pattern", "format", "enum"):
                    wanted, found = target_schema.get(keyword), leaf.get(keyword)
                    if wanted is None:
                        continue
                    fits = (found is not None and set(found) <= set(wanted)) if keyword == "enum" else found == wanted
                    if not fits:
                        errors.append(f"{label}: '{name}' requires {keyword} {wanted!r} but step {source_index} "
                                      f"'{argument['response_path']}' has {keyword} {found if found is not None else 'none'!r}")
                consumed.add(source_index)
                binding = {"source": "step", "step": source_index, "path": tokens}
            bound[location][name] = binding
        for name in op["parameters"]["path"]:
            if name not in bound["path"]:
                errors.append(f"{label}: path parameter '{name}' is not bound")
        for name, parameter in op["parameters"]["query"].items():
            if parameter["required"] and name not in bound["query"]:
                errors.append(f"{label}: required query parameter '{name}' is not bound")
        for name in body_schema.get("required", []):
            if name not in bound["body"]:
                errors.append(f"{label}: required body field '{name}' is not bound")
        steps.append({
            "service": step["service"], "operation_id": op["operation_id"], "method": op["method"],
            "path": op["path"], "purpose": step["purpose"], "arguments": bound, "status": op["status"],
            "returns_content": op["response_schema"] is not None,
            "has_body": op["body_schema"] is not None,
        })
    for position, step in enumerate(steps[:-1]):
        if step and step["method"] == "get" and position not in consumed:
            errors.append(f"step {position} ({step['operation_id']}): read whose result is never used")
    for position, step in enumerate(steps):
        echoed = _echoed_identifier(position, step, steps)
        if echoed:
            errors.append(f"step {position} ({step['operation_id']}): only its 'id' is used later, but that "
                          f"identifier is already known as {echoed}; use it directly and drop this read")
    if steps and not consumed:
        errors.append("no step uses the result of an earlier step; this is not a composition")
    for name in set(inputs) - used_inputs:
        errors.append(f"input {name} is never used")
    missing_services = set(required_services or []) - {s["service"] for s in steps if s}
    if missing_services:
        errors.append(f"the task must combine the services {sorted(required_services)}; "
                      f"{sorted(missing_services)} not used")
    if errors:
        return None, errors
    return {
        "task": task["task"],
        "inputs": {name: entry["value"] for name, entry in inputs.items()},
        "input_descriptions": {name: entry["description"] for name, entry in inputs.items()},
        "services": sorted({step["service"] for step in steps}),
        "steps": steps,
    }, []


_SYSTEM = """You write realistic service-composition tasks for REST APIs and solve them.
A task is what a real user or business process would ask for in natural language.
The solution is a minimal sequence of API calls that achieves exactly that task."""

_RULES = f"""- Tasks are goal-oriented requests of a real user or business process, e.g. "Find
  the open incidents of team X and escalate the most urgent one", "Charge the
  order total of order Y and book a parcel pickup for it". They are NOT
  form-filling exercises: state at most {MAX_INPUTS} concrete values and keep the
  text under {MAX_TASK_LENGTH} characters. Bind only required body fields plus
  optional fields that are essential for the goal.
- Each task needs 2-5 calls and at least one call must use a value returned by an
  earlier call (identifier lookups via list filters, create-then-use, state
  transitions via action endpoints, read-modify-write, handing data to another
  service). If a step picks an element of a list (e.g. items[0]), the task must
  say so ("the first ...", "any ...") or the filters must make it unique.
- The task text is natural English. It must not mention operationIds, HTTP
  methods, URLs or service keys. It must contain every input value verbatim
  (identifiers, names, dates, enum values, amounts) exactly as given in `value`.
- inputs: values the caller provides (snake_case names), valid for their schema
  (respect id patterns/formats, enums, types). Every input must be used.
- steps: `service` key and exact operationId of that service, in execution order.
  Bind every path parameter, every required query parameter and every required
  body field. Never bind read-only fields or paging parameters (limit, offset,
  page, page size, cursor).
- argument.source: 'input' (input_name), 'step' (step_index of an earlier step and
  response_path into its response, e.g. 'id', 'items[0].id' for page envelopes,
  '[0].id' for plain arrays) or 'literal' (literal; any value that is not an enum
  or boolean constant must also appear in the task text). Fill unused binding
  fields with '', -1 or null.
- Do not include calls that are not needed. A read is only useful if its result
  is used later or it is the final step that answers the user.
"""


TASK_KINDS = {
    "lookup": ("refers to at least one existing entity only by a human-readable attribute such as its name, "
               "title, email or code, never by its identifier. The first call looks the entity up with a list "
               "operation filtered by that attribute (query parameter), and a later call uses the identifier "
               "from that response"),
    "abstract": ("states no concrete values: no identifiers, names, amounts, dates or free text. It selects data "
                 "only by category or status (enum values) and by position (e.g. 'the most recent', 'the first'), "
                 "e.g. 'Escalate the first open incident to the on-call team'. Its plan has no inputs"),
}


def task_kinds(count: int, lookup_share: float = 0.0, abstract_share: float = 0.0) -> list[str]:
    lookup = min(count, round(count * lookup_share))
    abstract = min(count - lookup, round(count * abstract_share))
    return ["lookup"] * lookup + ["abstract"] * abstract + ["standard"] * (count - lookup - abstract)


def check_kind(plan: dict, kind: str) -> list[str]:
    steps = plan["steps"]
    if kind == "lookup":
        first = steps[0]
        filtered = [name for name, arg in first["arguments"]["query"].items() if arg.get("source") in ("input", "literal")]
        if first["method"] != "get" or first["path"].rstrip("/").endswith("}") or not filtered:
            return ["lookup task: the first call must be a filtered list operation (GET on a collection with a query filter)"]
        if not any(arg.get("source") == "step" and arg.get("step", arg.get("step_index")) == 0
                   for step in steps[1:] for part in step["arguments"].values() for arg in part.values()):
            return ["lookup task: a later call must use a value returned by the first (lookup) call"]
    if kind == "abstract":
        if plan["inputs"]:
            return ["abstract task: the plan must not have inputs"]
        literals = [arg.get("value") for step in steps for part in step["arguments"].values()
                    for arg in part.values() if arg.get("source") == "literal"]
        if any(isinstance(v, str) and re.search(r"\d", v) or isinstance(v, (int, float)) and not isinstance(v, bool)
               for v in literals):
            return ["abstract task: literals must not be concrete values (numbers, dates, identifiers)"]
    return []


def service_assignments(services: list[str], count: int, cross_share: float = 0.5) -> list[list[str]]:
    if len(services) < 2 or cross_share <= 0:
        return [[] for _ in range(count)]
    combinations = [list(pair) for pair in itertools.combinations(services, 2)]
    if len(services) >= 3:
        combinations.insert(0, list(services))
    cross = min(count, math.ceil(count * cross_share))
    return [combinations[i % len(combinations)] if i < cross else [] for i in range(count)]


def _tasks_prompt(specs: dict[str, dict], assignments: list[list[str]], context: str,
                  kinds: list[str] | None = None) -> str:
    def slot(services: list[str]) -> str:
        if not services:
            return "any service(s)"
        if len(services) > 2:
            return (f"must use all services {', '.join(services)} (at least {len(services)} calls), handing "
                    "data from each service to the next")
        return f"must use the services {' and '.join(services)} and hand data from one to the other"
    kinds = kinds or ["standard"] * len(assignments)
    slots = "\n".join(f"- task {i + 1}: {slot(a)}" + (f"; the task {TASK_KINDS[k]}" if k in TASK_KINDS else "")
                      for i, (a, k) in enumerate(zip(assignments, kinds)))
    cross = ""
    if any(assignments):
        cross = ("- In cross-service tasks hand over values that only a response provides: identifiers of "
                 "resources created or looked up in this task, computed totals and amounts, statuses, dates "
                 "or addresses (e.g. create an order, then charge its total and store the new order id as "
                 "external reference). Never read a resource just to pass on an identifier that the task "
                 "already states.\n")
    return f"""{context}{describe_specs(specs)}

Write {len(assignments)} diverse tasks and their solution plans, in this order:
{slots}
{cross}{_RULES}"""


def _repair_prompt(specs: dict[str, dict], task: dict, errors: list[str], kind: str = "standard") -> str:
    requirement = f"\nThe task {TASK_KINDS[kind]}.\n" if kind in TASK_KINDS else ""
    return f"""{describe_specs(specs)}
{requirement}
This task and plan failed automatic validation:
{json.dumps(task, ensure_ascii=False)}

Errors:
{chr(10).join('- ' + e for e in errors)}

Return exactly one corrected task (you may adjust the text, inputs and steps) that
fixes all errors and follows these rules:
{_RULES}"""


def _plan_summary(plan: dict) -> dict:
    def binding(b):
        if b["source"] == "input":
            return f"input {b['input']} = {json.dumps(plan['inputs'][b['input']])}"
        if b["source"] == "literal":
            return f"constant {json.dumps(b['value'])}"
        return f"step {b['step']} response " + "".join(f"[{t}]" if isinstance(t, int) else f".{t}" for t in b["path"])
    return {"task": plan["task"], "steps": [
        {"step": i, "call": f"{s['service']}: {s['method'].upper()} {s['path']} ({s['operation_id']})",
         "purpose": s["purpose"],
         "arguments": {f"{loc}.{name}": binding(b) for loc, args in s["arguments"].items() for name, b in args.items()}}
        for i, s in enumerate(plan["steps"])]}


def review_plans(specs: dict[str, dict], plans: list[dict], client=None) -> list[list[str]]:
    if not plans:
        return []
    criteria = "\n".join(f"- {name}: {text}" for name, text in REVIEW_CRITERIA.items())
    prompt = f"""{describe_specs(specs)}

Review these service compositions. Each plan is already known to be executable
against the APIs. Rate each criterion true or false; use false only for a clear
defect and explain every false criterion in issues.
{criteria}

PLANS:
{json.dumps([dict(index=i, **_plan_summary(p)) for i, p in enumerate(plans)], ensure_ascii=False, indent=1)}
"""
    verdicts = structured_completion(
        "You are a strict reviewer of REST service compositions.", prompt, REVIEW_SCHEMA, "review", client=client)
    by_index = {v["index"]: v for v in verdicts["verdicts"]}
    results = []
    for i in range(len(plans)):
        verdict = by_index.get(i)
        if verdict is None:
            results.append(["no verdict returned"])
            continue
        failed = [name for name in REVIEW_CRITERIA if not verdict[name]]
        results.append([f"{name} failed" for name in failed] + (verdict["issues"] if failed else []))
    return results


def solve_independently(specs: dict[str, dict], tasks: list[str], client=None) -> list[list[tuple[str, str]]]:
    if not tasks:
        return []
    prompt = f"""{describe_specs(specs)}

Solve each task with the minimal sequence of API calls of the services above.
Return, per task index, the calls in execution order (service key and operationId).

TASKS:
{json.dumps([{"index": i, "task": t} for i, t in enumerate(tasks)], ensure_ascii=False, indent=1)}
"""
    answer = structured_completion(
        "You are an expert in composing REST services.", prompt, solver_schema(sorted(specs)), "solver", client=client)
    by_index = {s["index"]: [(step["service"], step["operation_id"]) for step in s["steps"]] for s in answer["solutions"]}
    return [by_index.get(i, []) for i in range(len(tasks))]


def generate_tasks(specs: dict[str, dict], count: int = 3, client=None, judge: bool = True,
                   context: str = "", log=print, cross_share: float = 0.5, lookup_share: float = 0.0,
                   abstract_share: float = 0.0) -> tuple[list[dict], dict]:
    schema = tasks_schema(sorted(specs))
    assignments = service_assignments(sorted(specs), count, cross_share)
    kinds = task_kinds(count, lookup_share, abstract_share)
    proposals = structured_completion(
        _SYSTEM, _tasks_prompt(specs, assignments, context, kinds), schema, "tasks", client=client)["tasks"]
    report = {"proposed": len(proposals), "repaired": 0, "accepted": 0, "rejected": []}

    def reject(stage: str, task: str, reasons: list[str]) -> None:
        log(f"  [{stage}] rejected: {task[:80]} -> {reasons[:2]}")
        report["rejected"].append({"stage": stage, "task": task, "reasons": reasons})

    candidates, sequences = [], set()
    for slot, proposal in enumerate(proposals):
        required = assignments[slot] if slot < len(assignments) else []
        kind = kinds[slot] if slot < len(kinds) else "standard"
        plan, errors = validate_plan(proposal, specs, required)
        errors = errors or check_kind(plan, kind)
        if errors:
            corrected = structured_completion(
                _SYSTEM, _repair_prompt(specs, proposal, errors, kind), schema, "tasks", client=client)["tasks"]
            plan, errors = validate_plan(corrected[0], specs, required) if corrected else (None, ["no task returned"])
            errors = errors or check_kind(plan, kind)
            if errors:
                reject("2_feasibility", proposal["task"], errors)
                continue
            report["repaired"] += 1
        sequence = tuple((step["service"], step["operation_id"]) for step in plan["steps"])
        if sequence in sequences:
            reject("3_duplicate", plan["task"], ["same call sequence as an accepted task"])
            continue
        sequences.add(sequence)
        plan["kind"] = kind
        candidates.append(plan)

    if judge and candidates:
        reviewed = []
        for plan, problems in zip(candidates, review_plans(specs, candidates, client=client)):
            if problems:
                reject("4_sense", plan["task"], problems)
            else:
                reviewed.append(plan)
        candidates = []
        for plan, solution in zip(reviewed, solve_independently(specs, [p["task"] for p in reviewed], client=client)):
            expected = sorted((step["service"], step["operation_id"]) for step in plan["steps"])
            if sorted(solution) != expected:
                reject("5_unambiguity", plan["task"],
                       [f"independent solution {solution} differs from plan {expected}"])
            else:
                candidates.append(plan)
    report["accepted"] = len(candidates)
    return candidates, report
