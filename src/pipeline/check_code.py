from __future__ import annotations

import ast
import re

from step3_tasks_and_plans import HTTP_METHODS, operation_index, resolve


def _render(node: ast.AST, constants: dict[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            value.value if isinstance(value, ast.Constant) else "{}" for value in node.values
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _render(node.left, constants), _render(node.right, constants)
        return None if left is None or right is None else left + right
    if isinstance(node, ast.Name):
        return constants.get(node.id, "{}")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
        rendered = _render(node.func.value, constants)
        return None if rendered is None else re.sub(r"\{[^{}]*\}", "{}", rendered)
    return None


def _leading(node: ast.AST) -> ast.AST | None:
    if isinstance(node, ast.JoinedStr) and node.values:
        first = node.values[0]
        return first.value if isinstance(first, ast.FormattedValue) else first
    if isinstance(node, ast.BinOp):
        return _leading(node.left)
    return node


def _path_pattern(path: str) -> re.Pattern:
    regex = "".join(
        r"(?:\{\}|[^/{}]+)" if re.fullmatch(r"\{[^{}]+\}", segment) else re.escape(segment)
        for segment in re.split(r"(\{[^{}]+\})", path)
    )
    return re.compile(regex + r"/?$")


_PREFIX = re.compile(r"(?:\{\}|https?://[^/{}]+)?(?:/[A-Za-z0-9._-]+)*")


def _match_paths(url: str, paths: list[str]) -> list[str]:
    url = url.split("?", 1)[0]
    matches = []
    for path in paths:
        match = _path_pattern(path).search(url)
        if match and _PREFIX.fullmatch(url[:match.start()]):
            matches.append(path)
    return sorted(matches, key=lambda p: (p.count("{"), -len(p)))


UNRESOLVED = "unresolved"


def _keys(node: ast.AST | None) -> set[str] | None:
    if isinstance(node, ast.Dict) and all(isinstance(k, ast.Constant) for k in node.keys):
        return {k.value for k in node.keys}
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
        return {k.arg for k in node.keywords if k.arg}
    return None


def _dict_assignments(tree: ast.AST) -> dict[str, list[tuple[int, set[str]]]]:
    assignments: dict[str, list[tuple[int, set[str]]]] = {}
    statements = sorted((n for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AnnAssign))), key=lambda n: n.lineno)
    for node in statements:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name) and _keys(node.value) is not None:
                assignments.setdefault(target.id, []).append((node.lineno, _keys(node.value)))
            elif (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                  and target.value.id in assignments and isinstance(target.slice, ast.Constant)):
                line, keys = assignments[target.value.id][-1]
                assignments[target.value.id].append((node.lineno, keys | {target.slice.value}))
    return assignments


def _argument_keys(node: ast.AST | None, line: int, assignments: dict) -> set[str] | str | None:
    if node is None:
        return None
    keys = _keys(node)
    if keys is not None:
        return keys
    if isinstance(node, ast.Name):
        earlier = [keys for assigned_line, keys in assignments.get(node.id, []) if assigned_line <= line]
        if earlier:
            return earlier[-1]
    return UNRESOLVED


def extract_calls(code: str) -> list[dict]:
    tree = ast.parse(code)
    constants = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
            constants[node.targets[0].id] = node.value.value
    assignments = _dict_assignments(tree)
    url_assignments: dict[str, list[tuple[int, ast.AST]]] = {}
    for node in sorted((n for n in ast.walk(tree) if isinstance(n, ast.Assign)), key=lambda n: n.lineno):
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and _render(node.value, constants) is not None:
            url_assignments.setdefault(node.targets[0].id, []).append((node.lineno, node.value))
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        method, url_node = None, None
        name = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id if isinstance(node.func, ast.Name) else ""
        positional = list(node.args)
        if name.lower() in HTTP_METHODS and positional:
            method, url_node = name.lower(), positional[0]
        else:
            for i, arg in enumerate(positional[:-1]):
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.lower() in HTTP_METHODS:
                    method, url_node = arg.value.lower(), positional[i + 1]
                    break
        if method is None:
            continue
        argument_node = url_node
        if isinstance(url_node, ast.Name):
            earlier = [value for line, value in url_assignments.get(url_node.id, []) if line < node.lineno]
            if earlier:
                url_node = earlier[-1]
        url = _render(url_node, constants)
        if url is None:
            continue
        if name.lower() in HTTP_METHODS and "/" not in url and not url.startswith(("{}", "http")):
            continue
        keywords = {k.arg: k.value for k in node.keywords if k.arg}
        hint_nodes = [node.func] + positional[:positional.index(argument_node)] + [_leading(url_node)]
        hints = {n.id.lower() for h in hint_nodes if h for n in ast.walk(h) if isinstance(n, ast.Name)}
        hints |= {n.attr.lower() for n in ast.walk(node.func) if isinstance(n, ast.Attribute)}
        hints |= {constants[h].lower() for h in list(hints) if h in constants}
        calls.append({
            "method": method, "url": url, "line": node.lineno, "col": node.col_offset, "hints": hints,
            "body_keys": _argument_keys(keywords.get("json"), node.lineno, assignments),
            "query_keys": _argument_keys(keywords.get("params"), node.lineno, assignments),
        })
    calls.sort(key=lambda c: (c["line"], c["col"]))
    return [c for c in calls if c["url"] not in {"{}", "{}{}"}]


def _attribute(call: dict, specs: dict[str, dict], routes: dict) -> tuple[str | None, str | None, list[str]]:
    candidates = []
    for key in specs:
        for path in _match_paths(call["url"], routes[key]["paths"]):
            if (call["method"], path) in routes[key]["ops"]:
                candidates.append((key, path))
                break
    if len(candidates) > 1:
        def hinted(key):
            hosts = {server.get("url", "").lower() for server in specs[key].get("servers", [])}
            return any(key in hint for hint in call["hints"]) or any(
                host and host in hint for hint in call["hints"] | {call["url"].lower()} for host in hosts)
        narrowed = [c for c in candidates if hinted(c[0])]
        if narrowed:
            candidates = narrowed
    warnings = []
    if len(candidates) > 1:
        warnings.append(f"line {call['line']}: call matches several services {[c[0] for c in candidates]}")
    if candidates:
        return candidates[0][0], candidates[0][1], warnings
    return None, None, warnings


def validate_composition(code: str, specs: dict, expected: list[dict] | None = None) -> dict:
    if "openapi" in specs:
        specs = {"api": specs}
    report = {"syntax_valid": True, "calls": [], "errors": [], "warnings": []}
    try:
        calls = extract_calls(code)
    except SyntaxError as error:
        report.update(syntax_valid=False, errors=[f"SyntaxError: {error}"])
        return _scores(report, expected)
    indexes = {key: operation_index(spec) for key, spec in specs.items()}
    routes = {key: {"ops": {(op["method"], op["path"]): op for op in index.values()},
                    "paths": sorted({op["path"] for op in index.values()})} for key, index in indexes.items()}
    for call in calls:
        service, path, warnings = _attribute(call, specs, routes)
        report["warnings"].extend(warnings)
        op = routes[service]["ops"][(call["method"], path)] if service else None
        report["calls"].append({"service": service, "method": call["method"].upper(), "url": call["url"],
                                "path": path, "operationId": op["operation_id"] if op else None})
        if op is None:
            report["errors"].append(f"line {call['line']}: {call['method'].upper()} {call['url']} matches no operation")
            continue
        spec = specs[service]
        body = op["body_schema"]
        if body is not None:
            properties = body.get("properties", {})
            if call["body_keys"] is None:
                report["errors"].append(f"line {call['line']}: {op['operation_id']} needs a JSON body")
            elif call["body_keys"] == UNRESOLVED:
                report["warnings"].append(f"line {call['line']}: body of {op['operation_id']} not checked statically")
            else:
                for field in sorted(set(body.get("required", [])) - call["body_keys"]):
                    report["errors"].append(f"line {call['line']}: {op['operation_id']} misses required body field '{field}'")
                for field in sorted(call["body_keys"] - set(properties)):
                    report["errors"].append(f"line {call['line']}: {op['operation_id']} sends unknown body field '{field}'")
                for field in sorted(call["body_keys"] & set(properties)):
                    if resolve(properties[field], spec).get("readOnly"):
                        report["errors"].append(f"line {call['line']}: {op['operation_id']} sends read-only field '{field}'")
        query = op["parameters"]["query"]
        if call["query_keys"] == UNRESOLVED:
            report["warnings"].append(f"line {call['line']}: query parameters of {op['operation_id']} not checked statically")
            continue
        sent = call["query_keys"] or set()
        for name, parameter in query.items():
            if parameter["required"] and name not in sent and f"{name}=" not in call["url"]:
                report["errors"].append(f"line {call['line']}: {op['operation_id']} misses required query parameter '{name}'")
        for name in sorted(sent - set(query)):
            report["errors"].append(f"line {call['line']}: {op['operation_id']} sends unknown query parameter '{name}'")
    return _scores(report, expected)


def _scores(report: dict, expected: list[dict] | None) -> dict:
    report["structurally_valid"] = report["syntax_valid"] and not report["errors"]
    if expected is not None:
        with_service = all("service" in e for e in expected)
        actual = [((c["service"],) if with_service else ()) + (c["method"], c["path"]) for c in report["calls"]]
        reference = [((e["service"],) if with_service else ()) + (e["method"].upper(), e["path"]) for e in expected]
        hits = len(set(actual) & set(reference))
        precision = hits / len(set(actual)) if actual else 0.0
        recall = hits / len(set(reference)) if reference else 1.0
        report["endpoint_precision"] = precision
        report["endpoint_recall"] = recall
        report["endpoint_f1"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report["exact_sequence"] = actual == reference
    return report
