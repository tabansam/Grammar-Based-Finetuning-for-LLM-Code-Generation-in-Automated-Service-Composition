from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from urllib.parse import unquote


HTTP_METHODS = {"get", "post", "put", "patch", "delete", "head", "options", "trace"}
MUTATING_METHODS = {"put", "patch", "delete"}


def _resolve(value: dict, spec: dict) -> dict:
    seen = set()
    while isinstance(value, dict) and "$ref" in value:
        reference = value["$ref"]
        if not reference.startswith("#/") or reference in seen:
            return {}
        seen.add(reference)
        target = spec
        try:
            for token in unquote(reference[2:]).split("/"):
                target = target[token.replace("~1", "/").replace("~0", "~")]
        except (KeyError, TypeError):
            return {}
        value = target
    return value if isinstance(value, dict) else {}


def _schema_facts(schema: dict, spec: dict, seen: frozenset[str] = frozenset()):
    reference = schema.get("$ref") if isinstance(schema, dict) else None
    if reference in seen:
        return set(), False
    if reference:
        seen = seen | {reference}
    schema = _resolve(schema, spec)
    fields = set(schema.get("properties", {}))
    has_array = schema.get("type") == "array" or "items" in schema
    children = list(schema.get("properties", {}).values())
    if "items" in schema:
        children.append(schema["items"])
    for keyword in ("allOf", "anyOf", "oneOf"):
        children.extend(schema.get(keyword, []))
    for child in children:
        child_fields, child_array = _schema_facts(child, spec, seen)
        fields.update(child_fields)
        has_array = has_array or child_array
    return fields, has_array


def _response_schemas(operation: dict, spec: dict):
    for status, response in operation.get("responses", {}).items():
        if not str(status).startswith("2"):
            continue
        response = _resolve(response, spec)
        for media in response.get("content", {}).values():
            if "schema" in media:
                yield media["schema"]


def _finding(code, path, method, message, suggestion, evidence, severity="warning"):
    return {
        "code": code,
        "severity": severity,
        "path": path,
        "method": method,
        "message": message,
        "suggestion": suggestion,
        "evidence": evidence,
    }


def _candidate_producers(collection: str, paths: dict, spec: dict):
    prefix = collection.rstrip("/") + "/"
    for candidate, item in paths.items():
        is_collection = candidate == collection
        suffix = candidate[len(prefix):]
        is_creation_action = candidate.startswith(prefix) and "/" not in suffix and "{" not in suffix
        if not (is_collection or is_creation_action):
            continue
        item = _resolve(item, spec)
        for method in ("get", "post") if is_collection else ("post",):
            if method in item:
                yield candidate, method, item[method]


def _identifier_findings(path: str, method: str, paths: dict, spec: dict):
    findings = []
    for match in re.finditer(r"\{([^{}]+)\}", path):
        parameter = match.group(1)
        collection = path[:match.start()].rstrip("/") or "/"
        candidates = []
        fields = set()
        for candidate, producer_method, operation in _candidate_producers(collection, paths, spec):
            candidates.append(f"{producer_method.upper()} {candidate}")
            for schema in _response_schemas(operation, spec):
                schema_fields, _ = _schema_facts(schema, spec)
                fields.update(schema_fields)
        normalized = {name.replace("_", "").lower() for name in fields}
        if parameter.replace("_", "").lower() not in normalized and "id" not in normalized:
            findings.append(_finding(
                "identifier_source_unverified", path, method,
                f"No matching response field found for path parameter '{parameter}'.",
                "Document an external identifier source or return the identifier from a related list/create operation.",
                {"parameter": parameter, "collection": collection, "candidate_operations": candidates},
            ))
    return findings


def _operation_findings(path: str, method: str, operation: dict, paths: dict, spec: dict):
    findings = _identifier_findings(path, method, paths, spec)
    if method == "post" and path.endswith("}"):
        findings.append(_finding(
            "create_on_item_path", path, method,
            "POST targets an item path, so clients must know the new identifier before creating it.",
            "Create the resource with POST on its collection path and return the new identifier.",
            {"collection": path.rsplit("/", 1)[0] or "/"},
        ))
    body = _resolve(operation.get("requestBody", {}), spec)
    if method in {"put", "patch"} and not body:
        findings.append(_finding(
            "update_without_body", path, method,
            "Update operation has no documented request body.",
            "Describe the update payload or explain how the update is supplied.", {},
        ))
    if method in {"get", "head"} and body:
        findings.append(_finding(
            "read_with_body", path, method,
            "Read operation uses a request body with limited interoperability.",
            "Prefer query parameters or explicitly document client support.", {},
        ))
    responses = operation.get("responses", {})
    if responses and not any(str(status).startswith("2") for status in responses):
        findings.append(_finding(
            "success_response_unverified", path, method,
            "No explicit successful response is documented.",
            "Document a successful status or explain success through the default response.",
            {"statuses": list(responses)},
        ))
    label = operation.get("operationId", "") + " " + operation.get("summary", "")
    is_list = label.lower().startswith("list") or "list" in re.findall(r"[a-z]+", label.lower())
    if method == "get" and is_list:
        schemas = list(_response_schemas(operation, spec))
        if not any(_schema_facts(schema, spec)[1] for schema in schemas):
            findings.append(_finding(
                "list_response_unverified", path, method,
                "Operation is described as a list, but no array is documented in its successful responses.",
                "Return an array or a pagination envelope containing an array, or clarify the operation description.",
                {"operationId": operation.get("operationId"), "summary": operation.get("summary")},
            ))
    return findings


def _lifecycle_findings(paths: dict, spec: dict):
    findings = []
    for path, item in paths.items():
        match = re.fullmatch(r"(.*)/\{[^{}]+\}", path)
        if not match:
            continue
        collection = match.group(1) or "/"
        mutating = MUTATING_METHODS & set(_resolve(item, spec))
        if not mutating or collection not in paths:
            continue
        if "post" not in _resolve(paths[collection], spec):
            findings.append(_finding(
                "collection_without_create", collection, "",
                "Items of this collection can be changed or deleted, but the collection offers no create operation.",
                "Add POST on the collection path that creates an item and returns its identifier.",
                {"item_path": path, "item_methods": sorted(mutating)},
            ))
    return findings


def check_api_consistency(spec: dict) -> dict:
    paths = spec.get("paths", {})
    findings = []
    operations_checked = 0
    for path, item in paths.items():
        item = _resolve(item, spec)
        for method, operation in item.items():
            if method not in HTTP_METHODS:
                continue
            operations_checked += 1
            findings.extend(_operation_findings(path, method, operation, paths, spec))
    findings.extend(_lifecycle_findings(paths, spec))
    return {
        "status": "findings" if findings else "no_findings",
        "operations_checked": operations_checked,
        "findings": findings,
        "limitations": [
            "Heuristics cannot prove domain correctness or runtime reachability.",
            "Identifier matching is based on related paths and field names, not data provenance or type compatibility.",
            "External references and identifiers supplied outside this service require manual review.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check existing OpenAPI files for consistency findings.")
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    for document_file in args.files:
        report = check_api_consistency(json.loads(document_file.read_text(encoding="utf-8")))
        print(f"{document_file.name}: {report['operations_checked']} operations, {len(report['findings'])} findings")
        for finding in report["findings"]:
            target = f"{finding['method'].upper()} {finding['path']}".strip()
            print(f"  [{finding['severity']}] {target}: {finding['message']}")
            print(f"    {finding['suggestion']}")


if __name__ == "__main__":
    main()
