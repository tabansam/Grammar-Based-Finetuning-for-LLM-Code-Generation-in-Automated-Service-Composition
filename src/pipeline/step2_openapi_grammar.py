from __future__ import annotations

import copy
import itertools
import json
import random
import re
from typing import Dict, List

from fuzzingbook.GrammarFuzzer import GrammarFuzzer
from fuzzingbook.ProbabilisticGrammarFuzzer import ProbabilisticGrammarFuzzer
from fuzzingbook.Grammars import is_valid_grammar, opts, trim_grammar

from step1_domain_models import _camel, ancestors, id_param

Grammar = Dict[str, List[str]]

PATHS_RULE = "<paths>"
DEFAULT_VARIANTS = 4
DEFAULT_TARGET_PATHS = 12
SERVER_POOL_SIZE = 5
MAX_SERVERS_PER_API = 3
NONTERMINAL_PATTERN = r"<[^<> ]+>"

URL_GRAMMAR = {
    "<start>": ["<url>"],
    "<url>": ["https://<environment>.<slug>.<tld><base-path>"],
    "<environment>": ["api", "api", "sandbox", "staging-api", "api.eu", "api.us"],
    "<slug>": ["service"],
    "<tld>": ["example.com", "example.net", "example.org"],
    "<base-path>": ["/v1", "/v2", "/api/v1", ""],
}
STYLE_OPTIONS = {
    "case": ["camel", "snake"],
    "envelope": ["items", "data", "results"],
    "paging": ["offset", "page"],
}
DEFAULT_STYLE = {"case": "camel", "envelope": "items", "paging": "offset"}


def choose_style(rng: random.Random | None = None) -> dict:
    source = rng or random
    return {option: source.choice(values) for option, values in STYLE_OPTIONS.items()}


def cased(name: str, case: str) -> str:
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower() if case == "snake" else name


def apply_style(model: dict, style: dict) -> dict:
    model = copy.deepcopy(model)
    case = style["case"]
    for resource in model["resources"]:
        resource["id_param"] = cased(_camel(resource["name"]) + "Id", case)
        for field in resource["fields"]:
            field["name"] = cased(field["name"], case)
        resource["filters"] = [cased(name, case) for name in resource["filters"]]
    for action in model["actions"]:
        for field in action["request_fields"]:
            field["name"] = cased(field["name"], case)
    return model


def rename_resources(model: dict, renames: dict[str, dict]) -> dict:
    model = copy.deepcopy(model)
    mapping = {old: alias["name"] for old, alias in renames.items()}
    for resource in model["resources"]:
        if resource["name"] in renames:
            resource["plural"] = renames[resource["name"]]["plural"]
            resource["name"] = mapping[resource["name"]]
        resource["parent"] = mapping.get(resource["parent"], resource["parent"])
        for field in resource["fields"]:
            field["references"] = mapping.get(field["references"], field["references"])
    for action in model["actions"]:
        action["resource"] = mapping.get(action["resource"], action["resource"])
        action["response"] = mapping.get(action["response"], action["response"])
        for field in action["request_fields"]:
            field["references"] = mapping.get(field["references"], field["references"])
    return model


def variant_settings(model: dict, count: int, rng: random.Random) -> list[tuple[dict, dict]]:
    settings = []
    for k in range(count):
        if k == 0:
            settings.append(({**DEFAULT_STYLE, **model.get("style", {})}, {}))
            continue
        renames = {r["name"]: rng.choice(r["aliases"]) for r in model["resources"]
                   if r.get("aliases") and rng.random() < 0.5}
        settings.append((choose_style(rng), renames))
    return settings


def namespace(grammar: Grammar, key: str) -> Grammar:
    def rename(text: str) -> str:
        return re.sub(NONTERMINAL_PATTERN, lambda m: f"<{key}.{m.group(0)[1:]}", text)
    return {rename(rule): [(rename(a[0]), a[1]) if isinstance(a, tuple) else rename(a) for a in alternatives]
            for rule, alternatives in grammar.items()}


def parent_path(path: str, available) -> str | None:
    segments = path.strip("/").split("/")
    for depth in range(len(segments) - 1, 0, -1):
        candidate = "/" + "/".join(segments[:depth])
        if candidate in available:
            return candidate
    return None


def inclusion_probability(paths, parent_of, required, target: float) -> float:
    depths = []
    for path in paths:
        if path in required:
            continue
        depth, current = 0, path
        while current is not None:
            depth += current not in required
            current = parent_of(current)
        depths.append(depth)
    if not depths or target >= len(depths):
        return 0.95
    low, high = 0.0, 1.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if sum(middle ** d for d in depths) < target else (low, middle)
    return min(0.95, max(0.01, low))


def grammar_to_json(grammar: Grammar) -> dict:
    return {rule: [list(a) if isinstance(a, tuple) else a for a in alternatives] for rule, alternatives in grammar.items()}


def grammar_from_json(data: dict) -> Grammar:
    return {rule: [tuple(a) if isinstance(a, list) else a for a in alternatives] for rule, alternatives in data.items()}


_ENVIRONMENT_LABELS = {
    "api": "Production", "sandbox": "Sandbox for integration tests",
    "staging-api": "Staging", "api.eu": "Production (EU region)", "api.us": "Production (US region)",
}


def lit(value) -> str:
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")


def text_alternatives(texts) -> List[str]:
    return [lit(text)[1:-1] for text in dict.fromkeys(texts) if text]


def obj(*pairs) -> str:
    return "{" + ",".join(f"{lit(key)}:{value}" for key, value in pairs if value is not None) + "}"


def human(name: str) -> str:
    return re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).lower()


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def _pascal_plural(resource: dict) -> str:
    return "".join(part.capitalize() for part in resource["plural"].split("-"))


def id_schema(resource: dict) -> dict:
    if resource["id_format"] == "integer":
        return {"type": "integer", "format": "int64", "minimum": 1}
    if resource["id_format"] == "prefixed":
        return {"type": "string", "pattern": f"^{resource['id_prefix']}-[0-9]{{4,10}}$"}
    return {"type": "string", "format": "uuid"}


def id_example(resource: dict, offset: int = 0):
    seed = sum(map(ord, resource["name"])) + offset
    if resource["id_format"] == "integer":
        return 1000 + seed % 9000
    if resource["id_format"] == "prefixed":
        return f"{resource['id_prefix']}-{20000 + seed % 80000}"
    digits = f"{seed * 7919:012x}"[-12:]
    return f"3f6c2a1e-{digits[:4]}-4b7d-9a1c-{digits}"


def _example(field: dict, by_name: dict):
    raw, kind = field["example"], field["type"]
    try:
        if kind == "reference":
            return id_example(by_name[field["references"]])
        if kind == "integer":
            return int(float(raw))
        if kind == "number":
            return float(raw)
        if kind == "boolean":
            return {"true": True, "false": False}[raw.lower()]
        if kind == "enum":
            return raw if raw in field["enum_values"] else field["enum_values"][0]
        if kind == "string-array":
            return [part.strip() for part in raw.split(",") if part.strip()] or None
        if kind == "date" and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
            return None
        if kind == "date-time" and not re.fullmatch(r"\d{4}-\d{2}-\d{2}T[\d:.]+(Z|[+-]\d{2}:\d{2})", raw):
            return None
        return raw or None
    except (ValueError, KeyError):
        return None


def field_schema(field: dict, by_name: dict, examples: bool = True, read_only: bool = True) -> dict:
    kind = field["type"]
    schema = {
        "string": {"type": "string"},
        "integer": {"type": "integer"},
        "number": {"type": "number"},
        "boolean": {"type": "boolean"},
        "date": {"type": "string", "format": "date"},
        "date-time": {"type": "string", "format": "date-time"},
        "email": {"type": "string", "format": "email"},
        "uri": {"type": "string", "format": "uri"},
        "enum": {"type": "string", "enum": field["enum_values"]},
        "string-array": {"type": "array", "items": {"type": "string"}},
    }.get(kind)
    if kind == "reference":
        schema = id_schema(by_name[field["references"]])
    schema = dict(schema, description=field["description"])
    if read_only and field["read_only"]:
        schema["readOnly"] = True
    example = _example(field, by_name) if examples else None
    if example is not None:
        schema["examples"] = [example]
    return schema


def resource_schema(resource: dict, by_name: dict, timestamps: bool, examples: bool, case: str = "camel") -> dict:
    properties = {"id": dict(id_schema(resource), readOnly=True, description=f"Unique identifier of the {human(resource['name'])}")}
    for parent in ancestors(resource, by_name)[-1:]:
        properties[id_param(parent)] = dict(id_schema(parent), readOnly=True, description=f"Identifier of the owning {human(parent['name'])}")
    for field in resource["fields"]:
        properties[field["name"]] = field_schema(field, by_name, examples)
    if timestamps:
        properties[cased("createdAt", case)] = {"type": "string", "format": "date-time", "readOnly": True, "description": "Creation timestamp"}
        properties[cased("updatedAt", case)] = {"type": "string", "format": "date-time", "readOnly": True, "description": "Timestamp of the last modification"}
    required = ["id"] + [f["name"] for f in resource["fields"] if f["required"] or f["read_only"] and f["type"] == "enum"]
    return {"type": "object", "description": resource["description"], "properties": properties, "required": required}


def input_schema(resource: dict, by_name: dict, partial: bool, examples: bool) -> dict:
    writable = [f for f in resource["fields"] if not f["read_only"]]
    schema = {
        "type": "object",
        "description": (f"Fields of a {human(resource['name'])} that can be changed; omitted fields stay unchanged."
                        if partial else f"Data required to create a {human(resource['name'])}."),
        "properties": {f["name"]: field_schema(f, by_name, examples, read_only=False) for f in writable},
    }
    if partial:
        schema["minProperties"] = 1
    else:
        schema["required"] = [f["name"] for f in writable if f["required"]]
    return schema


def request_schema(fields: list, by_name: dict, description: str, examples: bool) -> dict:
    schema = {
        "type": "object",
        "description": description,
        "properties": {f["name"]: field_schema(f, by_name, examples, read_only=False) for f in fields},
    }
    required = [f["name"] for f in fields if f["required"]]
    if required:
        schema["required"] = required
    return schema


def _ref(name: str) -> dict:
    return {"$ref": f"#/components/schemas/{name}"}


_ERROR_REF = lit(_ref("Error"))


def _error_response(status: str) -> str:
    return f'"{status}":{{"description":"<d{status}>","content":{{"application/json":{{"schema":{_ERROR_REF}}}}}}}'


def _error_set(*statuses: str) -> str:
    return "".join(f",<r{status}>" for status in statuses)


_INFO = '{"title":"<api-title>","version":"<api-version>","description":"<api-description>"'
_SPEC_HEAD = '{"openapi":"3.1.0","info":<info>,"servers":<servers>,'
_SPEC_TAIL = '"tags":<tags>,"paths":<paths>,"components":{"schemas":<schemas>'
_SECURITY_SCHEMES = {
    "bearer": '{"type":"http","scheme":"bearer","bearerFormat":"JWT"}',
    "apiKey": '{"type":"apiKey","in":"header","name":"X-API-Key"}',
    "oauth2": '{"type":"oauth2","flows":{"clientCredentials":{'
              '"tokenUrl":"https://auth.<slug>.example.com/oauth/token","scopes":{}}}}',
}

STATIC_GRAMMAR: Grammar = {
    "<start>": ["<spec>"],
    "<spec>": [_SPEC_HEAD + _SPEC_TAIL + "}}"] + [
        _SPEC_HEAD + f'"security":[{{"{name}":[]}}],' + _SPEC_TAIL + f',"securitySchemes":{{"{name}":{scheme}}}}}}}'
        for name, scheme in _SECURITY_SCHEMES.items()
    ],
    "<info>": [
        _INFO + "}",
        _INFO + ',"contact":{"name":"API Support","email":"api-support@<slug>.example.com"}}',
    ],
    "<api-version>": ["1.0.0", "1.2.0", "2.0.0", "2.3.1"],

    "<d400>": ["The request is malformed or contains invalid parameters.", "Invalid request"],
    "<d401>": ["Authentication is missing or invalid.", "Unauthorized"],
    "<d403>": ["The caller is not allowed to perform this operation.", "Forbidden"],
    "<d404>": ["The requested resource does not exist.", "Not found"],
    "<d409>": ["The request conflicts with the current state of the resource.", "Conflict"],
    "<d422>": ["The request is well-formed but violates a business rule.", "Validation failed"],
    **{f"<r{status}>": [_error_response(status)] for status in ("400", "401", "403", "404", "409", "422")},
    "<errs-read>": [_error_set(), _error_set("404"), _error_set("401", "404"), _error_set("400", "401", "403", "404")],
    "<errs-list>": [_error_set(), _error_set("400"), _error_set("400", "401"), _error_set("400", "401", "403")],
    "<errs-create>": [_error_set("400"), _error_set("400", "422"), _error_set("400", "401", "409", "422"),
                      _error_set("400", "409")],
    "<errs-update>": [_error_set("404"), _error_set("400", "404"), _error_set("400", "404", "409", "422"),
                      _error_set("400", "401", "403", "404")],
    "<errs-delete>": [_error_set(), _error_set("404"), _error_set("404", "409"), _error_set("401", "403", "404")],
    "<errs-action>": [_error_set("404"), _error_set("404", "409"), _error_set("400", "404", "409", "422"),
                      _error_set("401", "404", "422")],
    "<schema-Error>": [
        lit({"type": "object", "description": "Error returned for unsuccessful requests.",
             "required": ["code", "message"],
             "properties": {"code": {"type": "string", "description": "Machine-readable error code"},
                            "message": {"type": "string", "description": "Human-readable error message"},
                            "details": {"type": "array", "items": {"type": "string"}}}}),
        lit({"type": "object", "description": "Problem details as defined by RFC 9457.",
             "required": ["title", "status"],
             "properties": {"type": {"type": "string", "format": "uri"}, "title": {"type": "string"},
                            "status": {"type": "integer"}, "detail": {"type": "string"},
                            "instance": {"type": "string"}}}),
    ],

    "<qp-limit>": [
        lit({"name": "limit", "in": "query", "required": False, "description": "Maximum number of results per page",
             "schema": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20}}),
        lit({"name": "limit", "in": "query", "required": False, "description": "Page size",
             "schema": {"type": "integer", "minimum": 1, "maximum": 500, "default": 50}}),
    ],
    "<qp-offset>": [lit({"name": "offset", "in": "query", "required": False, "description": "Number of results to skip",
                         "schema": {"type": "integer", "minimum": 0, "default": 0}})],
    "<qp-page>": [lit({"name": "page", "in": "query", "required": False, "description": "Page number, starting at 1",
                       "schema": {"type": "integer", "minimum": 1, "default": 1}})],
    "<qp-page-size>": ['{"name":"<page-size-name>","in":"query","required":false,"description":"Number of results '
                       'per page","schema":{"type":"integer","minimum":1,"maximum":100,"default":25}}'],
    "<qp-cursor>": ['{"name":"cursor","in":"query","required":false,"description":"Opaque cursor returned as '
                    '<next-cursor-name> by the previous page","schema":{"type":"string"}}'],
}

DYNAMIC_RULES = ["<api-title>", "<api-description>", "<slug>", "<servers>", "<tags>", PATHS_RULE, "<schemas>",
                 "<page-size-name>", "<next-cursor-name>"]


class _Builder:
    def __init__(self, model: dict, style: dict, target_paths: float = DEFAULT_TARGET_PATHS):
        self.model = model
        self.style = style
        self.target_paths = target_paths
        self.by_name = {r["name"]: r for r in model["resources"]}
        self.rules: Grammar = copy.deepcopy(STATIC_GRAMMAR)
        self.paths: dict[str, str] = {}
        self.schemas: dict[str, str] = {}
        self.operation_ids: set[str] = set()
        self.tags: dict[str, str] = {}

    def add(self, rule: str, alternatives) -> str:
        unique = {}
        for alternative in alternatives:
            unique.setdefault(json.dumps(alternative), alternative)
        alternatives = list(unique.values())
        if rule in self.rules:
            if self.rules[rule] != alternatives:
                raise ValueError(f"Conflicting definitions for {rule}")
            return rule
        if not alternatives:
            raise ValueError(f"Rule {rule} has no alternatives")
        self.rules[rule] = alternatives
        return rule

    def collection_path(self, resource: dict) -> str:
        prefix = "".join(f"/{a['plural']}/{{{id_param(a)}}}" for a in ancestors(resource, self.by_name))
        return f"{prefix}/{resource['plural']}"

    def item_path(self, resource: dict) -> str:
        return f"{self.collection_path(resource)}/{{{id_param(resource)}}}"

    def path_parameters(self, resource: dict, item: bool) -> List[str]:
        owners = ancestors(resource, self.by_name) + ([resource] if item else [])
        rules = []
        for owner in owners:
            name = id_param(owner)
            base = {
                "name": name, "in": "path", "required": True,
                "description": f"Identifier of the {human(owner['name'])}",
                "schema": id_schema(owner),
            }
            rules.append(self.add(f"<pp-{name}>", [lit(base), lit(dict(base, example=id_example(owner)))]))
        return rules

    def tag(self, resource: dict) -> str:
        root = (ancestors(resource, self.by_name) or [resource])[0]
        name = _sentence(root["plural"].replace("-", " "))
        self.tags.setdefault(name, f"Operations on {root['plural'].replace('-', ' ')} and their sub-resources")
        return name

    def operation(self, method: str, operation_id: str, summaries, descriptions, tag: str,
                  parameters: List[str], body: str | None, responses: List[str]) -> str:
        if operation_id in self.operation_ids:
            raise ValueError(f"Duplicate operationId {operation_id}")
        self.operation_ids.add(operation_id)
        summary = self.add(f"<sum-{operation_id}>", text_alternatives(summaries))
        description = self.add(f"<desc-{operation_id}>", text_alternatives(descriptions))
        alternatives = []
        for variant in responses:
            parameters, variant = variant if isinstance(variant, tuple) else (parameters, variant)
            alternatives.append(f'"{method}":' + obj(
                ("operationId", lit(operation_id)),
                ("summary", f'"{summary}"'),
                ("description", f'"{description}"'),
                ("tags", lit([tag])),
                ("parameters", "[" + ",".join(parameters) + "]" if parameters else None),
                ("requestBody", body),
                ("responses", variant),
            ))
        return self.add(f"<op-{operation_id}>", alternatives)

    def response(self, status: str, description_rule: str, schema: dict | None, headers: dict | None = None) -> str:
        content = None if schema is None else obj(("application/json", obj(("schema", lit(schema)))))
        return f'"{status}":' + obj(
            ("description", f'"{description_rule}"'),
            ("headers", lit(headers) if headers else None),
            ("content", content),
        )

    def responses(self, success: List[str], errors: str) -> List[str]:
        return ["{" + ok + f"{errors}}}" for ok in success]

    def body(self, schema_name: str, description: str) -> str:
        return obj(
            ("description", lit(description)),
            ("required", "true"),
            ("content", obj(("application/json", obj(("schema", lit(_ref(schema_name))))))),
        )

    def style_rules(self) -> None:
        case = self.style["case"]
        self.add("<page-size-name>", [cased("pageSize", case)])
        self.add("<next-cursor-name>", [cased("nextCursor", case)])
        self.page_parameters = ["<qp-limit>", "<qp-offset>"] if self.style["paging"] == "offset" else ["<qp-page>", "<qp-page-size>"]
        self.schemas["Error"] = "<schema-Error>"

    def resource_schemas(self, resource: dict) -> None:
        name, by_name = resource["name"], self.by_name
        case, envelope = self.style["case"], self.style["envelope"]
        variants = [resource_schema(resource, by_name, t, e, case) for t in (True, False) for e in (True, False)]
        self.schemas[name] = self.add(f"<schema-{name}>", [lit(v) for v in variants])
        self.schemas[f"{name}Input"] = self.add(f"<schema-{name}Input>", [
            lit(input_schema(resource, by_name, False, e)) for e in (True, False)])
        if "update" in resource["operations"]:
            self.schemas[f"{name}Update"] = self.add(f"<schema-{name}Update>", [
                lit(input_schema(resource, by_name, True, e)) for e in (True, False)])
        items = {"type": "array", "items": _ref(name)}
        total = "total" if envelope == "items" else cased("totalCount", case)
        position = ({"limit": {"type": "integer"}, "offset": {"type": "integer"}} if self.style["paging"] == "offset"
                    else {"page": {"type": "integer"}, cased("pageSize", case): {"type": "integer"}})
        self.schemas[f"{name}Page"] = self.add(f"<schema-{name}Page>", [lit({
            "type": "object", "description": f"One page of {resource['plural'].replace('-', ' ')}",
            "required": [envelope, total],
            "properties": {envelope: items, total: {"type": "integer", "minimum": 0}, **position}})])
        self.schemas[f"{name}CursorPage"] = self.add(f"<schema-{name}CursorPage>", [lit({
            "type": "object", "description": f"Cursor-paginated list of {resource['plural'].replace('-', ' ')}",
            "required": [envelope],
            "properties": {envelope: items,
                           cased("nextCursor", case): {"type": ["string", "null"], "description": "Cursor of the next page or null"}}})])

    def filter_parameter(self, operation_id: str, field: dict) -> str:
        schema = field_schema(field, self.by_name, examples=False, read_only=False)
        description = schema.pop("description")
        return self.add(f"<qp-{operation_id}-{field['name']}>", [lit({
            "name": field["name"], "in": "query", "required": False,
            "description": f"Only return results whose {human(field['name'])} matches. {description}".strip(),
            "schema": schema,
        })])

    def resource_operations(self, resource: dict) -> None:
        name, ops = resource["name"], resource["operations"]
        noun, plural = human(name), resource["plural"].replace("-", " ")
        parents = ancestors(resource, self.by_name)
        of_parent = f" of a {human(parents[-1]['name'])}" if parents else ""
        tag = self.tag(resource)
        collection_params = self.path_parameters(resource, item=False)
        item_params = self.path_parameters(resource, item=True)
        fields = {f["name"]: f for f in resource["fields"]}

        list_id = f"list{_pascal_plural(resource)}"
        if list_id in self.operation_ids or any(
                other is not resource and _pascal_plural(other) == _pascal_plural(resource) for other in self.model["resources"]):
            list_id = f"list{name}Entries" if name.endswith("s") else f"list{name}s"
        filters = [self.filter_parameter(list_id, fields[f]) for f in resource["filters"]]
        filter_sets = [[]] + [[f] for f in filters] + ([filters] if len(filters) > 1 else [])
        ok_list = self.add(f"<rd-{list_id}>", text_alternatives([
            f"List of {plural}", f"{_sentence(plural)} matching the request", f"Successful response containing {plural}"]))
        array_schema = {"type": "array", "items": _ref(name)}
        list_variants = [
            (collection_params + filter_set + page_params,
             "{" + self.response("200", ok_list, page_schema) + "<errs-list>}")
            for page_params, page_schema in (([], array_schema), (self.page_parameters, _ref(f"{name}Page")),
                                             (["<qp-limit>", "<qp-cursor>"], _ref(f"{name}CursorPage")))
            for filter_set in filter_sets]
        operations = {"collection": [self.operation(
            "get", list_id,
            [f"List {plural}{of_parent}", f"Retrieve all {plural}{of_parent}", f"Search {plural}"],
            [f"Returns the {plural}{of_parent} visible to the caller. {resource['description']}",
             f"Lists {plural}{of_parent}, optionally filtered. {resource['description']}"],
            tag, [], None, list_variants)], "item": []}

        if "create" in ops:
            created = self.add(f"<rd-create{name}>", text_alternatives([
                f"The {noun} was created", f"Created {noun}", f"{_sentence(noun)} created successfully"]))
            location = {"Location": {"description": f"URL of the new {noun}", "schema": {"type": "string", "format": "uri"}}}
            operations["collection"].append(self.operation(
                "post", f"create{name}",
                [f"Create a {noun}", f"Register a new {noun}", f"Add a {noun}{of_parent}"],
                [f"Creates a new {noun}{of_parent} and returns it including its identifier.",
                 f"Registers a {noun}. {resource['description']}"],
                tag, collection_params, self.body(f"{name}Input", f"The {noun} to create"),
                self.responses([self.response("201", created, _ref(name)),
                                self.response("201", created, _ref(name), location)], "<errs-create>"),
            ))
        found = self.add(f"<rd-get{name}>", text_alternatives([
            f"The requested {noun}", f"{_sentence(noun)} details", f"{_sentence(noun)} found"]))
        operations["item"].append(self.operation(
            "get", f"get{name}",
            [f"Get a {noun}", f"Retrieve {noun} details", f"Fetch a {noun} by identifier"],
            [f"Returns a single {noun} by its identifier.", f"Retrieves the {noun}. {resource['description']}"],
            tag, item_params, None, self.responses([self.response("200", found, _ref(name))], "<errs-read>"),
        ))
        updated = self.add(f"<rd-update{name}>", text_alternatives([
            f"The updated {noun}", f"{_sentence(noun)} updated"]))
        if "update" in ops:
            operations["item"].append(self.operation(
                "patch", f"update{name}",
                [f"Update a {noun}", f"Partially update a {noun}", f"Modify {noun} details"],
                [f"Applies a partial update to the {noun}; omitted fields keep their values.",
                 f"Updates selected fields of an existing {noun}."],
                tag, item_params, self.body(f"{name}Update", f"Fields of the {noun} to change"),
                self.responses([self.response("200", updated, _ref(name))], "<errs-update>"),
            ))
        if "replace" in ops:
            operations["item"].append(self.operation(
                "put", f"replace{name}",
                [f"Replace a {noun}", f"Overwrite a {noun}"],
                [f"Replaces the complete representation of the {noun}."],
                tag, item_params, self.body(f"{name}Input", f"Complete new representation of the {noun}"),
                self.responses([self.response("200", updated, _ref(name))], "<errs-update>"),
            ))
        delete_rule = None
        if "delete" in ops:
            deleted = self.add(f"<rd-delete{name}>", text_alternatives([
                f"The {noun} was deleted", "Deleted, no content", f"{_sentence(noun)} removed"]))
            delete_rule = self.operation(
                "delete", f"delete{name}",
                [f"Delete a {noun}", f"Remove a {noun}"],
                [f"Permanently deletes the {noun}.", f"Removes the {noun}{of_parent}."],
                tag, item_params, None, self.responses([self.response("204", deleted, None)], "<errs-delete>"),
            )

        self.paths[self.collection_path(resource)] = self.add(
            f"<path-{name}-collection>", ["{" + ",".join(operations["collection"]) + "}"])
        item_alternatives = ["{" + ",".join(operations["item"]) + "}"]
        if delete_rule:
            item_alternatives.insert(0, "{" + ",".join(operations["item"] + [delete_rule]) + "}")
        self.paths[self.item_path(resource)] = self.add(f"<path-{name}-item>", item_alternatives)

    def action_operation(self, action: dict) -> None:
        resource = self.by_name[action["resource"]]
        item = action["scope"] == "item"
        base = self.item_path(resource) if item else self.collection_path(resource)
        path = f"{base}/{action['path_suffix']}"
        operation_id = action["operation_id"]
        if path in self.paths or operation_id in self.operation_ids:
            return
        parameters = self.path_parameters(resource, item=item)
        method = action["method"].lower()
        body = None
        if method == "get":
            parameters = parameters + [self.add(f"<qp-{operation_id}-{f['name']}>", [lit({
                "name": f["name"], "in": "query", "required": f["required"], "description": f["description"],
                "schema": {k: v for k, v in field_schema(f, self.by_name, False, False).items() if k != "description"},
            })]) for f in action["request_fields"] if f["type"] != "string-array"]
        elif action["request_fields"]:
            schema_name = operation_id[:1].upper() + operation_id[1:] + "Request"
            while schema_name in self.schemas or schema_name in self.by_name:
                schema_name += "Body"
            self.schemas[schema_name] = self.add(f"<schema-{schema_name}>", [
                lit(request_schema(action["request_fields"], self.by_name, action["description"], e)) for e in (True, False)])
            body = self.body(schema_name, f"Parameters for: {action['summary']}")
        returned = action["response"] or (resource["name"] if method == "get" else "")
        description = self.add(f"<rd-{operation_id}>", text_alternatives([
            "Operation completed", f"{_sentence(action['summary'])} succeeded"]))
        if returned:
            schema = {"type": "array", "items": _ref(returned)} if action["response_is_list"] else _ref(returned)
            success = self.response("200", description, schema)
        else:
            success = self.response("204", description, None)
        rule = self.operation(
            method, operation_id, [action["summary"]],
            [action["description"], f"{action['summary']}. {action['description']}"],
            self.tag(resource), parameters, body,
            self.responses([success], "<errs-action>" if item else "<errs-list>"),
        )
        self.paths[path] = self.add(f"<path-action-{operation_id}>", ["{" + rule + "}"])

    def path_tree(self) -> None:
        ordered = sorted(self.paths)
        def parent_of(path):
            return parent_path(path, self.paths)
        children: dict[str | None, list[str]] = {}
        for path in ordered:
            children.setdefault(parent_of(path), []).append(path)
        probability = inclusion_probability(ordered, parent_of, set(), self.target_paths - 1)
        node = {path: f"<pnode-{i}>" for i, path in enumerate(ordered)}
        slot = {}
        for i, path in enumerate(ordered):
            slot[path] = self.add(f"<popt-{i}>", [("", opts(prob=1 - probability)),
                                                   ("," + node[path], opts(prob=probability))])
        for path in ordered:
            self.add(node[path], [f"{lit(path)}:{self.paths[path]}" + "".join(slot[c] for c in children.get(path, []))])
        roots = children[None]
        self.add(PATHS_RULE, ["{" + node[root] + "".join(slot[other] for other in roots if other != root) + "}"
                              for root in roots])

    def document(self, servers: List[str]) -> Grammar:
        model = self.model
        self.add("<api-title>", text_alternatives(model["titles"]))
        self.add("<api-description>", text_alternatives(model["descriptions"]))
        self.add("<slug>", [model["slug"]])
        self.add("<servers>", servers)
        self.path_tree()
        self.add("<schemas>", ["{" + ",".join(f"{lit(name)}:{rule}" for name, rule in self.schemas.items()) + "}"])
        self.add("<tags>", [lit([{"name": n, "description": d} for n, d in self.tags.items()])])
        missing = [rule for rule in DYNAMIC_RULES if rule not in self.rules]
        if missing:
            raise ValueError(f"Dynamic rules missing: {missing}")
        return self.rules


def server_alternatives(slug: str, rng: random.Random | None = None) -> List[str]:
    url_grammar = dict(URL_GRAMMAR, **{"<slug>": [slug]})
    state = random.getstate()
    if rng is not None:
        random.seed(rng.random())
    try:
        fuzzer = GrammarFuzzer(url_grammar)
        urls = []
        for _ in range(200):
            url = fuzzer.fuzz()
            if url not in urls:
                urls.append(url)
            if len(urls) == SERVER_POOL_SIZE:
                break
    finally:
        if rng is not None:
            random.setstate(state)
    servers = [{"url": url, "description": _ENVIRONMENT_LABELS[url.split("://")[1].split(f".{slug}.")[0]]} for url in urls]
    return [
        lit(list(combination))
        for size in range(1, MAX_SERVERS_PER_API + 1)
        for combination in itertools.combinations(servers, size)
    ]


def compile_variant(model: dict, style: dict, rng: random.Random | None = None,
                    target_paths: float = DEFAULT_TARGET_PATHS) -> Grammar:
    model = apply_style(model, style)
    builder = _Builder(model, style, target_paths)
    builder.style_rules()
    for resource in model["resources"]:
        builder.resource_schemas(resource)
    for resource in model["resources"]:
        builder.resource_operations(resource)
    for action in model["actions"]:
        builder.action_operation(action)
    return trim_grammar(builder.document(server_alternatives(model["slug"], rng)))


def compile_grammar(model: dict, rng: random.Random | None = None, variants: int = 1,
                    target_paths: float = DEFAULT_TARGET_PATHS) -> Grammar:
    rng = rng or random.Random()
    grammar: Grammar = {"<start>": []}
    for k, (style, renames) in enumerate(variant_settings(model, variants, rng)):
        grammar.update(namespace(compile_variant(rename_resources(model, renames), style, rng, target_paths), f"v{k}"))
        grammar["<start>"].append(f"<v{k}.spec>")
    grammar = trim_grammar(grammar)
    if not is_valid_grammar(grammar, supported_opts={"prob"}):
        raise ValueError("Compiled grammar is not a valid FuzzingBook grammar")
    return grammar


def variant_count(grammar: Grammar) -> int:
    return len(grammar["<start>"]) if all(a.startswith("<v") for a in grammar["<start>"]) else 1


def variant_grammar(grammar: Grammar, variant: int | None) -> Grammar:
    if variant is None or not grammar["<start>"][0].startswith("<v"):
        return grammar
    prefix = f"<v{variant}."
    def strip(text: str) -> str:
        return text.replace(prefix, "<")
    sub = {strip(rule): [(strip(a[0]), a[1]) if isinstance(a, tuple) else strip(a) for a in alternatives]
           for rule, alternatives in grammar.items() if rule.startswith(prefix)}
    sub["<start>"] = ["<spec>"]
    return sub


def fuzz(grammar: Grammar, start_symbol: str = "<start>", rng: random.Random | None = None) -> str:
    state = random.getstate()
    if rng is not None:
        random.seed(rng.random())
    try:
        fuzzer = ProbabilisticGrammarFuzzer(grammar, start_symbol=start_symbol, max_nonterminals=10**9)
        return fuzzer.fuzz()
    finally:
        if rng is not None:
            random.setstate(state)


def _collect_refs(value, found: set[str]) -> None:
    if isinstance(value, dict):
        reference = value.get("$ref")
        if isinstance(reference, str) and reference.startswith("#/components/schemas/"):
            found.add(reference.rsplit("/", 1)[1])
        for child in value.values():
            _collect_refs(child, found)
    elif isinstance(value, list):
        for child in value:
            _collect_refs(child, found)


def referenced_schemas(value, schemas: dict) -> set[str]:
    used: set[str] = set()
    _collect_refs(value, used)
    pending = list(used)
    while pending:
        found: set[str] = set()
        _collect_refs(schemas.get(pending.pop(), {}), found)
        pending.extend(found - used)
        used |= found
    return used


def prune_unused_components(spec: dict) -> dict:
    spec = copy.deepcopy(spec)
    schemas = spec.get("components", {}).get("schemas", {})
    used = referenced_schemas(spec.get("paths", {}), schemas)
    spec["components"]["schemas"] = {name: schema for name, schema in schemas.items() if name in used}
    used_tags = {tag for item in spec["paths"].values() for op in item.values() for tag in op.get("tags", [])}
    if "tags" in spec:
        spec["tags"] = [tag for tag in spec["tags"] if tag["name"] in used_tags]
    return spec


def fuzz_spec(grammar: Grammar, rng: random.Random | None = None) -> dict:
    return prune_unused_components(json.loads(fuzz(grammar, rng=rng)))


def fuzz_service(grammar: Grammar, rng: random.Random | None = None) -> tuple[dict, int]:
    variant = (rng or random).randrange(variant_count(grammar))
    start = f"<v{variant}.spec>" if grammar["<start>"][0].startswith("<v") else "<start>"
    return prune_unused_components(json.loads(fuzz(grammar, start, rng))), variant


def grammar_paths(grammar: Grammar) -> dict[str, str]:
    paths = {}
    for rule, alternatives in grammar.items():
        if re.fullmatch(r"<pnode-\d+>", rule):
            encoded, item_rule = re.match(r'("(?:\\.|[^"\\])*"):(<[^<>]+>)', alternatives[0]).groups()
            paths[json.loads(encoded)] = item_rule
    return paths


def with_parents(paths: set[str], available) -> set[str]:
    result = set(paths)
    for path in paths:
        segments = path.strip("/").split("/")
        for depth in range(1, len(segments)):
            parent = "/" + "/".join(segments[:depth])
            if parent in available:
                result.add(parent)
    if "/" in available:
        result.add("/")
    return result
