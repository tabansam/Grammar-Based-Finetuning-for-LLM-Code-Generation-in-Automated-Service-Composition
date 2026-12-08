from __future__ import annotations

import copy
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor

from llm_client import structured_completion

SCENARIOS = [
    "online retail with payment and parcel shipping", "grocery delivery with store inventory and couriers",
    "travel booking across flights, hotels and payments", "hospital care with lab diagnostics and billing",
    "pharmacy e-prescriptions with health insurance claims", "car rental with telematics and damage insurance",
    "event ticketing with venue management and payments", "restaurant ordering with delivery and loyalty",
    "university enrolment with course management and student finance", "recruiting with background checks and payroll",
    "property rental with tenant screening and maintenance services", "electric vehicle charging with roaming and billing",
    "smart home energy with utility billing and installer field service", "freight forwarding with customs and warehousing",
    "insurance claims with repair shops and payouts", "subscription streaming with billing and content licensing",
    "manufacturing with procurement and quality inspection", "municipal permits with payments and inspections",
    "telecom contracts with device logistics and credit checks", "fitness memberships with class booking and payments",
    "veterinary care with pet insurance and pharmacy", "crowdfunding with identity verification and payouts",
    "IT service desk with asset management and on-call alerting", "agricultural supply with weather data and logistics",
    "B2B invoicing with banking and accounting", "conference management with travel and badge printing",
]

FIELD_TYPES = [
    "string", "integer", "number", "boolean", "date", "date-time",
    "email", "uri", "enum", "string-array", "reference",
]
OPERATIONS = ["list", "create", "get", "update", "replace", "delete"]
DERIVED_SCHEMA_SUFFIXES = ("Input", "Update", "Page", "CursorPage")
ID_FORMATS = ["uuid", "prefixed", "integer"]

_FIELD_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "name", "type", "description", "required", "read_only",
        "references", "enum_values", "example",
    ],
    "properties": {
        "name": {"type": "string", "description": "camelCase, never 'id'"},
        "type": {"type": "string", "enum": FIELD_TYPES},
        "description": {"type": "string"},
        "required": {"type": "boolean"},
        "read_only": {"type": "boolean", "description": "set by the server, never sent by clients"},
        "references": {"type": "string", "description": "resource name for type 'reference', else ''"},
        "enum_values": {"type": "array", "items": {"type": "string"}},
        "example": {"type": "string", "description": "realistic example value as text"},
    },
}

OUTLINE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["domain", "slug", "titles", "descriptions", "resources", "actions"],
    "properties": {
        "domain": {"type": "string"},
        "slug": {"type": "string", "description": "short lowercase host label, e.g. 'trialhub'"},
        "titles": {"type": "array", "items": {"type": "string"}},
        "descriptions": {"type": "array", "items": {"type": "string"}},
        "resources": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "name", "plural", "parent", "description", "operations",
                    "id_format", "id_prefix", "aliases",
                ],
                "properties": {
                    "name": {"type": "string", "description": "PascalCase singular"},
                    "plural": {"type": "string", "description": "kebab-case URL segment"},
                    "parent": {"type": "string", "description": "owning resource name or ''"},
                    "description": {"type": "string"},
                    "operations": {"type": "array", "items": {"type": "string", "enum": OPERATIONS}},
                    "id_format": {"type": "string", "enum": ID_FORMATS},
                    "id_prefix": {"type": "string", "description": "e.g. 'TRL' for prefixed ids, else ''"},
                    "aliases": {"type": "array", "items": {
                        "type": "object", "additionalProperties": False, "required": ["name", "plural"],
                        "properties": {"name": {"type": "string"}, "plural": {"type": "string"}},
                    }, "description": "1-2 other names real vendors use for the same concept"},
                },
            },
        },
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "operation_id", "resource", "scope", "method", "path_suffix",
                    "summary", "description", "request_fields", "response",
                ],
                "properties": {
                    "operation_id": {"type": "string", "description": "camelCase verb phrase"},
                    "resource": {"type": "string"},
                    "scope": {"type": "string", "enum": ["item", "collection"]},
                    "method": {"type": "string", "enum": ["GET", "POST"]},
                    "path_suffix": {"type": "string", "description": "kebab-case, e.g. 'cancel'"},
                    "summary": {"type": "string"},
                    "description": {"type": "string"},
                    "request_fields": {"type": "array", "items": _FIELD_SCHEMA},
                    "response": {
                        "type": "string",
                        "description": "resource name returned, '<Name>[]' for a list, or '' for no content",
                    },
                },
            },
        },
    },
}

FIELDS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["resources"],
    "properties": {
        "resources": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "fields", "filters"],
                "properties": {
                    "name": {"type": "string"},
                    "fields": {"type": "array", "items": _FIELD_SCHEMA},
                    "filters": {
                        "type": "array", "items": {"type": "string"},
                        "description": "field names usable as list query filters",
                    },
                },
            },
        },
    },
}

_SYSTEM = """You are a senior API architect who designs realistic production REST APIs.
Model real-world services the way established vendors and industry standards do:
real terminology, real lifecycles, real identifiers and value ranges. Never use
placeholder names such as Resource, Item, Entity, Foo, Thing or Service."""


def _outline_prompt(domain: str, resource_count: int, action_count: int, context: str) -> str:
    return f"""Design the resource model of one realistic REST API for this domain:
{domain}
{context}
Requirements:
- {resource_count} resources (±3). Use domain-specific names (PascalCase singular)
  and kebab-case plural URL segments. Each resource has a one-sentence description.
- Model ownership with `parent` (nesting depth at most 2, i.e. grandchildren allowed
  but no deeper). Roughly a third of the resources should be nested; reference data
  and independent aggregates stay top-level (parent '').
- `operations` per resource chosen from list, create, get, update (PATCH), replace
  (PUT), delete. Be realistic: reference data and computed records are read-only
  (list, get); audit-like records cannot be deleted; immutable records are not
  updated. Most resources still support list, create, get and update.
- `aliases`: 1-2 alternative names that other real vendors use for the same
  concept (e.g. Order: PurchaseOrder/purchase-orders, SalesOrder/sales-orders),
  each with its kebab-case plural. They are used to generate API variants.
- `id_format`: uuid, prefixed (business keys such as 'INV-2024-00017'; give the
  prefix in id_prefix) or integer. Mix them realistically.
- {action_count} actions (±3): business operations that are not plain CRUD, e.g.
  state transitions (submit, approve, cancel, close), calculations (quote,
  availability), searches or exports. `scope` item means POST/GET on
  /<plural>/{{id}}/<path_suffix>; collection means /<plural>/<path_suffix>.
  `request_fields` uses the same field format as resources (request body for
  POST, optional query parameters for GET),
  `response` names a resource from this model, '<Name>[]' for a list of them, or ''
  if the action returns no content. Use unique camelCase operation ids.
- titles: 2-3 alternative API titles. descriptions: 2-3 alternative one-sentence
  API descriptions. slug: short lowercase host label without dots.
- For request_fields: `references` holds a resource name when type is
  'reference', otherwise ''; enum_values only for type 'enum'; example is a
  realistic value written as text.
"""


def _fields_prompt(model: dict, batch: list[dict], context: str) -> str:
    overview = [
        {"name": r["name"], "parent": r["parent"], "description": r["description"]}
        for r in model["resources"]
    ]
    return f"""Domain: {model['domain']}
{context}
All resources of the API (for references): {json.dumps(overview, ensure_ascii=False)}

Define the fields of exactly these resources:
{json.dumps([{"name": r["name"], "description": r["description"]} for r in batch], ensure_ascii=False)}

Rules for every resource:
- 6-12 realistic fields in camelCase. Never define 'id', 'createdAt' or 'updatedAt'
  (they are added automatically). Do not define the parent identifier of nested
  resources either; it is part of the URL.
- Use type 'reference' (with `references` = target resource name, name ending in
  'Id') for links to other resources of this API. Add 1-3 such references where the
  business relation is real; they enable multi-step workflows.
- Use 'enum' with 3-6 realistic `enum_values` for statuses and categories. Status
  fields of lifecycle resources are usually read_only (changed by actions).
- Mark fields that a client must supply on creation as required; server-computed
  values (totals, scores, numbers assigned by the system) are read_only and never
  required.
- `example` is a realistic value written as text (e.g. '149.90', 'true',
  '2025-03-14', 'EUR', 'confirmed').
- `filters`: 1-3 field names that are realistic list query filters (enum, boolean,
  reference or date fields). Resources that users refer to by name (people,
  organisations, products, places, documents, ...) also get a human-readable lookup
  filter such as their name, title, email or code, so clients can find them without
  knowing the identifier.
- Identifiers of entities that live in OTHER services of the ecosystem (if any) are
  type 'string' with a name such as 'externalOrderId' or 'paymentReference', never
  type 'reference'. Add them where data really flows between the services.
"""


def generate_domain_model(
    domain: str,
    resource_count: int = 30,
    action_count: int = 16,
    context: str = "",
    client=None,
) -> dict:
    outline = structured_completion(
        _SYSTEM, _outline_prompt(domain, resource_count, action_count, context),
        OUTLINE_SCHEMA, "domain_outline", client=client,
    )
    outline = normalize_outline(outline)
    resources = outline["resources"]
    batches = [resources[i:i + 8] for i in range(0, len(resources), 8)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(
            lambda batch: structured_completion(
                _SYSTEM, _fields_prompt(outline, batch, context), FIELDS_SCHEMA,
                "resource_fields", client=client,
            ),
            batches,
        ))
    details = {
        _pascal(entry["name"]): entry for result in results for entry in result["resources"]
    }
    for resource in resources:
        entry = details.get(resource["name"], {"fields": [], "filters": []})
        resource["fields"] = entry["fields"]
        resource["filters"] = entry["filters"]
    return normalize_domain_model(outline)


ECOSYSTEM_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["scenario", "description", "services"],
    "properties": {
        "scenario": {"type": "string"},
        "description": {"type": "string"},
        "services": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["key", "name", "domain", "responsibilities", "interactions"],
            "properties": {
                "key": {"type": "string", "description": "short lowercase identifier, e.g. 'shop'"},
                "name": {"type": "string", "description": "product-like service name"},
                "domain": {"type": "string", "description": "domain of this API in a few words"},
                "responsibilities": {"type": "string"},
                "interactions": {"type": "array", "items": {"type": "string"},
                                 "description": "which data this service exchanges with which other service"},
            },
        }},
    },
}


def _ecosystem_prompt(scenario: str, service_count: int) -> str:
    return f"""Design a realistic ecosystem of {service_count} independent REST services
that together support this business scenario: {scenario}

- Each service is a separate product with its own API, as if run by a different
  vendor (think of a shop system, a payment provider and a parcel carrier).
- Responsibilities must not overlap; together they cover the scenario.
- interactions: concrete data handed between services, e.g. "the order id from
  shop is stored as externalOrderId of a payment", "amount and currency of the
  order are charged by payments", "the shipping address is sent to the carrier".
- interactions may only name services of this ecosystem; do not invent further
  services (no extra payment, notification or identity providers).
- key: short lowercase identifier (letters only, max 10 characters, unique).
"""


def generate_ecosystem(
    scenario: str | None = None,
    service_count: int = 3,
    resource_count: int = 14,
    action_count: int = 8,
    rng: random.Random | None = None,
    client=None,
) -> dict:
    scenario = scenario or (rng or random).choice(SCENARIOS)
    ecosystem = structured_completion(
        _SYSTEM, _ecosystem_prompt(scenario, service_count), ECOSYSTEM_SCHEMA, "ecosystem", client=client)
    services, keys = [], set()
    for service in ecosystem["services"][:max(1, service_count)]:
        key = re.sub(r"[^a-z]", "", service["key"].lower())[:10] or "svc"
        while key in keys:
            key += "x"
        keys.add(key)
        services.append({**service, "key": key})

    def context_for(service: dict) -> str:
        others = [f"- {o['name']} ({o['domain']}): {o['responsibilities']}" for o in services if o is not service]
        if not others:
            return ""
        return (f"\nThis API is the service '{service['name']}' within the ecosystem "
                f"'{ecosystem['scenario']}': {ecosystem['description']}\n"
                f"Its responsibilities: {service['responsibilities']}\n"
                "Other services of the ecosystem (do NOT model their resources here):\n" + "\n".join(others)
                + "\nData exchanged with them: " + "; ".join(service["interactions"]) + "\n")

    with ThreadPoolExecutor(max_workers=4) as pool:
        models = list(pool.map(
            lambda service: generate_domain_model(
                service["domain"], resource_count, action_count, context_for(service), client=client),
            services))
    for service, model in zip(services, models):
        model["slug"] = service["key"]
        service["model"] = model
    return {"scenario": _clean_text(ecosystem["scenario"]), "description": _clean_text(ecosystem["description"]),
            "services": services}


def _words(text: str) -> list[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return [w for w in re.split(r"[^A-Za-z0-9]+", text) if w]


def _pascal(text: str) -> str:
    return "".join(w[:1].upper() + w[1:] for w in _words(text))


def _camel(text: str) -> str:
    pascal = _pascal(text)
    return pascal[:1].lower() + pascal[1:]


def _kebab(text: str) -> str:
    return "-".join(w.lower() for w in _words(text))


def _clean_text(text: str) -> str:
    return " ".join(str(text).replace("<", "(").replace(">", ")").split())


def id_param(resource: dict) -> str:
    return resource.get("id_param") or _camel(resource["name"]) + "Id"


def ancestors(resource: dict, by_name: dict) -> list[dict]:
    chain = []
    while resource["parent"]:
        resource = by_name[resource["parent"]]
        chain.insert(0, resource)
    return chain


def _normalize_field(field: dict, resource_names: set[str]) -> dict | None:
    name = _camel(field.get("name", ""))
    if not name or name in {"id", "createdAt", "updatedAt"}:
        return None
    field_type = field.get("type") if field.get("type") in FIELD_TYPES else "string"
    references = _pascal(field.get("references", ""))
    if field_type == "reference" and references not in resource_names:
        field_type, references = "string", ""
    if field_type != "reference":
        references = ""
    elif not name.endswith("Id"):
        name += "Id"
        if name in {"id", "createdAt", "updatedAt"}:
            return None
    enum_values = [_clean_text(v) for v in field.get("enum_values", []) if _clean_text(v)]
    enum_values = list(dict.fromkeys(enum_values))
    if field_type == "enum" and len(enum_values) < 2:
        field_type, enum_values = "string", []
    if field_type != "enum":
        enum_values = []
    read_only = bool(field.get("read_only"))
    return {
        "name": name,
        "type": field_type,
        "description": _clean_text(field.get("description", "")) or name,
        "required": bool(field.get("required")) and not read_only,
        "read_only": read_only,
        "references": references,
        "enum_values": enum_values,
        "example": _clean_text(field.get("example", "")),
    }


def _normalize_fields(fields: list, resource_names: set[str], reserved: set[str]) -> list[dict]:
    normalized, seen = [], set(reserved)
    for field in fields:
        field = _normalize_field(field, resource_names)
        if field and field["name"] not in seen:
            seen.add(field["name"])
            normalized.append(field)
    return normalized


def normalize_outline(outline: dict) -> dict:
    model = copy.deepcopy(outline)
    resources, names = [], set()
    for resource in model.get("resources", []):
        name = _pascal(resource.get("name", ""))
        plural = _kebab(resource.get("plural", "")) or _kebab(name) + "s"
        if not name or name in names or name == "Error":
            continue
        names.add(name)
        operations = [op for op in OPERATIONS if op in resource.get("operations", [])]
        operations = sorted(set(operations) | {"list", "get"}, key=OPERATIONS.index)
        if {"update", "replace", "delete"} & set(operations):
            operations = sorted(set(operations) | {"create"}, key=OPERATIONS.index)
        id_format = resource.get("id_format") if resource.get("id_format") in ID_FORMATS else "uuid"
        prefix = re.sub(r"[^A-Z0-9]", "", str(resource.get("id_prefix", "")).upper())[:5]
        if id_format == "prefixed" and not prefix:
            prefix = name[:3].upper()
        resources.append({
            "name": name,
            "plural": plural,
            "parent": _pascal(resource.get("parent", "")),
            "description": _clean_text(resource.get("description", "")) or name,
            "operations": operations,
            "id_format": id_format,
            "id_prefix": prefix if id_format == "prefixed" else "",
            "fields": resource.get("fields", []),
            "filters": resource.get("filters", []),
            "aliases": resource.get("aliases", []),
        })

    by_name = {r["name"]: r for r in resources}
    for resource in resources:
        if resource["parent"] not in by_name or resource["parent"] == resource["name"]:
            resource["parent"] = ""
    for resource in resources:
        chain, current = [], resource
        while current["parent"]:
            if current["parent"] in chain or len(chain) >= 2:
                resource["parent"] = ""
                break
            chain.append(current["parent"])
            current = by_name[current["parent"]]
    taken = set()
    for resource in resources:
        if (resource["parent"], resource["plural"]) in taken:
            resource["plural"] = _kebab(resource["name"]) + "s"
        while (resource["parent"], resource["plural"]) in taken:
            resource["plural"] += "-entries"
        taken.add((resource["parent"], resource["plural"]))
    for resource in resources:
        others = {r["name"] for r in resources if r is not resource}
        if any(resource["name"] == other + suffix for other in others for suffix in DERIVED_SCHEMA_SUFFIXES):
            new_name = resource["name"] + "Entry"
            for other in resources:
                if other["parent"] == resource["name"]:
                    other["parent"] = new_name
            resource["name"] = new_name
    used_names = {r["name"] for r in resources} | {"Error"}
    for resource in resources:
        aliases = []
        for alias in resource["aliases"]:
            name = _pascal(alias.get("name", "") if isinstance(alias, dict) else "")
            plural = _kebab(alias.get("plural", "") if isinstance(alias, dict) else "") or _kebab(name) + "s"
            if (not name or name in used_names or (resource["parent"], plural) in taken
                    or name.endswith(DERIVED_SCHEMA_SUFFIXES + ("Request",))
                    or any(n == name + suffix for n in used_names for suffix in DERIVED_SCHEMA_SUFFIXES)):
                continue
            used_names.add(name)
            taken.add((resource["parent"], plural))
            aliases.append({"name": name, "plural": plural})
        resource["aliases"] = aliases[:2]

    model["resources"] = resources
    model["domain"] = _clean_text(model.get("domain", "")) or "service platform"
    model["slug"] = re.sub(r"[^a-z0-9]", "", str(model.get("slug", "")).lower())[:20] or "service"
    model["titles"] = [_clean_text(t) for t in model.get("titles", []) if _clean_text(t)] or [
        model["domain"].title() + " API"]
    model["descriptions"] = [
        _clean_text(t) for t in model.get("descriptions", []) if _clean_text(t)
    ] or [f"API for {model['domain']}."]

    actions, operation_ids, suffixes = [], set(), set()
    for action in model.get("actions", []):
        resource = by_name.get(_pascal(action.get("resource", "")))
        operation_id = _camel(action.get("operation_id", ""))
        suffix = _kebab(action.get("path_suffix", ""))
        scope = action.get("scope") if action.get("scope") in {"item", "collection"} else "item"
        key = (resource and resource["name"], scope, suffix)
        if not resource or not operation_id or not suffix or operation_id in operation_ids or key in suffixes:
            continue
        operation_ids.add(operation_id)
        suffixes.add(key)
        method = "GET" if action.get("method") == "GET" else "POST"
        response = str(action.get("response", "")).strip()
        is_list = response.endswith("[]") or bool(action.get("response_is_list"))
        response_name = _pascal(response.removesuffix("[]"))
        if response_name not in by_name:
            response_name, is_list = "", False
        actions.append({
            "operation_id": operation_id,
            "resource": resource["name"],
            "scope": scope,
            "method": method,
            "path_suffix": suffix,
            "summary": _clean_text(action.get("summary", "")) or operation_id,
            "description": _clean_text(action.get("description", "")) or operation_id,
            "request_fields": action.get("request_fields", []),
            "response": response_name,
            "response_is_list": is_list,
        })
    model["actions"] = actions
    return model


def normalize_domain_model(model: dict) -> dict:
    model = normalize_outline(model)
    by_name = {r["name"]: r for r in model["resources"]}
    for resource in model["resources"]:
        reserved = {id_param(a) for a in ancestors(resource, by_name)}
        fields = _normalize_fields(resource["fields"], set(by_name), reserved)
        if not fields:
            fields = [{
                "name": "name", "type": "string", "description": f"Name of the {resource['name']}",
                "required": True, "read_only": False, "references": "", "enum_values": [],
                "example": f"Sample {resource['name']}",
            }]
        if not any(f["required"] for f in fields):
            writable = [f for f in fields if not f["read_only"]]
            if writable:
                writable[0]["required"] = True
        resource["fields"] = fields
        field_names = {f["name"] for f in fields}
        filters = [_camel(f) for f in resource.get("filters", [])]
        resource["filters"] = [f for f in dict.fromkeys(filters) if f in field_names][:3]
    for action in model["actions"]:
        action["request_fields"] = _normalize_fields(action["request_fields"], set(by_name), set())
        for field in action["request_fields"]:
            field["read_only"] = False
    return model
