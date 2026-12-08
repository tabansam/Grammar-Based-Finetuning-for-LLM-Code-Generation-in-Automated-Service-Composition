from __future__ import annotations

import ast
import copy
import json
import re
import sys
import threading
import types

from jsonschema import Draft202012Validator

from step3_tasks_and_plans import HTTP_METHODS, operation_index, resolve

_LOCK = threading.Lock()


class _Mismatch(Exception):
    pass


class _Values:

    def __init__(self):
        self.counter = 0

    def next(self) -> int:
        self.counter += 1
        return self.counter

    def generate(self, schema: dict, spec: dict, depth: int = 0):
        schema = resolve(schema, spec)
        kind = schema.get("type")
        if isinstance(kind, list):
            kind = next((k for k in kind if k != "null"), "null")
        if "enum" in schema:
            return schema["enum"][0]
        if kind == "object" or "properties" in schema:
            if depth > 6:
                return {}
            return {name: self.generate(child, spec, depth + 1) for name, child in schema.get("properties", {}).items()}
        if kind == "array":
            return [self.generate(schema.get("items", {}), spec, depth + 1) for _ in range(2)]
        n = self.next()
        if kind == "integer":
            return max(int(schema.get("minimum", 0)), 0) + 1000 + n
        if kind == "number":
            return 10 + n + 0.25
        if kind == "boolean":
            return True
        if kind == "null":
            return None
        pattern = schema.get("pattern", "")
        prefix = re.match(r"\^([A-Za-z0-9]+)-\[0-9\]", pattern)
        if prefix:
            return f"{prefix.group(1)}-{100000 + n}"
        return {
            "uuid": f"00000000-0000-4000-8000-{n:012d}",
            "date": f"2026-{n % 12 + 1:02d}-{n % 28 + 1:02d}",
            "date-time": f"2026-01-01T{n % 24:02d}:{n % 60:02d}:00Z",
            "email": f"user{n}@example.org",
            "uri": f"https://example.org/resource/{n}",
        }.get(schema.get("format"), f"value-{n}")


class _Response:
    def __init__(self, status: int, body):
        self.status_code = status
        self._body = body
        self.ok = status < 400
        self.content = b"" if body is None else json.dumps(body).encode()
        self.text = self.content.decode()

    def json(self):
        if self._body is None:
            raise ValueError("Response has no JSON body")
        return copy.deepcopy(self._body)

    def raise_for_status(self):
        if not self.ok:
            raise RuntimeError(f"HTTP {self.status_code}")


class _MockServices:
    def __init__(self, specs: dict, plan: dict, bases: dict[str, str]):
        self.specs, self.plan, self.bases = specs, plan, bases
        self.indexes = {key: operation_index(spec) for key, spec in specs.items()}
        self.values = _Values()
        self.responses: dict[int, object] = {}
        self.order: list[int] = []
        self.mismatches: list[str] = []

    def expected(self, binding: dict):
        if binding["source"] == "input":
            return self.plan["inputs"][binding["input"]]
        if binding["source"] == "literal":
            return binding["value"]
        value = self.responses[binding["step"]]
        for token in binding["path"]:
            value = value[token]
        return value

    def ready(self, index: int) -> bool:
        step = self.plan["steps"][index]
        return all(b["step"] in self.responses for args in step["arguments"].values()
                   for b in args.values() if b["source"] == "step")

    def request(self, method: str, url: str, params=None, json_body=None):
        try:
            return self._request(method, url, params, json_body)
        except _Mismatch as error:
            self.mismatches.append(str(error))
            raise

    def _request(self, method: str, url: str, params=None, json_body=None):
        method = method.lower()
        service = next((key for key, base in self.bases.items() if url.startswith(base)), None)
        if service is None:
            raise _Mismatch(f"{method.upper()} {url}: unknown host")
        path = url[len(self.bases[service]):].split("?", 1)[0]
        for index, step in enumerate(self.plan["steps"]):
            if index in self.responses or step["service"] != service or step["method"] != method:
                continue
            regex = "^" + re.sub(r"\\\{([^{}]+)\\\}", r"(?P<\1>[^/]+)", re.escape(step["path"])) + "/?$"
            match = re.match(regex, path)
            if match and self.ready(index):
                return self.answer(index, match.groupdict(), params or {}, json_body)
        raise _Mismatch(f"{method.upper()} {service}{path}: no pending planned step matches this call")

    def answer(self, index: int, path_values: dict, params: dict, body):
        step = self.plan["steps"][index]
        label = f"step {index} ({step['service']}.{step['operation_id']})"
        arguments = step["arguments"]
        for name, binding in arguments["path"].items():
            if path_values.get(name) != str(self.expected(binding)):
                raise _Mismatch(f"{label}: path parameter {name}={path_values.get(name)!r}, "
                                f"expected {self.expected(binding)!r}")
        expected_query = {name: self.expected(b) for name, b in arguments["query"].items()}
        if dict(params) != expected_query:
            raise _Mismatch(f"{label}: query {dict(params)!r}, expected {expected_query!r}")
        op = self.indexes[step["service"]][step["operation_id"]]
        for location, values in (("path", {n: self.expected(b) for n, b in arguments["path"].items()}),
                                 ("query", expected_query)):
            for name, value in values.items():
                schema = op["parameters"][location][name]["schema"]
                for error in Draft202012Validator(resolve(schema, self.specs[step["service"]])).iter_errors(value):
                    raise _Mismatch(f"{label}: {location} parameter {name}={value!r} violates its schema ({error.message})")
        expected_body = {name: self.expected(b) for name, b in arguments["body"].items()}
        if step.get("has_body") or expected_body:
            if body != expected_body:
                raise _Mismatch(f"{label}: body {body!r}, expected {expected_body!r}")
            schema = copy.deepcopy(op["body_schema"] or {})
            for error in Draft202012Validator(schema).iter_errors(body):
                raise _Mismatch(f"{label}: body violates the request schema ({error.message})")
        elif body is not None:
            raise _Mismatch(f"{label}: unexpected body {body!r}")
        response = None
        if op["response_schema"] is not None:
            response = self.values.generate(op["response_schema"], self.specs[step["service"]])
        self.responses[index] = response
        self.order.append(index)
        return _Response(op["status"] or 200, response)


def _fake_modules(mock: _MockServices) -> dict[str, types.ModuleType]:
    def send(method, url, kwargs, base_url=""):
        url = url if url.startswith("http") else base_url + url
        return mock.request(method, url, kwargs.get("params"), kwargs.get("json"))

    class Session:
        def __init__(self, base_url: str = "", **_):
            self.base_url = base_url
            for method in HTTP_METHODS:
                setattr(self, method, lambda url, _method=method, **kwargs: send(_method, url, kwargs, base_url))

        def request(self, method, url, **kwargs):
            return send(method, url, kwargs, self.base_url)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def close(self):
            pass

    exceptions = types.ModuleType("requests.exceptions")
    exceptions.RequestException = type("RequestException", (IOError,), {})
    for name in ("HTTPError", "ConnectionError", "Timeout", "TooManyRedirects", "JSONDecodeError"):
        setattr(exceptions, name, type(name, (exceptions.RequestException,), {}))
    requests = types.ModuleType("requests")
    requests.exceptions = exceptions
    for name in ("RequestException", "HTTPError", "ConnectionError", "Timeout", "JSONDecodeError"):
        setattr(requests, name, getattr(exceptions, name))
    for method in HTTP_METHODS:
        setattr(requests, method, lambda url, _method=method, **kwargs: send(_method, url, kwargs))
    requests.request = lambda method, url, **kwargs: send(method, url, kwargs)
    requests.Session = Session
    httpx = types.ModuleType("httpx")
    httpx.Client = Session
    httpx.HTTPError = type("HTTPError", (Exception,), {})
    for name in ("HTTPStatusError", "RequestError", "TimeoutException"):
        setattr(httpx, name, type(name, (httpx.HTTPError,), {}))
    return {"requests": requests, "requests.exceptions": exceptions, "httpx": httpx}


def _base_parameter(name: str, services: list[str]) -> str | None:
    if name == "base_url" and len(services) == 1:
        return services[0]
    return next((key for key in services if name == f"{key}_url"), None)


def execute_composition(code: str, specs: dict[str, dict], plan: dict) -> dict:
    report = {"passed": False, "errors": [], "calls": []}
    try:
        function = next(node for node in ast.parse(code).body if isinstance(node, ast.FunctionDef) and node.name == "run")
    except (SyntaxError, StopIteration) as error:
        report["errors"].append(f"no run() function: {error}")
        return report
    bases = {key: f"https://{key}.mock.test" for key in specs}
    arguments = {}
    for parameter in function.args.args:
        service = _base_parameter(parameter.arg, plan["services"])
        if service:
            arguments[parameter.arg] = bases[service]
        elif parameter.arg in plan["inputs"]:
            arguments[parameter.arg] = plan["inputs"][parameter.arg]
        else:
            report["errors"].append(f"unknown parameter {parameter.arg}")
            return report
    mock = _MockServices(specs, plan, bases)
    with _LOCK:
        saved = {name: sys.modules.get(name) for name in ("requests", "requests.exceptions", "httpx")}
        sys.modules.update(_fake_modules(mock))
        try:
            namespace: dict = {"__name__": "composition_sample"}
            exec(compile(code, "<composition>", "exec"), namespace)
            result = namespace["run"](**arguments)
        except _Mismatch as error:
            report["errors"].append(str(error))
            result = None
        except Exception as error:
            report["errors"].append(f"{type(error).__name__}: {error}")
            result = None
        finally:
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module
    report["calls"] = [f"{plan['steps'][i]['service']}.{plan['steps'][i]['operation_id']}" for i in mock.order]
    if not report["errors"] and mock.mismatches:
        report["errors"].append(mock.mismatches[0])
    if not report["errors"]:
        missing = [i for i in range(len(plan["steps"])) if i not in mock.responses]
        if missing:
            report["errors"].append(f"planned steps never called: {missing}")
        elif result != mock.responses[len(plan["steps"]) - 1]:
            report["errors"].append("run() does not return the response of the final step")
    report["passed"] = not report["errors"]
    return report
