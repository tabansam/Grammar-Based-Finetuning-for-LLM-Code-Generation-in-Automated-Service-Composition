import copy
import json
import random
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from fuzzingbook.Grammars import is_valid_grammar
from openapi_spec_validator import validate as validate_spec

import llm_client
from check_code import validate_composition
from check_execution import execute_composition
from check_spec import check_api_consistency
from export_dataset import export
from grammar_metrics import grammar_entropy, spec_diversity
from offline_examples import late_fee_task, library_model, library_task, payments_model
from run_pipeline import fuzz_task_sample, main
from step1_domain_models import normalize_domain_model
from step2_openapi_grammar import (
    compile_grammar, fuzz, fuzz_service, fuzz_spec, grammar_from_json, grammar_paths, grammar_to_json,
    namespace, parent_path, prune_unused_components, variant_grammar,
)
from step3_tasks_and_plans import generate_tasks, operation_index, validate_plan
from step4_task_grammar import build_task_grammar, valid_orderings


GRAMMAR = compile_grammar(normalize_domain_model(library_model()), random.Random(1), target_paths=14)
PAY_GRAMMAR = compile_grammar(normalize_domain_model(payments_model()), random.Random(2))
NEEDED = {
    id(GRAMMAR): {"/members", "/members/{memberId}", "/members/{memberId}/loans",
                  "/members/{memberId}/loans/{loanId}", "/members/{memberId}/loans/{loanId}/renew",
                  "/titles/{titleId}/copies"},
    id(PAY_GRAMMAR): {"/payments", "/payments/{paymentId}/capture"},
}


def _spec(seed=3, grammar=GRAMMAR, need=None):
    need = NEEDED.get(id(grammar), set()) if need is None else need
    rng = random.Random(seed)
    while True:
        spec = fuzz_spec(grammar, rng)
        if need <= set(spec["paths"]):
            return spec


def _task_for(spec):
    task = library_task()
    schema = spec["paths"]["/titles/{titleId}/copies"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
    task["steps"][1]["arguments"][1]["response_path"] = "[0].id" if schema.get("type") == "array" else "items[0].id"
    return task


def _llm(*payloads):
    client = Mock()
    client.chat.completions.create.side_effect = [
        SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=json.dumps(p)))],
                        usage=None)
        for p in payloads
    ]
    return client


class DomainModelTests(unittest.TestCase):
    def test_normalization_repairs_structure(self):
        model = library_model()
        model["resources"].append(copy.deepcopy(model["resources"][0]))
        model["resources"][1]["parent"] = "Unknown"
        model["resources"][1]["operations"] = ["delete"]
        model["resources"][2]["fields"].append({**model["resources"][2]["fields"][0], "name": "title_id"})
        model["resources"][3]["fields"][0].update(type="reference", references="Nowhere")
        normalized = normalize_domain_model(model)
        names = [r["name"] for r in normalized["resources"]]
        self.assertEqual(len(names), len(set(names)))
        title = normalized["resources"][1]
        self.assertEqual(title["parent"], "")
        self.assertEqual(title["operations"], ["list", "create", "get", "delete"])
        self.assertNotIn("titleId", [f["name"] for f in normalized["resources"][2]["fields"]])
        self.assertEqual(normalized["resources"][3]["fields"][0]["type"], "string")

    def test_cycles_are_broken_and_list_responses_survive_renormalization(self):
        model = library_model()
        model["resources"][0]["parent"] = "Loan"
        normalized = normalize_domain_model(normalize_domain_model(model))
        by_name = {r["name"]: r for r in normalized["resources"]}
        self.assertFalse(by_name["Member"]["parent"] and by_name["Loan"]["parent"])
        search = next(a for a in normalized["actions"] if a["operation_id"] == "searchTitles")
        self.assertTrue(search["response_is_list"])

    def test_resource_names_never_collide_with_derived_schemas(self):
        model = library_model()
        model["resources"].append({**copy.deepcopy(model["resources"][3]), "name": "MemberUpdate", "plural": "member-news"})
        model["resources"].append({**copy.deepcopy(model["resources"][3]), "name": "ReturnLoanRequest", "plural": "returns"})
        model["resources"][0]["aliases"] = [{"name": "Branch", "plural": "x"}, {"name": "Patron", "plural": "patrons"}]
        normalized = normalize_domain_model(model)
        names = {r["name"] for r in normalized["resources"]}
        self.assertIn("MemberUpdateEntry", names)
        grammar = compile_grammar(normalized, random.Random(1), variants=3)
        validate_spec(fuzz_spec(grammar, random.Random(1)))
        schemas = {json.loads(n) for rule in grammar if rule.endswith(".schemas>")
                   for n in re.findall(r'("(?:\\.|[^"\\])*"):<', grammar[rule][0])}
        self.assertIn("ReturnLoanRequestBody", schemas)

    def test_sibling_segments_may_repeat_and_reference_names_end_with_id(self):
        model = library_model()
        model["resources"][5]["plural"] = "copies"
        model["actions"][0]["request_fields"][0]["name"] = "returnBranch"
        normalized = normalize_domain_model(model)
        self.assertEqual(normalized["resources"][5]["plural"], "copies")
        self.assertEqual(normalized["actions"][0]["request_fields"][0]["name"], "returnBranchId")
        grammar = compile_grammar(normalized)
        list_rules = {r for r in grammar if r.startswith("<v0.op-list")}
        self.assertEqual(len(list_rules), 6)


class DomainGrammarTests(unittest.TestCase):
    def test_grammar_is_valid(self):
        self.assertTrue(is_valid_grammar(GRAMMAR, supported_opts={"prob"}))

    def test_endpoints_are_selected_inside_the_grammar(self):
        grammar = compile_grammar(normalize_domain_model(library_model()), random.Random(1), target_paths=7)
        all_paths = set(grammar_paths(variant_grammar(grammar, 0)))
        rng, path_sets = random.Random(7), set()
        for _ in range(30):
            spec = fuzz_spec(grammar, rng)
            path_sets.add(frozenset(spec["paths"]))
            for path in spec["paths"]:
                parent = parent_path(path, all_paths)
                self.assertTrue(parent is None or parent in spec["paths"], path)
        self.assertGreater(len(path_sets), 20)

    def test_variants_change_style_and_names(self):
        model = normalize_domain_model(library_model())
        model["resources"][0]["aliases"] = [{"name": "Patron", "plural": "patrons"}]
        grammar = compile_grammar(model, random.Random(3), variants=6, target_paths=14)
        self.assertEqual(len(grammar["<start>"]), 6)
        rng, seen_paths = random.Random(1), set()
        for _ in range(40):
            spec, variant = fuzz_service(grammar, rng)
            validate_spec(spec)
            self.assertEqual(check_api_consistency(spec)["findings"], [])
            self.assertTrue(set(spec["paths"]) <= set(grammar_paths(variant_grammar(grammar, variant))))
            seen_paths |= set(spec["paths"])
        self.assertTrue(any(p.startswith("/patrons") for p in seen_paths))
        self.assertTrue(any("_id}" in p for p in seen_paths) or any("Id}" in p for p in seen_paths))

    def test_entropy_is_computed_exactly(self):
        toy = {"<start>": ["<a><a>"], "<a>": ["x", "y"]}
        self.assertEqual(grammar_entropy(toy), {"shannon_bits": 2.0, "structural_bits": 0.0, "log2_derivations": 2.0})
        weighted = {"<start>": [("x", {"prob": 0.5}), "y", "z"]}
        self.assertEqual(grammar_entropy(weighted)["shannon_bits"], 1.5)
        one = compile_grammar(normalize_domain_model(library_model()), random.Random(1), variants=1)
        four = compile_grammar(normalize_domain_model(library_model()), random.Random(1), variants=4)
        self.assertGreater(grammar_entropy(one)["structural_bits"], 5)
        self.assertGreater(grammar_entropy(four)["structural_bits"], grammar_entropy(one)["structural_bits"] + 1.5)
        diversity = spec_diversity([fuzz_spec(four, random.Random(i)) for i in range(10)])
        self.assertGreater(diversity["mean_jaccard_distance"], 0.3)

    def test_every_fuzzed_spec_is_valid_consistent_and_pruned(self):
        for seed in range(25):
            spec = _spec(seed)
            with self.subTest(seed=seed):
                validate_spec(spec)
                self.assertEqual(check_api_consistency(spec)["findings"], [])
                text = json.dumps(spec)
                for name in spec["components"]["schemas"]:
                    self.assertIn(f"#/components/schemas/{name}\"", text)

    def test_fuzzing_produces_diversity(self):
        specs = [_spec(seed) for seed in range(25)]
        list_shapes = {json.dumps(s["paths"]["/members"]["get"]["responses"]["200"]["content"]) for s in specs}
        self.assertGreaterEqual(len(list_shapes), 3)
        self.assertGreater(len({json.dumps(s["servers"]) for s in specs}), 5)
        self.assertGreater(len({json.dumps(s.get("security")) for s in specs}), 2)
        self.assertGreater(len({"delete" in s["paths"]["/members/{memberId}"] for s in specs}), 1)

    def test_pagination_parameters_match_envelope(self):
        for seed in range(25):
            operation = _spec(seed)["paths"]["/members"]["get"]
            names = {p["name"] for p in operation.get("parameters", [])}
            reference = json.dumps(operation["responses"]["200"])
            self.assertEqual("offset" in names, "MemberPage" in reference)
            self.assertEqual("cursor" in names, "MemberCursorPage" in reference)

    def test_api_styles_are_consistent(self):
        model = normalize_domain_model(library_model())
        model["style"] = {"case": "snake", "envelope": "data", "paging": "page"}
        grammar = compile_grammar(model, random.Random(1), target_paths=14)
        for seed in range(10):
            spec = _spec(seed, grammar, {"/members", "/members/{member_id}/loans"})
            validate_spec(spec)
            self.assertEqual(check_api_consistency(spec)["findings"], [])
            self.assertIn("/members/{member_id}/loans", spec["paths"])
            self.assertIn("due_date", spec["components"]["schemas"]["Loan"]["properties"])
            self.assertNotIn("dueDate", json.dumps(spec))
            page = spec["components"]["schemas"].get("MemberPage")
            if page:
                self.assertEqual(set(page["properties"]), {"data", "total_count", "page", "page_size"})


class PlanValidationTests(unittest.TestCase):
    def setUp(self):
        self.spec = _spec()
        self.specs = {"library": self.spec}
        self.task = _task_for(self.spec)

    def errors(self, task, specs=None):
        plan, errors = validate_plan(task, specs or self.specs)
        self.assertIsNone(plan)
        return " ".join(errors)

    def test_valid_plan_is_normalized(self):
        plan, errors = validate_plan(self.task, self.specs)
        self.assertEqual(errors, [])
        self.assertEqual([s["operation_id"] for s in plan["steps"]], ["listCopies", "createLoan", "renewLoan"])
        self.assertEqual(plan["services"], ["library"])
        self.assertEqual(plan["inputs"]["member_id"], "MEM-20417")

    def test_unknown_operation_or_service(self):
        self.task["steps"][2]["operation_id"] = "extendLoan"
        self.assertIn("does not exist in service 'library'", self.errors(self.task))
        task = _task_for(self.spec)
        task["steps"][0]["service"] = "pay"
        self.assertIn("does not exist in service 'pay'", self.errors(task))

    def test_missing_path_parameter_and_required_field(self):
        self.task["steps"][2]["arguments"].pop(0)
        self.task["steps"][1]["arguments"].pop(2)
        message = self.errors(self.task)
        self.assertIn("path parameter 'memberId'", message)
        self.assertIn("required body field 'dueDate'", message)

    def test_bad_response_path_and_forward_reference(self):
        self.task["steps"][2]["arguments"][1]["response_path"] = "loanNumber"
        self.task["steps"][1]["arguments"][1]["step_index"] = 2
        message = self.errors(self.task)
        self.assertIn("'loanNumber' does not exist", message)
        self.assertIn("earlier step", message)

    def test_schema_violations(self):
        self.task["inputs"][0]["value"] = "M-1"
        self.task["task"] = self.task["task"].replace("MEM-20417", "M-1")
        self.assertIn("does not match", self.errors(self.task))

    def test_invented_literal_is_rejected(self):
        self.task["steps"][1]["arguments"][2] = {**self.task["steps"][1]["arguments"][2], "source": "literal", "literal": "2025-06-30"}
        self.task["inputs"].pop(2)
        self.task["task"] = self.task["task"].replace("2025-05-02", "the end of the month")
        self.assertIn("literal '2025-06-30' for 'dueDate' is not stated", self.errors(self.task))

    def test_value_must_appear_in_task_text(self):
        self.task["task"] = self.task["task"].replace("2025-05-02", "early May")
        self.assertIn("not stated verbatim", self.errors(self.task))

    def test_unused_read_is_rejected(self):
        self.task["steps"][1]["arguments"][1] = {**self.task["steps"][1]["arguments"][1], "source": "literal", "literal": 4711}
        self.task["task"] += " Use copy 4711."
        self.assertIn("never used", self.errors(self.task))

    def test_paging_parameters_are_not_part_of_tasks(self):
        spec = next(s for s in map(_spec, range(50))
                    if "limit" in json.dumps(s["paths"]["/titles/{titleId}/copies"]["get"].get("parameters")))
        task = _task_for(spec)
        task["steps"][0]["arguments"].append({**task["steps"][0]["arguments"][1], "name": "limit", "literal": 5})
        task["task"] += " Look at 5 copies."
        self.assertIn("paging parameter 'limit'", self.errors(task, {"library": spec}))

    def test_read_that_only_echoes_a_known_identifier_is_rejected(self):
        specs = {"library": self.spec, "pay": _spec(1, PAY_GRAMMAR)}
        task = late_fee_task()
        task["steps"][1]["arguments"][0] = {**task["steps"][1]["arguments"][0], "source": "literal",
                                            "step_index": -1, "literal": 4.5}
        task["task"] = task["task"].replace("the late fee", "4.5")
        self.assertIn("already known as input loan_id", self.errors(task, specs))

    def test_enum_value_may_flow_into_free_text_field(self):
        specs = {"library": self.spec, "pay": _spec(1, PAY_GRAMMAR)}
        task = late_fee_task()
        task["steps"][1]["arguments"][2]["response_path"] = "status"
        plan, errors = validate_plan(task, specs)
        self.assertEqual(errors, [])

    def test_cross_service_plan(self):
        specs = {"library": self.spec, "pay": _spec(1, PAY_GRAMMAR)}
        plan, errors = validate_plan(late_fee_task(), specs)
        self.assertEqual(errors, [])
        self.assertEqual(plan["services"], ["library", "pay"])
        task = late_fee_task()
        task["steps"][1]["arguments"][0]["response_path"] = "dueDate"
        self.assertIn("expects ['number']", self.errors(task, specs))

    def test_identifier_format_of_passed_values_must_match(self):
        self.task["steps"][2]["arguments"][0] = {**self.task["steps"][2]["arguments"][0], "source": "step",
                                                 "input_name": "", "step_index": 1, "response_path": "id"}
        self.assertIn("'memberId' requires pattern", self.errors(self.task))

    def test_required_services_and_assignments(self):
        from step3_tasks_and_plans import service_assignments
        self.assertEqual(service_assignments(["a", "b", "c"], 4), [["a", "b", "c"], ["a", "b"], [], []])
        self.assertEqual(service_assignments(["a", "b", "c"], 6, 0.85),
                         [["a", "b", "c"], ["a", "b"], ["a", "c"], ["b", "c"], ["a", "b", "c"], ["a", "b"]])
        self.assertEqual(service_assignments(["a", "b"], 3, 0.85), [["a", "b"]] * 3)
        self.assertEqual(service_assignments(["a"], 2), [[], []])
        specs = {"library": self.spec, "pay": _spec(1, PAY_GRAMMAR)}
        _, errors = validate_plan(_task_for(self.spec), specs, ["library", "pay"])
        self.assertIn("must combine the services ['library', 'pay']; ['pay'] not used", " ".join(errors))
        self.assertEqual(validate_plan(late_fee_task(), specs, ["library", "pay"])[1], [])

    def test_literal_segment_beats_parameter_in_path_matching(self):
        from check_code import _match_paths
        self.assertEqual(_match_paths("{}/titles/search", ["/titles/{titleId}", "/titles/search"]),
                         ["/titles/search", "/titles/{titleId}"])

    def _renew_task(self):
        def arg(location, name, source, input_name="", step_index=-1, response_path=""):
            return {"location": location, "name": name, "source": source, "input_name": input_name,
                    "step_index": step_index, "response_path": response_path, "literal": None}
        return {"task": "Renew loan 3f6c2a1e-1a2b-4b7d-9a1c-00000000beef of member MEM-20417 and show the updated loan.",
                "inputs": [{"name": "member_id", "description": "", "value": "MEM-20417"},
                           {"name": "loan_id", "description": "", "value": "3f6c2a1e-1a2b-4b7d-9a1c-00000000beef"}],
                "steps": [{"service": "library", "operation_id": "renewLoan", "purpose": "renew",
                           "arguments": [arg("path", "memberId", "input", "member_id"),
                                         arg("path", "loanId", "input", "loan_id")]},
                          {"service": "library", "operation_id": "getLoan", "purpose": "show",
                           "arguments": [arg("path", "memberId", "input", "member_id"),
                                         arg("path", "loanId", "step", step_index=0, response_path="id")]}]}

    @staticmethod
    def _verdict(index, ok=True):
        return {"index": index, "sensible": True, "achieves_goal": ok, "minimal": True, "values_correct": True,
                "issues": [] if ok else ["renews instead of borrowing"]}

    def test_stages_repair_and_drop_duplicates(self):
        broken = copy.deepcopy(self.task)
        broken["steps"][2]["operation_id"] = "extendLoan"
        duplicate = _task_for(self.spec)
        duplicate["task"] = duplicate["task"].replace("right away", "immediately")
        steps = [{"service": "library", "operation_id": s} for s in ("listCopies", "createLoan", "renewLoan")]
        client = _llm({"tasks": [broken, duplicate]}, {"tasks": [self.task]},
                      {"verdicts": [self._verdict(0)]}, {"solutions": [{"index": 0, "steps": steps}]})
        plans, report = generate_tasks(self.specs, 2, client=client, log=lambda *_: None)
        self.assertEqual([p["task"] for p in plans], [self.task["task"]])
        self.assertEqual(report["repaired"], 1)
        self.assertEqual([r["stage"] for r in report["rejected"]], ["3_duplicate"])
        self.assertEqual(client.chat.completions.create.call_count, 4)

    def test_sense_review_and_independent_solver_reject(self):
        renew = self._renew_task()
        client = _llm({"tasks": [self.task, renew]},
                      {"verdicts": [self._verdict(0), self._verdict(1, ok=False)]},
                      {"solutions": [{"index": 0, "steps": [{"service": "library", "operation_id": "createLoan"}]}]})
        plans, report = generate_tasks(self.specs, 2, client=client, log=lambda *_: None)
        self.assertEqual(plans, [])
        stages = {r["stage"]: r["reasons"] for r in report["rejected"]}
        self.assertEqual(stages["4_sense"][0], "achieves_goal failed")
        self.assertIn("differs from plan", stages["5_unambiguity"][0])


class TaskGrammarTests(unittest.TestCase):
    def setUp(self):
        self.spec = _spec()
        self.plan, errors = validate_plan(_task_for(self.spec), {"library": self.spec})
        self.assertEqual(errors, [])
        self.grammar = build_task_grammar({"library": GRAMMAR}, {"library": self.spec}, self.plan, distractors=4)

    def test_samples_are_valid_task_solving_compositions(self):
        rng = random.Random(5)
        sizes, codes = set(), set()
        source_ops = operation_index(self.spec)
        for _ in range(25):
            sample = fuzz_task_sample(self.grammar, self.plan, rng)
            spec = sample["specs"]["library"]
            sizes.add(len(spec["paths"]))
            codes.add(sample["code"])
            sample_ops = operation_index(spec)
            for step in self.plan["steps"]:
                pinned = dict(source_ops[step["operation_id"]], summary="")
                self.assertEqual(dict(sample_ops[step["operation_id"]], summary=""), pinned)
        self.assertGreater(len(sizes), 2)
        self.assertGreater(len(codes), 5)

    def test_json_round_trip_keeps_probabilities(self):
        restored = grammar_from_json(json.loads(json.dumps(grammar_to_json(self.grammar))))
        self.assertEqual(restored, self.grammar)

    def test_independent_reads_can_be_reordered_but_mutations_cannot(self):
        plan = copy.deepcopy(self.plan)
        self.assertEqual(valid_orderings(plan), [(0, 1, 2)])
        read = copy.deepcopy(plan["steps"][0])
        plan["steps"] = [read, copy.deepcopy(read), plan["steps"][1]]
        plan["steps"][2]["arguments"]["body"]["copyId"] = {"source": "step", "step": 1, "path": ["items", 0, "id"]}
        self.assertEqual(valid_orderings(plan), [(0, 1, 2), (1, 0, 2)])

    def test_empty_body_without_required_fields_is_sent_as_json(self):
        plan = copy.deepcopy(self.plan)
        plan["steps"][2]["has_body"] = True
        grammar = build_task_grammar({"library": GRAMMAR}, {"library": self.spec}, plan)
        self.assertTrue(any("json={}" in code for code in grammar["<task-step-session-semantic-2>"]))

    def test_code_styles_can_be_restricted(self):
        grammar = build_task_grammar({"library": GRAMMAR}, {"library": self.spec}, self.plan, styles=("httpx",))
        for seed in range(5):
            self.assertIn("httpx.Client", json.loads(fuzz(grammar, rng=random.Random(seed)))["code"])

    def test_execution_check_detects_wrong_values_and_calls(self):
        sample = fuzz_task_sample(self.grammar, self.plan, random.Random(2))
        code, specs = sample["code"], sample["specs"]
        self.assertTrue(execute_composition(code, specs, self.plan)["passed"])
        wrong_input = code.replace("due_date}", "title_id}").replace('"dueDate": due_date', '"dueDate": title_id')
        self.assertIn("body", execute_composition(wrong_input, specs, self.plan)["errors"][0])
        wrong_flow = re.sub(r"\['id'\]", "['dueDate']", code, count=1)
        self.assertFalse(execute_composition(wrong_flow, specs, self.plan)["passed"])
        extra = code.replace("    return", "    requests.get('https://library.mock.test/branches')\n    return", 1)
        self.assertFalse(execute_composition("import requests\n" + extra, specs, self.plan)["passed"])
        handled = ("import requests\n" + code + "\ntry:\n    pass\n"
                   "except (requests.exceptions.RequestException, requests.HTTPError):\n    pass\n"
                   "assert issubclass(requests.exceptions.HTTPError, requests.RequestException)\n")
        self.assertTrue(execute_composition(handled, specs, self.plan)["passed"])
        generic = re.sub(r"requests\.(get|post|put|patch|delete)\(", lambda m: f'requests.request("{m.group(1).upper()}", ', code)
        generic = re.sub(r"session\.(get|post|put|patch|delete)\(", lambda m: f'session.request("{m.group(1).upper()}", ', generic)
        self.assertTrue(execute_composition(generic, specs, self.plan)["passed"])
        with_client = ("import httpx\n\ndef run(**kwargs):\n"
                       "    with httpx.Client(base_url='https://library.mock.test') as client:\n"
                       "        return client.request('GET', '/branches')\n")
        self.assertIn("no pending planned step", execute_composition(with_client, specs, self.plan)["errors"][0])
        caught = re.sub(r"(def run\(.*\):\n)", r"\1    try:\n        requests.get('https://library.mock.test/branches')\n"
                        r"    except Exception:\n        pass\n", code, count=1)
        self.assertIn("no pending planned step", execute_composition("import requests\n" + caught, specs, self.plan)["errors"][0])

    def test_namespace_prefixes_every_nonterminal(self):
        renamed = namespace({"<start>": ["<a>x"], "<a>": [("<b>", {"prob": 1.0})], "<b>": ["y"]}, "shop")
        self.assertEqual(renamed, {"<shop.start>": ["<shop.a>x"], "<shop.a>": [("<shop.b>", {"prob": 1.0})],
                                   "<shop.b>": ["y"]})


class MultiServiceTests(unittest.TestCase):
    def setUp(self):
        self.specs = {"library": _spec(), "pay": _spec(1, PAY_GRAMMAR)}
        self.plan, errors = validate_plan(late_fee_task(), self.specs)
        self.assertEqual(errors, [])
        self.grammars = {"library": GRAMMAR, "pay": PAY_GRAMMAR}

    def test_cross_service_samples(self):
        grammar = build_task_grammar(self.grammars, self.specs, self.plan, distractors=3)
        rng = random.Random(4)
        for _ in range(20):
            sample = fuzz_task_sample(grammar, self.plan, rng)
            self.assertEqual(set(sample["specs"]), {"library", "pay"})
            self.assertEqual([s["service"] for s in sample["sequence"]], ["library", "pay", "pay"])
            self.assertIn("def run(library_url: str, pay_url: str, member_id: str, loan_id: str)", sample["code"])

    def test_unused_service_is_a_complete_distractor_api(self):
        plan = copy.deepcopy(self.plan)
        plan["steps"] = plan["steps"][:1] + [copy.deepcopy(plan["steps"][0])]
        plan["steps"][1]["arguments"]["path"]["loanId"] = {"source": "step", "step": 0, "path": ["id"]}
        plan["services"] = ["library"]
        grammar = build_task_grammar(self.grammars, self.specs, plan)
        sample = fuzz_task_sample(grammar, plan, random.Random(1))
        self.assertTrue(set(self.specs["pay"]["paths"]) <= set(sample["specs"]["pay"]["paths"]))
        self.assertIn("def run(base_url: str", sample["code"])

    def test_validator_attributes_calls_to_services(self):
        specs = {"shop": _spec(2), "library": _spec(3)}
        code = ("import httpx\n"
                "def run(shop_url, library_url, m):\n"
                "    with httpx.Client(base_url=shop_url) as shop_client, httpx.Client(base_url=library_url) as library_client:\n"
                "        shop_client.get(f'/members/{m}')\n"
                "        library_client.get(f'/members/{m}')\n")
        expected = [{"service": "shop", "method": "GET", "path": "/members/{memberId}"},
                    {"service": "library", "method": "GET", "path": "/members/{memberId}"}]
        report = validate_composition(code, specs, expected)
        self.assertTrue(report["exact_sequence"], report)
        self.assertEqual(report["warnings"], [])
        self.assertFalse(validate_composition(code, specs, list(reversed(expected)))["exact_sequence"])


class CompositionValidatorTests(unittest.TestCase):
    spec = _spec()
    expected = [{"method": "GET", "path": "/members/{memberId}"},
                {"method": "POST", "path": "/members/{memberId}/loans"}]

    def check(self, code):
        return validate_composition(code, self.spec, self.expected)

    def test_correct_code(self):
        report = self.check(
            "import requests\nBASE='https://x/v1'\n"
            "def run(m):\n"
            "    member = requests.get(f'{BASE}/members/{m}').json()\n"
            "    return requests.post(BASE + f'/members/{member[\"id\"]}/loans', json={'copyId': 1, 'dueDate': '2025-01-01'})\n")
        self.assertTrue(report["structurally_valid"], report["errors"])
        self.assertTrue(report["exact_sequence"])
        self.assertEqual(report["endpoint_f1"], 1.0)

    def test_errors_are_reported(self):
        report = self.check(
            "import httpx\n"
            "def run(c, m):\n"
            "    c.post(f'/members/{m}/loans', json={'dueDate': '2025-01-01', 'fee': 3, 'color': 'red'})\n"
            "    c.get('/members/{m}/borrowings')\n")
        message = " ".join(report["errors"])
        self.assertIn("required body field 'copyId'", message)
        self.assertIn("unknown body field 'fee'", message)
        self.assertIn("unknown body field 'color'", message)
        self.assertIn("matches no operation", message)
        self.assertFalse(report["structurally_valid"])
        self.assertEqual(report["endpoint_recall"], 0.5)

    def test_url_variables_are_resolved_and_dictionary_access_is_no_call(self):
        report = self.check(
            "import requests\n"
            "def run(base_url, m):\n"
            "    url = f'{base_url}/members/{m}'\n"
            "    member = requests.get(url).json()\n"
            "    if not member.get('id'):\n"
            "        return None\n"
            "    url = f'{base_url}/members/{member.get(\"id\")}/loans'\n"
            "    return requests.post(url, json={'copyId': 1, 'dueDate': '2025-01-01'})\n")
        self.assertTrue(report["structurally_valid"], report["errors"])
        self.assertTrue(report["exact_sequence"])
        self.assertEqual([call["path"] for call in report["calls"]], ["/members/{memberId}", "/members/{memberId}/loans"])

    def test_syntax_error(self):
        report = self.check("def run(:\n")
        self.assertFalse(report["syntax_valid"])
        self.assertEqual(report["endpoint_f1"], 0.0)


class InfrastructureTests(unittest.TestCase):
    def test_llm_calls_are_logged(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "llm_log.jsonl"
            llm_client.set_log_file(log)
            try:
                llm_client.structured_completion("sys", "user", {"type": "object"}, "probe", client=_llm({"ok": True}))
            finally:
                llm_client.set_log_file(None)
            entry = json.loads(log.read_text())
            self.assertEqual((entry["name"], entry["user"], json.loads(entry["response"])), ("probe", "user", {"ok": True}))

    def _fake_run(self, root: Path) -> Path:
        eco = root / "run_fixture" / "eco1_library_with_payments"
        specs = {"library": _spec(), "pay": _spec(1, PAY_GRAMMAR)}
        models = {"library": normalize_domain_model(library_model()), "pay": normalize_domain_model(payments_model())}
        info = {"scenario": "library with payments", "description": "", "services": [
            {"key": k, "name": k, "domain": models[k]["domain"], "responsibilities": "", "interactions": []} for k in models]}
        files = {"ecosystem.json": info,
                 "tasks/set1_task1/plan.json": validate_plan(late_fee_task(), specs)[0],
                 "tasks/set1_task2/plan.json": validate_plan(_task_for(specs["library"]), specs)[0]}
        for key in models:
            files[f"services/{key}/domain_model.json"] = models[key]
            files[f"services/{key}/grammar.json"] = grammar_to_json({"library": GRAMMAR, "pay": PAY_GRAMMAR}[key])
            files[f"sets/set_1/{key}.json"] = specs[key]
        files["sets/set_1/variants.json"] = {"library": 0, "pay": 0}
        for name, data in files.items():
            (eco / name).parent.mkdir(parents=True, exist_ok=True)
            (eco / name).write_text(json.dumps(data))
        return eco.parent

    def test_task_without_valid_sample_is_dropped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self._fake_run(root)
            plan_file = next(source.glob("eco*/tasks/set1_task1/plan.json"))
            plan = json.loads(plan_file.read_text())
            plan["inputs"]["member_id"] = "not-a-member-id"
            plan_file.write_text(json.dumps(plan))
            with redirect_stdout(StringIO()):
                run = main(["--reuse", str(source), "--out", str(root / "out"), "--samples-per-task", "2", "--seed", "1"])
            stats = json.loads((run / "stats.json").read_text())
            self.assertEqual(stats["tasks"], 1)
            self.assertEqual(stats["tasks_rejected_6_execution"], 1)
            self.assertFalse(any(run.glob("eco*/tasks/set1_task1")))
            report = json.loads(next(run.glob("reports/*_rejected_tasks.json")).read_text())
            self.assertEqual(report[0]["stage"], "6_execution")

    def test_reuse_rebuilds_dataset_and_export_without_llm(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with redirect_stdout(StringIO()):
                run = main(["--reuse", str(self._fake_run(root)), "--out", str(root / "out"),
                            "--samples-per-task", "4", "--seed", "1"])
                export_file = export(run, "code", "compact")
            stats = json.loads((run / "stats.json").read_text())
            self.assertEqual((stats["tasks"], stats["cross_service_tasks"]), (2, 1))
            for task_dir in run.glob("eco*/tasks/*"):
                self.assertEqual({f.name for f in task_dir.iterdir()},
                                 {"plan.json", "task_grammar.json", "example_sample.json"})
            self.assertEqual(stats.get("samples_rejected", 0), 0)
            rows = [json.loads(line) for line in (run / "samples.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), stats["samples"])
            self.assertTrue(all(validate_composition(r["code"], r["specs"], r["sequence"])["exact_sequence"] for r in rows))
            for row in rows:
                for spec in row["specs"].values():
                    self.assertEqual(prune_unused_components(spec), spec)
            records = [json.loads(line) for line in export_file.read_text().splitlines()]
            self.assertEqual(len(records), len(rows))
            self.assertIn("SIGNATURE: run(", records[0]["messages"][1]["content"])
            self.assertEqual(records[0]["messages"][2]["role"], "assistant")


class TaskKindTest(unittest.TestCase):

    @staticmethod
    def step(method, path, query=None, body=None):
        return {"service": "shop", "operation_id": "op", "method": method, "path": path,
                "arguments": {"path": {}, "query": query or {}, "body": body or {}}}

    def test_kind_shares(self):
        from step3_tasks_and_plans import task_kinds
        self.assertEqual(task_kinds(6, 1 / 3, 1 / 6), ["lookup", "lookup", "abstract", "standard", "standard", "standard"])
        self.assertEqual(task_kinds(3), ["standard"] * 3)

    def test_lookup_requires_filtered_list_whose_result_is_used(self):
        from step3_tasks_and_plans import check_kind
        lookup = self.step("get", "/customers", query={"email": {"source": "input", "input": "email"}})
        use = self.step("post", "/orders", body={"customerId": {"source": "step", "step": 0, "path": ["items", 0, "id"]}})
        self.assertEqual(check_kind({"inputs": {"email": "a@b.c"}, "steps": [lookup, use]}, "lookup"), [])
        unfiltered = self.step("get", "/customers")
        self.assertTrue(check_kind({"inputs": {}, "steps": [unfiltered, use]}, "lookup"))
        by_id = self.step("get", "/customers/{customerId}", query={"email": {"source": "input", "input": "email"}})
        self.assertTrue(check_kind({"inputs": {}, "steps": [by_id, use]}, "lookup"))
        unused = self.step("post", "/orders", body={"note": {"source": "literal", "value": "x"}})
        self.assertTrue(check_kind({"inputs": {}, "steps": [lookup, unused]}, "lookup"))

    def test_abstract_allows_only_status_like_literals(self):
        from step3_tasks_and_plans import check_kind
        first = self.step("get", "/incidents", query={"status": {"source": "literal", "value": "open"}})
        then = self.step("post", "/incidents/{incidentId}/escalate")
        self.assertEqual(check_kind({"inputs": {}, "steps": [first, then]}, "abstract"), [])
        self.assertTrue(check_kind({"inputs": {"team": "X"}, "steps": [first, then]}, "abstract"))
        dated = self.step("get", "/incidents", query={"since": {"source": "literal", "value": "2026-01-01"}})
        self.assertTrue(check_kind({"inputs": {}, "steps": [dated, then]}, "abstract"))
        self.assertEqual(check_kind({"inputs": {"team": "X"}, "steps": [first, then]}, "standard"), [])


if __name__ == "__main__":
    unittest.main()
