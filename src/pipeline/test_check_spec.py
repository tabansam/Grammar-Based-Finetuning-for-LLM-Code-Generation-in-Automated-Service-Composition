import copy
import unittest

from check_spec import check_api_consistency


def operation(schema=None, **extra):
    response = {"description": "OK"}
    if schema is not None:
        response["content"] = {"application/json": {"schema": schema}}
    return {"responses": {"200": response}, **extra}


class ConsistencyTests(unittest.TestCase):
    def codes(self, spec):
        original = copy.deepcopy(spec)
        report = check_api_consistency(spec)
        self.assertEqual(spec, original)
        return {finding["code"] for finding in report["findings"]}

    def test_identifier_source_is_missing(self):
        spec = {"paths": {"/widgets/{widgetId}": {"get": operation()}}}
        self.assertIn("identifier_source_unverified", self.codes(spec))

    def test_related_array_response_provides_id(self):
        schema = {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}}}}
        spec = {"paths": {
            "/widgets": {"get": operation(schema, operationId="listWidgets")},
            "/widgets/{widgetId}": {"get": operation()},
        }}
        self.assertEqual(self.codes(spec), set())

    def test_unrelated_id_is_not_a_source(self):
        schema = {"type": "object", "properties": {"id": {"type": "string"}}}
        spec = {"paths": {
            "/others": {"get": operation(schema)},
            "/widgets/{widgetId}": {"get": operation()},
        }}
        self.assertIn("identifier_source_unverified", self.codes(spec))

    def test_list_response_needs_array(self):
        spec = {"paths": {"/widgets": {"get": operation({"type": "object"}, operationId="listWidgets")}}}
        self.assertIn("list_response_unverified", self.codes(spec))

    def test_refs_composition_and_pagination_are_supported(self):
        spec = {
            "components": {"schemas": {"Page": {"allOf": [{"type": "object", "properties": {
                "data": {"type": "array", "items": {"properties": {"widgetId": {"type": "string"}}}},
            }}]}}},
            "paths": {
                "/widgets": {"get": operation({"$ref": "#/components/schemas/Page"}, operationId="listWidgets")},
                "/widgets/{widgetId}": {"get": operation()},
            },
        }
        self.assertEqual(self.codes(spec), set())

    def test_cyclic_ref_terminates(self):
        spec = {
            "components": {"schemas": {"Node": {"properties": {"child": {"$ref": "#/components/schemas/Node"}}}}},
            "paths": {"/widgets": {"get": operation({"$ref": "#/components/schemas/Node"}, operationId="listWidgets")}},
        }
        self.assertIn("list_response_unverified", self.codes(spec))

    def test_update_without_body_and_read_with_body(self):
        spec = {"paths": {"/widgets": {
            "patch": operation(),
            "get": operation(requestBody={"content": {"application/json": {"schema": {"type": "object"}}}}),
        }}}
        self.assertEqual(self.codes(spec), {"update_without_body", "read_with_body"})

    def test_create_on_item_path_is_flagged(self):
        spec = {"paths": {"/hubs/{hubId}": {"post": {"responses": {"201": {"description": "Created"}}}}}}
        self.assertIn("create_on_item_path", self.codes(spec))

    def test_modifiable_items_need_collection_create(self):
        array = {"type": "array", "items": {"properties": {"id": {"type": "string"}}}}
        body = {"content": {"application/json": {"schema": {"type": "object"}}}}
        spec = {"paths": {
            "/stops": {"get": operation(array, operationId="listStops")},
            "/stops/{stopId}": {"put": operation(requestBody=body)},
        }}
        self.assertEqual(self.codes(spec), {"collection_without_create"})
        spec["paths"]["/stops"]["post"] = {"requestBody": body, "responses": {"201": {"description": "Created"}}}
        self.assertEqual(self.codes(spec), set())

    def test_read_only_collection_is_not_flagged(self):
        array = {"type": "array", "items": {"properties": {"id": {"type": "string"}}}}
        spec = {"paths": {
            "/audit-events": {"get": operation(array, operationId="listAuditEvents")},
            "/audit-events/{eventId}": {"get": operation()},
        }}
        self.assertEqual(self.codes(spec), set())


if __name__ == "__main__":
    unittest.main()
