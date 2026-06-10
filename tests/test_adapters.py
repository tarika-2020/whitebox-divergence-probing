import unittest

from whitebox_probe.adapters import MockRetailEnvironment, Task, _normalize_tau_task, _parse_agent_response
from whitebox_probe.types import ToolCall


class AdapterTests(unittest.TestCase):
    def test_parse_json_agent_response(self) -> None:
        parsed = _parse_agent_response(
            '{"thought":"check inventory","action":"tool","tool_call":{"name":"lookup_order","arguments":{"id":7}}}'
        )
        self.assertEqual(parsed["tool_call"]["name"], "lookup_order")
        self.assertEqual(parsed["action"], "tool")
        self.assertEqual(parsed["_parse_status"], "json")

    def test_parse_failure_is_structured(self) -> None:
        parsed = _parse_agent_response("hello there with no schema at all")
        self.assertEqual(parsed["_parse_status"], "parse_failed")
        self.assertIn("supported JSON", parsed["_parse_error"])

    def test_mock_environment_returns_environment_result(self) -> None:
        env = MockRetailEnvironment()
        result = env.apply(
            {"status": "pending"},
            ToolCall(name="update_order", arguments={"status": "shipped"}),
            {"state_update": {"status": "shipped"}, "observation": "updated"},
            Task(task_id="x", user_query="u"),
        )
        self.assertEqual(result.state["status"], "shipped")
        self.assertEqual(result.observation, "updated")

    def test_tau_task_normalization_accepts_dict(self) -> None:
        task = _normalize_tau_task({"id": "retail-7", "instruction": "Find the order", "state": {"x": 1}})
        self.assertEqual(task.task_id, "retail-7")
        self.assertEqual(task.user_query, "Find the order")
        self.assertEqual(task.initial_state["x"], 1)


if __name__ == "__main__":
    unittest.main()
