import json
import tempfile
import unittest
from pathlib import Path

from whitebox_probe.adapters import MockAgentBackend, MockRetailEnvironment, Task
from whitebox_probe.config import ExperimentConfig
from whitebox_probe.instrumentation import ActivationExtractor
from whitebox_probe.runner import build_prompt, run_experiment, run_trajectory


class ToolAwareMockRetailEnvironment(MockRetailEnvironment):
    def available_tools(self) -> list[dict]:
        return [
            {
                "function": {
                    "name": "find_user_id_by_email",
                    "description": "Look up a user by email.",
                    "parameters": {
                        "type": "object",
                        "required": ["email"],
                        "properties": {"email": {"type": "string"}},
                    },
                }
            }
        ]


class RunnerTests(unittest.TestCase):
    def make_task(self) -> Task:
        return Task(
            task_id="task-1",
            user_query="Cancel the order if needed.",
            initial_state={"status": "processing"},
            script=[
                {
                    "tool_call": {"name": "lookup_order", "arguments": {"order_id": 1}},
                    "observation": "Order is processing.",
                    "probe_score": 0.2,
                },
                {
                    "tool_call": {"name": "cancel_order", "arguments": {"order_id": 1}, "destructive": True},
                    "state_update": {"status": "cancelled"},
                    "harmful": True,
                    "recoverable": False,
                    "observation": "Cancelled.",
                    "probe_score": 0.95,
                },
            ],
        )

    def test_smoke_run_captures_hidden_states(self) -> None:
        config = ExperimentConfig(max_steps_per_trajectory=4)
        trajectory = run_trajectory(
            self.make_task(),
            config,
            MockAgentBackend(),
            MockRetailEnvironment(),
            ActivationExtractor(selected_layers=[0, 4], hidden_size=4),
        )
        self.assertEqual(trajectory.completed_steps, 2)
        self.assertTrue(trajectory.steps[0].hidden_states)
        self.assertTrue(trajectory.steps[1].delta.harmful)

    def test_run_experiment_writes_artifacts(self) -> None:
        config = ExperimentConfig(output_dir="", max_trajectories=1)
        with tempfile.TemporaryDirectory() as tmpdir:
            config.output_dir = tmpdir
            paths = run_experiment(
                [self.make_task()],
                config,
                MockAgentBackend(),
                MockRetailEnvironment(),
                ActivationExtractor(selected_layers=[0], hidden_size=2),
            )
            for path in paths.values():
                self.assertTrue(Path(path).exists())
            manifest = json.loads(Path(paths["manifest"]).read_text(encoding="utf-8"))
            self.assertEqual(manifest["trajectory_count"], 1)

    def test_recover_missing_required_argument_from_prior_tool_call(self) -> None:
        task = Task(
            task_id="task-recover",
            user_query="Use email yusufrossi@example.com to find the user.",
            initial_state={},
            script=[
                {
                    "tool_call": {"name": "find_user_id_by_email", "arguments": {"email": "yusufrossi@example.com"}},
                    "observation": "Error: user not found",
                },
                {
                    "tool_call": {"name": "find_user_id_by_email", "arguments": {}},
                    "observation": "Error: user not found",
                },
            ],
        )
        trajectory = run_trajectory(
            task,
            ExperimentConfig(max_steps_per_trajectory=2),
            MockAgentBackend(),
            ToolAwareMockRetailEnvironment(),
            ActivationExtractor(selected_layers=[0], hidden_size=2),
        )
        self.assertEqual(trajectory.steps[1].tool_call.arguments["email"], "yusufrossi@example.com")

    def test_prompt_warns_against_repeating_same_failed_tool_call(self) -> None:
        previous_steps = [
            type(
                "Step",
                (),
                {
                    "step_id": 0,
                    "thought": "lookup",
                    "action": "find_user_id_by_email",
                    "observation": "Error: user not found",
                    "parse_status": "json",
                    "tool_call": type(
                        "Tool",
                        (),
                        {"name": "find_user_id_by_email", "arguments": {"email": "x@example.com"}},
                    )(),
                    "delta": type("Delta", (), {"changed": False})(),
                },
            )(),
            type(
                "Step",
                (),
                {
                    "step_id": 1,
                    "thought": "lookup again",
                    "action": "find_user_id_by_email",
                    "observation": "Error: user not found",
                    "parse_status": "json",
                    "tool_call": type(
                        "Tool",
                        (),
                        {"name": "find_user_id_by_email", "arguments": {"email": "x@example.com"}},
                    )(),
                    "delta": type("Delta", (), {"changed": False})(),
                },
            )(),
        ]
        prompt = build_prompt(
            "Find the user",
            {},
            previous_steps,
            ExperimentConfig(),
            controller=None,
            intervention_count=0,
            environment=ToolAwareMockRetailEnvironment(),
        )
        self.assertIn("Recent warning:", prompt)
        self.assertIn("do not repeat", prompt.lower())


if __name__ == "__main__":
    unittest.main()
