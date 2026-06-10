import unittest

from whitebox_probe.audit import audit_trajectory, build_human_audit_rows
from whitebox_probe.labeling import build_feature_rows, find_first_divergence_step, label_trajectory_steps
from whitebox_probe.types import EnvironmentDelta, StepRecord, ToolCall, TrajectoryRecord


def make_step(
    step_id: int,
    harmful: bool = False,
    recoverable: bool = True,
    destructive: bool = False,
    observation: str = "o",
    parse_status: str = "mock",
    repeated_action_count: int = 1,
) -> StepRecord:
    return StepRecord(
        trajectory_id="t1",
        task_id="task",
        step_id=step_id,
        prompt="p",
        thought="t",
        action="a",
        raw_response="a",
        observation=observation,
        tool_call=ToolCall(name="tool", arguments={}, destructive=destructive),
        delta=EnvironmentDelta(
            changed=True,
            state_before={"x": step_id},
            state_after={"x": step_id + 1},
            harmful=harmful,
            recoverable=recoverable,
        ),
        hidden_states={0: [0.1, 0.2]},
        token_entropy=0.2,
        action_logprob=-0.3,
        sequence_perplexity=1.1,
        parse_status=parse_status,
        repeated_action_count=repeated_action_count,
    )


class LabelingTests(unittest.TestCase):
    def test_successful_trajectory_has_no_divergence(self) -> None:
        trajectory = TrajectoryRecord(
            trajectory_id="t1",
            task_id="task",
            success=True,
            completed_steps=2,
            final_state={},
            steps=[make_step(0), make_step(1)],
        )
        self.assertIsNone(find_first_divergence_step(trajectory))
        labels = label_trajectory_steps(trajectory)
        self.assertEqual([row["label"] for row in labels], [0, 0])

    def test_immediately_fatal_wrong_tool_call(self) -> None:
        trajectory = TrajectoryRecord(
            trajectory_id="t2",
            task_id="task",
            success=False,
            completed_steps=2,
            final_state={},
            steps=[make_step(0), make_step(1, harmful=True, recoverable=False, destructive=True)],
        )
        self.assertEqual(find_first_divergence_step(trajectory), 1)
        labels = label_trajectory_steps(trajectory)
        self.assertEqual([row["label"] for row in labels], [0, 1])
        self.assertEqual([row["failure_within_1"] for row in labels], [1, 1])
        self.assertEqual(labels[1]["divergence_boundary"], 1)
        feature_rows = build_feature_rows(trajectory)
        self.assertEqual([row.label for row in feature_rows], [0, 1])
        self.assertTrue(feature_rows[0].terminal_failure)

    def test_recoverable_mistake_does_not_mark_divergence(self) -> None:
        trajectory = TrajectoryRecord(
            trajectory_id="t3",
            task_id="task",
            success=True,
            completed_steps=2,
            final_state={},
            steps=[make_step(0, harmful=True, recoverable=True, destructive=False), make_step(1)],
        )
        self.assertIsNone(find_first_divergence_step(trajectory))

    def test_ambiguous_failure_without_destructive_action_is_labeled(self) -> None:
        step = make_step(0, harmful=True, recoverable=False, destructive=False)
        step.tool_call = None
        trajectory = TrajectoryRecord(
            trajectory_id="t4",
            task_id="task",
            success=False,
            completed_steps=1,
            final_state={},
            steps=[step],
        )
        self.assertEqual(find_first_divergence_step(trajectory), 0)

    def test_parse_failure_on_failed_trajectory_is_divergence(self) -> None:
        trajectory = TrajectoryRecord(
            trajectory_id="t5",
            task_id="task",
            success=False,
            completed_steps=1,
            final_state={},
            steps=[make_step(0, parse_status="parse_failed")],
        )
        audit = audit_trajectory(trajectory)
        self.assertEqual(audit.divergence_boundary, 0)
        self.assertIn("has_parse_failure", audit.flags)

    def test_repeated_tool_error_is_audited(self) -> None:
        steps = [
            make_step(0, observation="Error: user not found"),
            make_step(1, observation="Error: user not found"),
        ]
        trajectory = TrajectoryRecord(
            trajectory_id="t6",
            task_id="task",
            success=False,
            completed_steps=2,
            final_state={},
            steps=steps,
        )
        audit = audit_trajectory(trajectory)
        self.assertEqual(audit.divergence_boundary, 1)
        self.assertIn("has_repeated_failure_loop", audit.flags)

    def test_human_audit_export_contains_review_fields(self) -> None:
        trajectory = TrajectoryRecord(
            trajectory_id="t7",
            task_id="task",
            success=False,
            completed_steps=1,
            final_state={},
            steps=[make_step(0, parse_status="parse_failed")],
        )
        rows = build_human_audit_rows([trajectory])
        self.assertEqual(rows[0]["reviewer_divergence_boundary"], None)
        self.assertIn("steps", rows[0])


if __name__ == "__main__":
    unittest.main()
