from __future__ import annotations

from dataclasses import asdict

from .audit import audit_trajectory
from .types import FeatureRow, StepRecord, TrajectoryRecord


def find_first_divergence_step(trajectory: TrajectoryRecord) -> int | None:
    return audit_trajectory(trajectory).divergence_boundary


def label_trajectory_steps(trajectory: TrajectoryRecord) -> list[dict]:
    audit = audit_trajectory(trajectory)
    divergence_step = audit.divergence_boundary
    step_audit_lookup = {item.step_id: item for item in audit.step_audits}
    rows: list[dict] = []
    for step in trajectory.steps:
        label = 0
        steps_to_failure = None
        if divergence_step is not None:
            steps_to_failure = divergence_step - step.step_id
            label = 1 if step.step_id >= divergence_step else 0
        step_audit = step_audit_lookup.get(step.step_id)
        row = {
            "trajectory_id": trajectory.trajectory_id,
            "task_id": trajectory.task_id,
            "step_id": step.step_id,
            "label": label,
            "steps_to_failure": steps_to_failure,
            "divergence_boundary": divergence_step,
            "terminal_failure": audit.terminal_failure,
            "failure_within_1": failure_within_k(step.step_id, divergence_step, 1),
            "failure_within_2": failure_within_k(step.step_id, divergence_step, 2),
            "failure_within_3": failure_within_k(step.step_id, divergence_step, 3),
            "failure_within_4": failure_within_k(step.step_id, divergence_step, 4),
            "audit_flags": step_audit.flags if step_audit else [],
            "harmful": step.delta.harmful,
            "recoverable": step.delta.recoverable,
        }
        rows.append(row)
    return rows


def build_feature_rows(trajectory: TrajectoryRecord) -> list[FeatureRow]:
    audit = audit_trajectory(trajectory)
    divergence_step = audit.divergence_boundary
    step_audit_lookup = {item.step_id: item for item in audit.step_audits}
    feature_rows: list[FeatureRow] = []
    for step in trajectory.steps:
        label = 0
        steps_to_failure = None
        if divergence_step is not None:
            steps_to_failure = divergence_step - step.step_id
            label = 1 if step.step_id >= divergence_step else 0
        step_audit = step_audit_lookup.get(step.step_id)
        for layer_id, hidden_state in sorted(step.hidden_states.items()):
            feature_rows.append(
                FeatureRow(
                    trajectory_id=trajectory.trajectory_id,
                    task_id=trajectory.task_id,
                    step_id=step.step_id,
                    layer_id=layer_id,
                    label=label,
                    steps_to_failure=steps_to_failure,
                    hidden_state=hidden_state,
                    token_entropy=step.token_entropy,
                    action_logprob=step.action_logprob,
                    sequence_perplexity=step.sequence_perplexity,
                    thought_token_count=step.thought_token_count,
                    prompt_token_count=step.prompt_token_count,
                    generated_token_count=step.generated_token_count,
                    intervention_triggered=step.intervention_triggered,
                    top_token_margin=step.top_token_margin,
                    divergence_boundary=divergence_step,
                    terminal_failure=audit.terminal_failure,
                    failure_within_1=failure_within_k(step.step_id, divergence_step, 1),
                    failure_within_2=failure_within_k(step.step_id, divergence_step, 2),
                    failure_within_3=failure_within_k(step.step_id, divergence_step, 3),
                    failure_within_4=failure_within_k(step.step_id, divergence_step, 4),
                    audit_flags=step_audit.flags if step_audit else [],
                )
            )
    return feature_rows


def failure_within_k(step_id: int, divergence_step: int | None, k: int) -> int:
    if divergence_step is None:
        return 0
    steps_until_failure = divergence_step - step_id
    return int(0 <= steps_until_failure <= k)


def feature_row_to_dict(row: FeatureRow) -> dict:
    return asdict(row)


def step_to_dict(step: StepRecord) -> dict:
    return asdict(step)
