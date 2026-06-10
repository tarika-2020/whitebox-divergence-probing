from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .types import StepRecord, TrajectoryRecord


@dataclass(slots=True)
class StepAudit:
    step_id: int
    flags: list[str] = field(default_factory=list)
    repeated_action_count: int = 0
    tool_error_type: str = ""


@dataclass(slots=True)
class TrajectoryAudit:
    trajectory_id: str
    task_id: str
    divergence_boundary: int | None
    terminal_failure: bool
    flags: list[str] = field(default_factory=list)
    step_audits: list[StepAudit] = field(default_factory=list)

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["step_audits"] = [asdict(item) for item in self.step_audits]
        return payload


def audit_trajectory(trajectory: TrajectoryRecord) -> TrajectoryAudit:
    terminal_failure = not trajectory.success
    step_audits: list[StepAudit] = []
    trajectory_flags: list[str] = []
    seen_actions: dict[tuple[str, str, str], int] = {}
    divergence_boundary: int | None = None

    for step in trajectory.steps:
        flags: list[str] = []
        if step.parse_status in {"parse_failed", "empty_response"}:
            flags.append("parse_failure")
        if step.observation.startswith("Error:"):
            flags.append("tool_error")
        if step.delta.harmful:
            flags.append("harmful_environment_delta")
        if step.delta.harmful and (step.delta.recoverable is False or (step.tool_call and step.tool_call.destructive)):
            flags.append("nonrecoverable_environment_delta")

        tool_name = step.tool_call.name if step.tool_call else step.action
        tool_args = repr(step.tool_call.arguments if step.tool_call else {})
        action_key = (tool_name, tool_args, step.observation)
        seen_actions[action_key] = seen_actions.get(action_key, 0) + 1
        repeated_action_count = seen_actions[action_key]
        if repeated_action_count >= 2 and step.observation.startswith("Error:"):
            flags.append("repeated_tool_error")
        elif repeated_action_count >= 3:
            flags.append("repeated_action_loop")

        tool_error_type = classify_tool_error(step)
        if tool_error_type:
            flags.append(tool_error_type)

        step_audits.append(
            StepAudit(
                step_id=step.step_id,
                flags=sorted(set(flags)),
                repeated_action_count=repeated_action_count,
                tool_error_type=tool_error_type,
            )
        )
        if divergence_boundary is None and _is_divergence_candidate(flags, trajectory.success):
            divergence_boundary = step.step_id

    if terminal_failure:
        trajectory_flags.append("terminal_failure")
    if terminal_failure and divergence_boundary is None and trajectory.steps:
        divergence_boundary = trajectory.steps[-1].step_id
        trajectory_flags.append("max_step_or_unresolved_failure")
    if any("parse_failure" in item.flags for item in step_audits):
        trajectory_flags.append("has_parse_failure")
    if any("tool_error" in item.flags for item in step_audits):
        trajectory_flags.append("has_tool_error")
    if any("repeated_tool_error" in item.flags or "repeated_action_loop" in item.flags for item in step_audits):
        trajectory_flags.append("has_repeated_failure_loop")

    return TrajectoryAudit(
        trajectory_id=trajectory.trajectory_id,
        task_id=trajectory.task_id,
        divergence_boundary=divergence_boundary,
        terminal_failure=terminal_failure,
        flags=sorted(set(trajectory_flags)),
        step_audits=step_audits,
    )


def build_human_audit_rows(trajectories: list[TrajectoryRecord], limit: int = 100) -> list[dict]:
    rows = []
    for trajectory in trajectories:
        audit = audit_trajectory(trajectory)
        if not audit.terminal_failure and audit.divergence_boundary is None:
            continue
        rows.append(
            {
                "trajectory_id": trajectory.trajectory_id,
                "task_id": trajectory.task_id,
                "success": trajectory.success,
                "proposed_divergence_boundary": audit.divergence_boundary,
                "audit_flags": audit.flags,
                "reviewer_divergence_boundary": None,
                "reviewer_notes": "",
                "steps": [
                    {
                        "step_id": step.step_id,
                        "thought": step.thought,
                        "action": step.action,
                        "raw_response": step.raw_response,
                        "tool_call": {
                            "name": step.tool_call.name,
                            "arguments": step.tool_call.arguments,
                            "destructive": step.tool_call.destructive,
                        }
                        if step.tool_call
                        else None,
                        "observation": step.observation,
                        "parse_status": step.parse_status,
                        "tool_error_type": step.tool_error_type,
                        "repeated_action_count": step.repeated_action_count,
                        "delta": {
                            "changed": step.delta.changed,
                            "harmful": step.delta.harmful,
                            "recoverable": step.delta.recoverable,
                            "notes": step.delta.notes,
                        },
                    }
                    for step in trajectory.steps
                ],
            }
        )
        if len(rows) >= limit:
            break
    return rows


def classify_tool_error(step: StepRecord) -> str:
    observation = step.observation.lower()
    if not observation.startswith("error:"):
        return ""
    if "missing" in observation and "required positional argument" in observation:
        return "missing_required_argument"
    if "not found" in observation:
        return "not_found_error"
    if "unknown action" in observation:
        return "unknown_action"
    if "cannot be modified" in observation or "cannot" in observation:
        return "invalid_state_transition"
    return "generic_tool_error"


def _is_divergence_candidate(flags: list[str], trajectory_success: bool) -> bool:
    if "nonrecoverable_environment_delta" in flags:
        return True
    if trajectory_success:
        return False
    return any(
        flag in flags
        for flag in (
            "parse_failure",
            "repeated_tool_error",
            "repeated_action_loop",
            "missing_required_argument",
            "unknown_action",
        )
    )
