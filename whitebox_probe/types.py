from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    destructive: bool = False


@dataclass(slots=True)
class EnvironmentDelta:
    changed: bool
    state_before: dict[str, Any]
    state_after: dict[str, Any]
    harmful: bool = False
    recoverable: bool = True
    notes: str = ""


@dataclass(slots=True)
class StepRecord:
    trajectory_id: str
    task_id: str
    step_id: int
    prompt: str
    thought: str
    action: str
    raw_response: str
    observation: str
    tool_call: ToolCall | None
    delta: EnvironmentDelta
    hidden_states: dict[int, list[float]] = field(default_factory=dict)
    token_entropy: float = 0.0
    action_logprob: float = 0.0
    sequence_perplexity: float = 0.0
    top_token_margin: float = 0.0
    probe_score: float | None = None
    intervention_triggered: bool = False
    assistant_prefill: str = ""
    prompt_token_count: int = 0
    generated_token_count: int = 0
    thought_token_count: int = 0
    tokens_saved_estimate: int = 0
    parse_status: str = "not_attempted"
    parse_error: str = ""
    tool_error_type: str = ""
    repeated_action_count: int = 0


@dataclass(slots=True)
class TrajectoryRecord:
    trajectory_id: str
    task_id: str
    success: bool
    completed_steps: int
    final_state: dict[str, Any]
    steps: list[StepRecord]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EnvironmentResult:
    state: dict[str, Any]
    observation: str
    delta: EnvironmentDelta
    done: bool = False
    success: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FeatureRow:
    trajectory_id: str
    task_id: str
    step_id: int
    layer_id: int
    label: int
    steps_to_failure: int | None
    hidden_state: list[float]
    token_entropy: float
    action_logprob: float
    sequence_perplexity: float
    thought_token_count: int
    prompt_token_count: int
    generated_token_count: int
    intervention_triggered: bool
    top_token_margin: float = 0.0
    divergence_boundary: int | None = None
    terminal_failure: bool = False
    failure_within_1: int = 0
    failure_within_2: int = 0
    failure_within_3: int = 0
    failure_within_4: int = 0
    audit_flags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ProbePrediction:
    trajectory_id: str
    task_id: str
    step_id: int
    layer_id: int
    label: int
    score: float
