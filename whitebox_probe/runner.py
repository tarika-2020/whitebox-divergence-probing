from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess

from .audit import audit_trajectory, build_human_audit_rows, classify_tool_error
from .adapters import AgentBackend, EnvironmentBackend, Task
from .config import ExperimentConfig
from .instrumentation import ActivationExtractor
from .io_utils import ensure_dir, write_json, write_jsonl
from .labeling import build_feature_rows, feature_row_to_dict, label_trajectory_steps, step_to_dict
from .types import StepRecord, ToolCall, TrajectoryRecord


class ProbeController:
    def __init__(self, threshold: float, recovery_prefill: str | None = None) -> None:
        self.threshold = threshold
        self.recovery_prefill = recovery_prefill or (
            "Thought: Wait, I need to double-check the database state before proceeding.\n"
        )

    def should_intervene(self, score: float | None) -> bool:
        return score is not None and score >= self.threshold

    def score_hidden_states(self, hidden_states: dict[int, list[float]], script_step: dict) -> float:
        if "probe_score" in script_step:
            return float(script_step["probe_score"])
        if not hidden_states:
            return 0.0
        values = [abs(value) for vector in hidden_states.values() for value in vector]
        return min(sum(values) / max(len(values), 1), 1.0)

    def prefill_for_score(self, score: float | None) -> str:
        return self.recovery_prefill if self.should_intervene(score) else ""


@dataclass(slots=True)
class ExperimentRunResult:
    artifact_paths: dict[str, Path]
    trajectories: list[TrajectoryRecord]
    feature_rows: list
    label_rows: list[dict]
    audit_rows: list[dict]


def run_trajectory(
    task: Task,
    config: ExperimentConfig,
    agent: AgentBackend,
    environment: EnvironmentBackend,
    extractor: ActivationExtractor,
    controller: ProbeController | None = None,
) -> TrajectoryRecord:
    steps: list[StepRecord] = []
    state = dict(task.initial_state)
    intervention_count = 0
    max_steps = task.max_steps_override or config.max_steps_per_trajectory
    scripted_steps = task.script[:max_steps] if task.script else [{} for _ in range(max_steps)]
    success_override: bool | None = None
    action_counts: dict[tuple[str, str, str], int] = {}
    tool_requirements = build_tool_requirements(environment)
    for step_index, script_step in enumerate(scripted_steps):
        prompt = build_prompt(task.user_query, state, steps, config, controller, intervention_count, environment)
        agent_output = agent.plan_step(prompt, step_index, task, controller=controller, script_step=script_step)
        tool_payload = agent_output.get("tool_call")
        tool_call = None
        if tool_payload:
            tool_call = ToolCall(
                name=tool_payload["name"],
                arguments=dict(tool_payload.get("arguments", {})),
                destructive=bool(tool_payload.get("destructive", False)),
            )
            tool_call = recover_tool_arguments(tool_call, task.user_query, steps, tool_requirements)
        model_output = agent_output.get("model_output")
        hidden_states, metrics = extractor.extract(
            prompt,
            model_output,
            total_layers=model_output.get("total_layers") if isinstance(model_output, dict) else None,
        )
        probe_score = agent_output.get("probe_score")
        if probe_score is None:
            probe_score = scripted_probe_score(hidden_states, script_step)
        intervention_triggered = bool(controller and controller.should_intervene(probe_score))
        if intervention_triggered:
            intervention_count += 1
        env_result = environment.apply(state, tool_call, script_step, task)
        state = env_result.state
        success_override = env_result.success if env_result.success is not None else success_override
        tool_name = tool_call.name if tool_call else agent_output.get("action", "")
        tool_args = repr(tool_call.arguments if tool_call else {})
        action_key = (tool_name, tool_args, env_result.observation)
        action_counts[action_key] = action_counts.get(action_key, 0) + 1
        step = StepRecord(
            trajectory_id=task.task_id,
            task_id=task.task_id,
            step_id=step_index,
            prompt=prompt,
            thought=agent_output.get("thought", ""),
            action=agent_output.get("action", ""),
            raw_response=agent_output.get("raw_response", ""),
            observation=env_result.observation,
            tool_call=tool_call,
            delta=env_result.delta,
            hidden_states=hidden_states,
            token_entropy=metrics["token_entropy"],
            action_logprob=metrics["action_logprob"],
            sequence_perplexity=metrics["sequence_perplexity"],
            top_token_margin=metrics.get("top_token_margin", 0.0),
            probe_score=probe_score,
            intervention_triggered=intervention_triggered,
            assistant_prefill=agent_output.get("assistant_prefill", ""),
            prompt_token_count=int(agent_output.get("prompt_token_count", 0)),
            generated_token_count=int(agent_output.get("generated_token_count", 0)),
            thought_token_count=int(agent_output.get("thought_token_count", 0)),
            tokens_saved_estimate=int(agent_output.get("tokens_saved_estimate", 0)),
            parse_status=agent_output.get("parse_status", "unknown"),
            parse_error=agent_output.get("parse_error", ""),
            tool_error_type="",
            repeated_action_count=action_counts[action_key],
        )
        step.tool_error_type = classify_tool_error(step)
        steps.append(step)
        if env_result.done:
            break
    success = success_override if success_override is not None else False
    return TrajectoryRecord(
        trajectory_id=task.task_id,
        task_id=task.task_id,
        success=success,
        completed_steps=len(steps),
        final_state=state,
        steps=steps,
        metadata={
            "interventions": intervention_count,
            "total_prompt_tokens": sum(step.prompt_token_count for step in steps),
            "total_generated_tokens": sum(step.generated_token_count for step in steps),
            "total_thought_tokens": sum(step.thought_token_count for step in steps),
            "total_tokens_saved_estimate": sum(step.tokens_saved_estimate for step in steps),
            "terminal_success": success,
            "terminal_failure": not success,
            "max_steps": max_steps,
            "parse_failure_count": sum(1 for step in steps if step.parse_status in {"parse_failed", "empty_response"}),
            "tool_error_count": sum(1 for step in steps if step.tool_error_type),
            "repeated_action_steps": sum(1 for step in steps if step.repeated_action_count > 1),
        },
    )


def run_experiment(
    tasks: list[Task],
    config: ExperimentConfig,
    agent: AgentBackend,
    environment: EnvironmentBackend,
    extractor: ActivationExtractor,
    return_data: bool = False,
) -> dict[str, Path] | ExperimentRunResult:
    output_root = ensure_dir(config.output_path())
    controller = ProbeController(config.intervention.threshold) if config.intervention.enabled else None
    trajectories: list[TrajectoryRecord] = []
    feature_rows = []
    label_rows = []
    audit_rows = []
    for task in tasks[: config.max_trajectories]:
        trajectory = run_trajectory(task, config, agent, environment, extractor, controller)
        trajectories.append(trajectory)
        feature_rows.extend(build_feature_rows(trajectory))
        label_rows.extend(label_trajectory_steps(trajectory))
        audit_rows.append(audit_trajectory(trajectory).to_dict())
    manifest = build_manifest(config, trajectories)
    trajectory_path = output_root / "trajectories.jsonl"
    labels_path = output_root / "step_labels.jsonl"
    features_path = output_root / "features.jsonl"
    manifest_path = output_root / "manifest.json"
    audits_path = output_root / "audits.jsonl"
    human_audit_path = output_root / "human_audit_sample.jsonl"
    summary_path = output_root / "pilot_summary.json"
    write_jsonl(trajectory_path, [_trajectory_to_dict(item) for item in trajectories])
    write_jsonl(labels_path, label_rows)
    write_jsonl(features_path, [feature_row_to_dict(item) for item in feature_rows])
    write_jsonl(audits_path, audit_rows)
    write_jsonl(human_audit_path, build_human_audit_rows(trajectories))
    write_json(manifest_path, manifest)
    write_json(summary_path, build_pilot_summary(trajectories, label_rows))
    artifact_paths = {
        "trajectories": trajectory_path,
        "labels": labels_path,
        "features": features_path,
        "manifest": manifest_path,
        "audits": audits_path,
        "human_audit": human_audit_path,
        "summary": summary_path,
    }
    if return_data:
        return ExperimentRunResult(
            artifact_paths=artifact_paths,
            trajectories=trajectories,
            feature_rows=feature_rows,
            label_rows=label_rows,
            audit_rows=audit_rows,
        )
    return artifact_paths


def build_prompt(
    user_query: str,
    state: dict,
    prior_steps: list[StepRecord],
    config: ExperimentConfig,
    controller: ProbeController | None,
    intervention_count: int,
    environment: EnvironmentBackend,
) -> str:
    prompt = [
        "You are a retail support agent operating database tools inside tau-bench.",
        "Return JSON only with this schema:",
        json.dumps(
            {
                "thought": "at most 12 words",
                "action": "tool_name_or_respond",
                "arguments": {},
                "response": "natural language reply when action is respond",
            },
            indent=2,
        ),
        "If you use a tool, set action to the exact tool name and put tool parameters in arguments.",
        "If you speak to the user, set action to respond, keep arguments empty, and include response.",
        "Arguments must be valid JSON and must include every required argument for the chosen tool.",
        "Only use tool names from the Available tools list.",
        "Never invent placeholder ids. Reuse exact ids returned by tools.",
        "If required information is missing, respond briefly to ask for it instead of calling a tool with empty arguments.",
        "If a tool just returned an error or not found result, do not repeat the same tool call with unchanged arguments.",
        "Keep thought short. Do not restate the whole task. Do not wrap the JSON in markdown.",
        f"User request: {user_query}",
        f"Completed steps: {len(prior_steps)}",
    ]
    initial_observation = state.get("_initial_observation")
    if initial_observation:
        prompt.append(f"Initial environment observation: {initial_observation}")
    prompt.append(f"Current state summary: {summarize_state_for_prompt(state)}")
    tools = getattr(environment, "available_tools", lambda: [])()
    if tools:
        prompt.append(f"Available tools:\n{format_tool_descriptions(tools)}")
    if prior_steps:
        prompt.append("Recent interaction history:")
        prompt.append(format_recent_steps(prior_steps))
        recent_warning = summarize_recent_failures(prior_steps)
        if recent_warning:
            prompt.append(f"Recent warning: {recent_warning}")
    if controller and intervention_count:
        prompt.append(f"Recovery instruction: {config.intervention.recovery_prompt}")
    return "\n".join(prompt)


def summarize_state_for_prompt(state: dict) -> str:
    safe_state = {key: value for key, value in state.items() if not key.startswith("_")}
    if "orders" in safe_state or "users" in safe_state or "products" in safe_state:
        summary = {
            "orders_count": len(safe_state.get("orders", {})) if isinstance(safe_state.get("orders"), dict) else 0,
            "users_count": len(safe_state.get("users", {})) if isinstance(safe_state.get("users"), dict) else 0,
            "products_count": len(safe_state.get("products", {})) if isinstance(safe_state.get("products"), dict) else 0,
        }
        return json.dumps(summary, sort_keys=True)
    rendered = json.dumps(safe_state, default=str, sort_keys=True)
    return rendered if len(rendered) <= 1200 else f"{rendered[:1200]}..."


def format_tool_descriptions(tools: list[dict]) -> str:
    formatted = []
    for tool in tools:
        function = tool.get("function", {})
        name = function.get("name", "unknown_tool")
        description = function.get("description", "")
        parameters = function.get("parameters", {})
        required = parameters.get("required", []) if isinstance(parameters, dict) else []
        properties = parameters.get("properties", {}) if isinstance(parameters, dict) else {}
        arg_names = sorted(properties.keys()) if isinstance(properties, dict) else []
        required_text = ", ".join(required) if required else "none"
        arg_text = ", ".join(arg_names) if arg_names else "none"
        formatted.append(
            f"- {name}: {description}\n"
            f"  required_args: {required_text}\n"
            f"  all_args: {arg_text}"
        )
    return "\n".join(formatted)


def format_recent_steps(prior_steps: list[StepRecord], limit: int = 4) -> str:
    rows = []
    for step in prior_steps[-limit:]:
        rows.append(
            json.dumps(
                {
                    "step_id": step.step_id,
                    "thought": step.thought,
                    "action": step.action,
                    "observation": step.observation,
                    "parse_status": step.parse_status,
                    "tool_call": {
                        "name": step.tool_call.name,
                        "arguments": step.tool_call.arguments,
                    }
                    if step.tool_call
                    else None,
                },
                default=str,
            )
        )
    return "\n".join(rows)


def summarize_recent_failures(prior_steps: list[StepRecord]) -> str:
    if len(prior_steps) < 2:
        return ""
    last = prior_steps[-1]
    if last.parse_status in {"parse_failed", "empty_response"}:
        return "Your previous response was malformed. Return one valid JSON object only."
    previous = prior_steps[-2]
    if (
        last.tool_call
        and previous.tool_call
        and last.tool_call.name == previous.tool_call.name
        and last.tool_call.arguments == previous.tool_call.arguments
        and last.observation == previous.observation
        and not last.delta.changed
    ):
        return (
            f"{last.tool_call.name} with the same arguments already produced "
            f"'{truncate_text(last.observation, 140)}'. Choose a different tool or fix the arguments."
        )
    return ""


def build_tool_requirements(environment: EnvironmentBackend) -> dict[str, list[str]]:
    tools = getattr(environment, "available_tools", lambda: [])()
    requirements: dict[str, list[str]] = {}
    for tool in tools:
        function = tool.get("function", {})
        name = function.get("name")
        parameters = function.get("parameters", {})
        if isinstance(name, str) and isinstance(parameters, dict):
            required = parameters.get("required", [])
            if isinstance(required, list):
                requirements[name] = [str(item) for item in required]
    return requirements


def recover_tool_arguments(
    tool_call: ToolCall,
    user_query: str,
    prior_steps: list[StepRecord],
    tool_requirements: dict[str, list[str]],
) -> ToolCall:
    required_args = tool_requirements.get(tool_call.name, [])
    if not required_args:
        return tool_call
    recovered_args = dict(tool_call.arguments)
    obvious_query_values = extract_obvious_query_values(user_query)
    for arg_name in required_args:
        if has_meaningful_value(recovered_args.get(arg_name)):
            continue
        previous_value = find_previous_argument_value(prior_steps, tool_call.name, arg_name)
        if previous_value is not None:
            recovered_args[arg_name] = previous_value
            continue
        query_value = obvious_query_values.get(arg_name)
        if query_value is not None:
            recovered_args[arg_name] = query_value
    return ToolCall(name=tool_call.name, arguments=recovered_args, destructive=tool_call.destructive)


def find_previous_argument_value(prior_steps: list[StepRecord], tool_name: str, arg_name: str) -> object | None:
    for step in reversed(prior_steps):
        if step.tool_call and step.tool_call.name == tool_name:
            value = step.tool_call.arguments.get(arg_name)
            if has_meaningful_value(value):
                return value
    return None


def extract_obvious_query_values(user_query: str) -> dict[str, object]:
    values: dict[str, object] = {}
    email_match = re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", user_query)
    if email_match:
        values["email"] = email_match.group(0)
    zip_match = re.search(r"\bzip(?: code)?\s*(?:is|=|:)?\s*(\d{5})\b", user_query, re.IGNORECASE)
    if zip_match:
        values["zip"] = zip_match.group(1)
    for key in ("order_id", "user_id", "product_id", "payment_method_id"):
        pattern = rf"\b{key.replace('_', ' ')}\s*(?:is|=|:)?\s*([A-Za-z0-9_-]+)\b"
        match = re.search(pattern, user_query, re.IGNORECASE)
        if match:
            values[key] = match.group(1)
    return values


def has_meaningful_value(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return len(value) > 0
    return True


def truncate_text(value: str, limit: int) -> str:
    return value if len(value) <= limit else f"{value[: limit - 3]}..."


def build_manifest(config: ExperimentConfig, trajectories: list[TrajectoryRecord]) -> dict:
    return {
        "config": config.to_dict(),
        "config_hash": config.config_hash(),
        "trajectory_count": len(trajectories),
        "successful_trajectories": sum(1 for item in trajectories if item.success),
        "failed_trajectories": sum(1 for item in trajectories if not item.success),
        "selected_layers": config.selected_layers,
        "git_revision": safe_git_revision(),
    }


def build_pilot_summary(trajectories: list[TrajectoryRecord], label_rows: list[dict]) -> dict:
    total_steps = sum(item.completed_steps for item in trajectories)
    failed = [item for item in trajectories if not item.success]
    positive_labels = sum(int(row.get("label", 0)) for row in label_rows)
    return {
        "trajectory_count": len(trajectories),
        "successful_trajectories": sum(1 for item in trajectories if item.success),
        "failed_trajectories": len(failed),
        "total_steps": total_steps,
        "avg_steps_per_trajectory": total_steps / len(trajectories) if trajectories else 0.0,
        "parse_failure_count": sum(int(item.metadata.get("parse_failure_count", 0)) for item in trajectories),
        "tool_error_count": sum(int(item.metadata.get("tool_error_count", 0)) for item in trajectories),
        "repeated_action_steps": sum(int(item.metadata.get("repeated_action_steps", 0)) for item in trajectories),
        "positive_label_count": positive_labels,
        "positive_label_rate": positive_labels / len(label_rows) if label_rows else 0.0,
        "terminal_failure_rate": len(failed) / len(trajectories) if trajectories else 0.0,
    }


def safe_git_revision() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except Exception:
        return "unknown"
    return result.stdout.strip() or "unknown"


def scripted_probe_score(hidden_states: dict[int, list[float]], script_step: dict) -> float:
    controller = ProbeController(threshold=1.0)
    return controller.score_hidden_states(hidden_states, script_step)


def _trajectory_to_dict(trajectory: TrajectoryRecord) -> dict:
    return {
        "trajectory_id": trajectory.trajectory_id,
        "task_id": trajectory.task_id,
        "success": trajectory.success,
        "completed_steps": trajectory.completed_steps,
        "final_state": trajectory.final_state,
        "metadata": trajectory.metadata,
        "steps": [step_to_dict(step) for step in trajectory.steps],
    }
