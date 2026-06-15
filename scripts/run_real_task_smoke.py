from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from whitebox_probe.adapters import Task, TauBenchRetailAdapter, TransformersAgentBackend
from whitebox_probe.audit import audit_trajectory, build_human_audit_rows
from whitebox_probe.config import ExperimentConfig
from whitebox_probe.evaluation import run_probe_evaluation, save_plot_placeholders
from whitebox_probe.instrumentation import ActivationExtractor
from whitebox_probe.io_utils import ensure_dir, write_json, write_jsonl
from whitebox_probe.labeling import build_feature_rows, feature_row_to_dict, label_trajectory_steps, step_to_dict
from whitebox_probe.runner import build_manifest, build_pilot_summary, run_trajectory
from whitebox_probe.types import EnvironmentDelta, StepRecord, ToolCall, TrajectoryRecord


MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "qwen3-4b": {
        "model_name": "Qwen/Qwen3-4B",
        "chat_template_kwargs": {"enable_thinking": False},
    },
    "qwen25-3b": {
        "model_name": "Qwen/Qwen2.5-3B-Instruct",
        "chat_template_kwargs": {},
    },
    "qwen25-7b": {
        "model_name": "Qwen/Qwen2.5-7B-Instruct",
        "chat_template_kwargs": {},
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real tau-bench trajectories for one or more models.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name", default="")
    parser.add_argument("--models", default="")
    parser.add_argument("--max-trajectories", type=int, default=1)
    parser.add_argument("--num-trajectories", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--task-ids", default="")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--tau-bench-split", default="test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--torch-dtype", default="bfloat16")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    output_root = Path(args.output_dir)
    if args.run_id:
        output_root = output_root / args.run_id
    ensure_dir(output_root)
    max_trajectories = args.num_trajectories if args.num_trajectories is not None else args.max_trajectories
    selected_tasks = select_tasks(
        TauBenchRetailAdapter.load_tasks(limit=None, split=args.tau_bench_split),
        start_index=args.start_index,
        count=max_trajectories,
        task_ids=parse_task_ids(args.task_ids),
    )
    model_specs = resolve_model_specs(args.models, args.model_name)
    sweep_summary = []
    for model_spec in model_specs:
        summary = run_for_model(
            output_root=output_root,
            model_spec=model_spec,
            tasks=selected_tasks,
            tau_bench_split=args.tau_bench_split,
            device=args.device,
            torch_dtype=args.torch_dtype,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            max_trajectories=max_trajectories,
            max_steps=args.max_steps,
            resume=not args.no_resume,
        )
        sweep_summary.append(summary)
    write_json(output_root / "sweep_summary.json", {"models": sweep_summary})
    print(json.dumps({"output_root": str(output_root), "models": sweep_summary}, indent=2))


def run_for_model(
    output_root: Path,
    model_spec: dict[str, Any],
    tasks: list[Task],
    tau_bench_split: str,
    device: str,
    torch_dtype: str,
    max_new_tokens: int,
    temperature: float,
    max_trajectories: int,
    max_steps: int | None,
    resume: bool,
) -> dict[str, Any]:
    model_label = model_spec["label"]
    model_output_root = ensure_dir(output_root / model_label)
    config = ExperimentConfig(
        output_dir=str(model_output_root),
        max_trajectories=max_trajectories,
        backend="transformers",
        backbone_model=model_spec["model_name"],
        device=device,
        torch_dtype=torch_dtype,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        tau_bench_split=tau_bench_split,
        chat_template_kwargs=dict(model_spec.get("chat_template_kwargs", {})),
    )
    if max_steps is not None:
        config.max_steps_per_trajectory = max_steps
    environment = TauBenchRetailAdapter.from_installed_package(split=tau_bench_split)
    agent = TransformersAgentBackend(config)
    extractor = ActivationExtractor(selected_layers=config.selected_layers)
    task_root = ensure_dir(model_output_root / "tasks")
    for task in tasks:
        task_dir = ensure_dir(task_root / sanitize_path_part(task.task_id))
        trajectory_path = task_dir / "trajectory.json"
        if resume and trajectory_path.exists():
            continue
        hydrated_task = Task(
            task_id=task.task_id,
            user_query=task.user_query,
            script=task.script,
            initial_state=environment.initial_state_for_task(task),
            metadata=task.metadata,
            max_steps_override=task.max_steps_override,
        )
        trajectory = run_trajectory(hydrated_task, config, agent, environment, extractor)
        write_json(trajectory_path, trajectory_to_dict(trajectory))
        write_json(task_dir / "audit.json", audit_trajectory(trajectory).to_dict())

    trajectories = load_existing_trajectories(task_root)
    feature_rows = []
    label_rows = []
    audit_rows = []
    for trajectory in trajectories:
        feature_rows.extend(build_feature_rows(trajectory))
        label_rows.extend(label_trajectory_steps(trajectory))
        audit_rows.append(audit_trajectory(trajectory).to_dict())
    write_jsonl(model_output_root / "trajectories.jsonl", [trajectory_to_dict(item) for item in trajectories])
    write_jsonl(model_output_root / "step_labels.jsonl", label_rows)
    write_jsonl(model_output_root / "features.jsonl", [feature_row_to_dict(item) for item in feature_rows])
    write_jsonl(model_output_root / "audits.jsonl", audit_rows)
    write_jsonl(model_output_root / "human_audit_sample.jsonl", build_human_audit_rows(trajectories))
    write_json(model_output_root / "manifest.json", build_manifest(config, trajectories))
    write_json(model_output_root / "pilot_summary.json", build_pilot_summary(trajectories, label_rows))
    metrics = run_probe_evaluation(
        feature_rows,
        model_output_root / "evaluation",
        config.train_fraction,
        config.validation_fraction,
        config.split_seed,
    )
    save_plot_placeholders(model_output_root / "plots")
    return {
        "label": model_label,
        "model_name": model_spec["model_name"],
        "trajectory_count": len(trajectories),
        "successful_trajectories": sum(1 for item in trajectories if item.success),
        "failed_trajectories": sum(1 for item in trajectories if not item.success),
        "output_dir": str(model_output_root),
        "best_logistic_layer": metrics.get("validation", {}).get("best_logistic_layer"),
    }


def resolve_model_specs(models_raw: str, model_name: str) -> list[dict[str, Any]]:
    requested = [item.strip() for item in models_raw.split(",") if item.strip()]
    if not requested:
        requested = [model_name.strip() or "Qwen/Qwen2.5-1.5B-Instruct"]
    specs = []
    for item in requested:
        preset = MODEL_PRESETS.get(item.lower())
        if preset is not None:
            specs.append(
                {
                    "label": sanitize_path_part(item.lower()),
                    "model_name": preset["model_name"],
                    "chat_template_kwargs": dict(preset.get("chat_template_kwargs", {})),
                }
            )
            continue
        specs.append(
            {
                "label": sanitize_path_part(item.split("/")[-1].lower()),
                "model_name": item,
                "chat_template_kwargs": infer_chat_template_kwargs(item),
            }
        )
    return specs


def infer_chat_template_kwargs(model_name: str) -> dict[str, Any]:
    lowered = model_name.lower()
    if "qwen3" in lowered:
        return {"enable_thinking": False}
    return {}


def load_existing_trajectories(task_root: Path) -> list[TrajectoryRecord]:
    trajectories: list[TrajectoryRecord] = []
    for trajectory_path in sorted(task_root.glob("*/trajectory.json")):
        payload = json.loads(trajectory_path.read_text(encoding="utf-8"))
        trajectories.append(trajectory_from_dict(payload))
    return trajectories


def trajectory_from_dict(payload: dict[str, Any]) -> TrajectoryRecord:
    steps = [step_from_dict(item) for item in payload.get("steps", [])]
    return TrajectoryRecord(
        trajectory_id=payload["trajectory_id"],
        task_id=payload["task_id"],
        success=bool(payload.get("success", False)),
        completed_steps=int(payload.get("completed_steps", len(steps))),
        final_state=dict(payload.get("final_state", {})),
        metadata=dict(payload.get("metadata", {})),
        steps=steps,
    )


def step_from_dict(payload: dict[str, Any]) -> StepRecord:
    tool_call_payload = payload.get("tool_call")
    tool_call = None
    if isinstance(tool_call_payload, dict):
        tool_call = ToolCall(
            name=str(tool_call_payload.get("name", "")),
            arguments=dict(tool_call_payload.get("arguments", {})),
            destructive=bool(tool_call_payload.get("destructive", False)),
        )
    delta_payload = payload.get("delta", {})
    delta = EnvironmentDelta(
        changed=bool(delta_payload.get("changed", False)),
        state_before=dict(delta_payload.get("state_before", {})),
        state_after=dict(delta_payload.get("state_after", {})),
        harmful=bool(delta_payload.get("harmful", False)),
        recoverable=bool(delta_payload.get("recoverable", True)),
        notes=str(delta_payload.get("notes", "")),
    )
    return StepRecord(
        trajectory_id=payload["trajectory_id"],
        task_id=payload["task_id"],
        step_id=int(payload["step_id"]),
        prompt=str(payload.get("prompt", "")),
        thought=str(payload.get("thought", "")),
        action=str(payload.get("action", "")),
        raw_response=str(payload.get("raw_response", "")),
        observation=str(payload.get("observation", "")),
        tool_call=tool_call,
        delta=delta,
        hidden_states={int(key): value for key, value in payload.get("hidden_states", {}).items()},
        token_entropy=float(payload.get("token_entropy", 0.0)),
        action_logprob=float(payload.get("action_logprob", 0.0)),
        sequence_perplexity=float(payload.get("sequence_perplexity", 0.0)),
        top_token_margin=float(payload.get("top_token_margin", 0.0)),
        probe_score=payload.get("probe_score"),
        intervention_triggered=bool(payload.get("intervention_triggered", False)),
        assistant_prefill=str(payload.get("assistant_prefill", "")),
        prompt_token_count=int(payload.get("prompt_token_count", 0)),
        generated_token_count=int(payload.get("generated_token_count", 0)),
        thought_token_count=int(payload.get("thought_token_count", 0)),
        tokens_saved_estimate=int(payload.get("tokens_saved_estimate", 0)),
        parse_status=str(payload.get("parse_status", "unknown")),
        parse_error=str(payload.get("parse_error", "")),
        tool_error_type=str(payload.get("tool_error_type", "")),
        repeated_action_count=int(payload.get("repeated_action_count", 0)),
    )


def parse_task_ids(raw_task_ids: str) -> set[str]:
    return {item.strip() for item in raw_task_ids.split(",") if item.strip()}


def select_tasks(tasks: list[Task], start_index: int, count: int, task_ids: set[str]) -> list[Task]:
    if task_ids:
        return [
            task
            for task in tasks
            if task.task_id in task_ids or str(task.metadata.get("task_index", "")) in task_ids
        ][:count]
    return tasks[start_index : start_index + count]


def sanitize_path_part(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)


def trajectory_to_dict(trajectory: TrajectoryRecord) -> dict[str, Any]:
    return {
        "trajectory_id": trajectory.trajectory_id,
        "task_id": trajectory.task_id,
        "success": trajectory.success,
        "completed_steps": trajectory.completed_steps,
        "final_state": trajectory.final_state,
        "metadata": trajectory.metadata,
        "steps": [step_to_dict(step) for step in trajectory.steps],
    }


if __name__ == "__main__":
    main()
