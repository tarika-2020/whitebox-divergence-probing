from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a real tau-bench smoke trajectory with a transformers backend.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct")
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
    max_trajectories = args.num_trajectories if args.num_trajectories is not None else args.max_trajectories
    config = ExperimentConfig(
        output_dir=str(output_root),
        max_trajectories=max_trajectories,
        backend="transformers",
        backbone_model=args.model_name,
        device=args.device,
        torch_dtype=args.torch_dtype,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        tau_bench_split=args.tau_bench_split,
    )
    if args.max_steps is not None:
        config.max_steps_per_trajectory = args.max_steps

    ensure_dir(output_root)
    environment = TauBenchRetailAdapter.from_installed_package(split=args.tau_bench_split)
    loaded_tasks = select_tasks(
        TauBenchRetailAdapter.load_tasks(limit=None, split=args.tau_bench_split),
        start_index=args.start_index,
        count=max_trajectories,
        task_ids=parse_task_ids(args.task_ids),
    )

    agent = TransformersAgentBackend(config)
    extractor = ActivationExtractor(selected_layers=config.selected_layers)
    trajectories = []
    feature_rows = []
    label_rows = []
    audit_rows = []
    task_root = ensure_dir(output_root / "tasks")
    resume = not args.no_resume
    for task in loaded_tasks:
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
        trajectory_payload = trajectory_to_dict(trajectory)
        write_json(trajectory_path, trajectory_payload)
        write_json(task_dir / "audit.json", audit_trajectory(trajectory).to_dict())
        trajectories.append(trajectory)
        feature_rows.extend(build_feature_rows(trajectory))
        label_rows.extend(label_trajectory_steps(trajectory))
        audit_rows.append(audit_trajectory(trajectory).to_dict())

    write_jsonl(output_root / "trajectories.jsonl", [trajectory_to_dict(item) for item in trajectories])
    write_jsonl(output_root / "step_labels.jsonl", label_rows)
    write_jsonl(output_root / "features.jsonl", [feature_row_to_dict(item) for item in feature_rows])
    write_jsonl(output_root / "audits.jsonl", audit_rows)
    write_jsonl(output_root / "human_audit_sample.jsonl", build_human_audit_rows(trajectories))
    write_json(output_root / "manifest.json", build_manifest(config, trajectories))
    write_json(output_root / "pilot_summary.json", build_pilot_summary(trajectories, label_rows))
    metrics = run_probe_evaluation(
        feature_rows,
        output_root / "evaluation",
        config.train_fraction,
        config.validation_fraction,
        config.split_seed,
    )
    save_plot_placeholders(output_root / "plots")
    print(
        json.dumps(
            {
                "artifacts": {
                    "trajectories": str(output_root / "trajectories.jsonl"),
                    "labels": str(output_root / "step_labels.jsonl"),
                    "features": str(output_root / "features.jsonl"),
                    "audits": str(output_root / "audits.jsonl"),
                    "human_audit": str(output_root / "human_audit_sample.jsonl"),
                    "manifest": str(output_root / "manifest.json"),
                    "summary": str(output_root / "pilot_summary.json"),
                },
                "metrics": metrics,
            },
            indent=2,
        )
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


def trajectory_to_dict(trajectory) -> dict:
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
