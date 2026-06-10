from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from .dataset import lead_time_subset, split_by_trajectory, validate_label_integrity, validate_split_integrity
from .io_utils import ensure_dir, write_json
from .probes import predict, save_probe_checkpoint, select_threshold, train_logistic_probes, train_mlp_probes
from .types import FeatureRow, ProbePrediction, TrajectoryRecord


def run_probe_evaluation(
    rows: list[FeatureRow],
    output_dir: Path,
    train_fraction: float,
    validation_fraction: float,
    seed: int,
) -> dict:
    ensure_dir(output_dir)
    splits = split_by_trajectory(rows, train_fraction, validation_fraction, seed)
    logistic = train_logistic_probes(splits["train"])
    mlp = train_mlp_probes(splits["train"])
    logistic_thresholds = select_threshold(splits["validation"], logistic)
    mlp_thresholds = select_threshold(splits["validation"], mlp)
    save_probe_checkpoint(
        output_dir / "checkpoints" / "logistic.json",
        logistic,
        {
            "model": "logistic_regression",
            "thresholds": logistic_thresholds,
            "split_seed": seed,
            "train_trajectory_ids": sorted({row.trajectory_id for row in splits["train"]}),
            "validation_trajectory_ids": sorted({row.trajectory_id for row in splits["validation"]}),
        },
    )
    save_probe_checkpoint(
        output_dir / "checkpoints" / "mlp.json",
        mlp,
        {
            "model": "mlp_1layer_proxy",
            "thresholds": mlp_thresholds,
            "split_seed": seed,
            "train_trajectory_ids": sorted({row.trajectory_id for row in splits["train"]}),
            "validation_trajectory_ids": sorted({row.trajectory_id for row in splits["validation"]}),
        },
    )

    metrics = {
        "split_summary": summarize_splits(splits),
        "integrity": {
            "labels": validate_label_integrity(rows),
            "splits": validate_split_integrity(splits),
        },
        "validation": {
            "logistic": summarize_predictions(predict(splits["validation"], logistic)),
            "mlp": summarize_predictions(predict(splits["validation"], mlp)),
            "selected_logistic_thresholds": {str(key): value for key, value in sorted(logistic_thresholds.items())},
            "selected_mlp_thresholds": {str(key): value for key, value in sorted(mlp_thresholds.items())},
            "best_logistic_layer": best_layer_by_metric(predict(splits["validation"], logistic)),
        },
        "logistic": summarize_predictions(predict(splits["test"], logistic)),
        "mlp": summarize_predictions(predict(splits["test"], mlp)),
        "baselines": evaluate_probability_baselines(splits["test"]),
        "lead_time": evaluate_lead_time(logistic, splits["test"]),
        "cot_degradation": evaluate_cot_degradation(logistic, splits["test"]),
        "token_efficiency": evaluate_token_efficiency(splits["test"]),
    }
    write_json(output_dir / "evaluation_metrics.json", metrics)
    return metrics


def summarize_predictions(predictions: list[ProbePrediction]) -> dict:
    by_layer: dict[int, list[ProbePrediction]] = defaultdict(list)
    for prediction in predictions:
        by_layer[prediction.layer_id].append(prediction)
    return {
        str(layer_id): {
            "auroc": auroc(rows),
            "auroc_ci95": bootstrap_ci(rows, auroc),
            "auprc": auprc(rows),
            "auprc_ci95": bootstrap_ci(rows, auprc),
            "brier": brier_score(rows),
            "ece": expected_calibration_error(rows),
            "count": len(rows),
        }
        for layer_id, rows in sorted(by_layer.items())
    }


def evaluate_probability_baselines(rows: list[FeatureRow]) -> dict:
    entropy_predictions = [
        ProbePrediction(
            trajectory_id=row.trajectory_id,
            task_id=row.task_id,
            step_id=row.step_id,
            layer_id=row.layer_id,
            label=row.label,
            score=row.token_entropy,
        )
        for row in rows
    ]
    logprob_predictions = [
        ProbePrediction(
            trajectory_id=row.trajectory_id,
            task_id=row.task_id,
            step_id=row.step_id,
            layer_id=row.layer_id,
            label=row.label,
            score=-row.action_logprob,
        )
        for row in rows
    ]
    perplexity_predictions = [
        ProbePrediction(
            trajectory_id=row.trajectory_id,
            task_id=row.task_id,
            step_id=row.step_id,
            layer_id=row.layer_id,
            label=row.label,
            score=row.sequence_perplexity,
        )
        for row in rows
    ]
    margin_predictions = [
        ProbePrediction(
            trajectory_id=row.trajectory_id,
            task_id=row.task_id,
            step_id=row.step_id,
            layer_id=row.layer_id,
            label=row.label,
            score=-row.top_token_margin,
        )
        for row in rows
    ]
    return {
        "token_entropy": {
            "auroc": auroc(entropy_predictions),
            "auprc": auprc(entropy_predictions),
            "auroc_ci95": bootstrap_ci(entropy_predictions, auroc),
        },
        "negative_action_logprob": {
            "auroc": auroc(logprob_predictions),
            "auprc": auprc(logprob_predictions),
            "auroc_ci95": bootstrap_ci(logprob_predictions, auroc),
        },
        "sequence_perplexity": {
            "auroc": auroc(perplexity_predictions),
            "auprc": auprc(perplexity_predictions),
            "auroc_ci95": bootstrap_ci(perplexity_predictions, auroc),
        },
        "negative_top_token_margin": {
            "auroc": auroc(margin_predictions),
            "auprc": auprc(margin_predictions),
            "auroc_ci95": bootstrap_ci(margin_predictions, auroc),
        },
    }


def summarize_splits(splits: dict[str, list[FeatureRow]]) -> dict:
    summary = {}
    for split_name, split_rows in splits.items():
        trajectory_ids = {row.trajectory_id for row in split_rows}
        positives = sum(row.label for row in split_rows)
        summary[split_name] = {
            "trajectory_count": len(trajectory_ids),
            "row_count": len(split_rows),
            "positive_count": positives,
            "positive_rate": positives / len(split_rows) if split_rows else 0.0,
        }
    return summary


def best_layer_by_metric(predictions: list[ProbePrediction], metric: str = "auroc") -> int | None:
    grouped: dict[int, list[ProbePrediction]] = defaultdict(list)
    for prediction in predictions:
        grouped[prediction.layer_id].append(prediction)
    if not grouped:
        return None
    scorer = auprc if metric == "auprc" else auroc
    return max(grouped, key=lambda layer_id: scorer(grouped[layer_id]))


def evaluate_lead_time(probes: dict[int, object], rows: list[FeatureRow], max_steps: int = 3) -> dict:
    output: dict[str, dict] = {}
    for lead in range(max_steps + 1):
        subset = lead_time_subset(rows, lead)
        predictions = predict(subset, probes) if subset else []
        output[str(lead)] = summarize_predictions(predictions) if predictions else {}
    return output


def evaluate_cot_degradation(probes: dict[int, object], rows: list[FeatureRow]) -> dict:
    predictions = predict(rows, probes)
    if not predictions:
        return {"bins": [], "scatter": []}
    row_lookup = {
        (row.trajectory_id, row.step_id, row.layer_id): row
        for row in rows
    }
    scatter = []
    for pred in predictions:
        row = row_lookup.get((pred.trajectory_id, pred.step_id, pred.layer_id))
        if row is None:
            continue
        correct = int((pred.score >= 0.5) == bool(pred.label))
        scatter.append(
            {
                "thought_token_count": row.thought_token_count,
                "score": pred.score,
                "label": pred.label,
                "correct": correct,
                "layer_id": pred.layer_id,
            }
        )
    bins = []
    for lower, upper in ((0, 5), (6, 15), (16, 30), (31, 10_000)):
        bucket = [item for item in scatter if lower <= item["thought_token_count"] <= upper]
        if not bucket:
            continue
        bins.append(
            {
                "range": f"{lower}-{upper}",
                "count": len(bucket),
                "accuracy": sum(item["correct"] for item in bucket) / len(bucket),
                "avg_score": sum(item["score"] for item in bucket) / len(bucket),
            }
        )
    return {"bins": bins, "scatter": scatter}


def evaluate_token_efficiency(rows: list[FeatureRow]) -> dict:
    grouped = {}
    for row in rows:
        key = (row.trajectory_id, row.step_id)
        entry = grouped.setdefault(
            key,
            {
                "prompt_token_count": row.prompt_token_count,
                "generated_token_count": row.generated_token_count,
                "thought_token_count": row.thought_token_count,
                "intervention_triggered": row.intervention_triggered,
            },
        )
        entry["prompt_token_count"] = max(entry["prompt_token_count"], row.prompt_token_count)
        entry["generated_token_count"] = max(entry["generated_token_count"], row.generated_token_count)
        entry["thought_token_count"] = max(entry["thought_token_count"], row.thought_token_count)
        entry["intervention_triggered"] = entry["intervention_triggered"] or row.intervention_triggered

    steps = list(grouped.values())
    total_prompt = sum(item["prompt_token_count"] for item in steps)
    total_generated = sum(item["generated_token_count"] for item in steps)
    intervention_steps = [item for item in steps if item["intervention_triggered"]]
    tokens_saved_estimate = sum(
        max(item["thought_token_count"], item["generated_token_count"]) for item in intervention_steps
    )
    total_tokens = total_prompt + total_generated
    savings_fraction = (tokens_saved_estimate / total_tokens) if total_tokens else 0.0
    return {
        "total_prompt_tokens": total_prompt,
        "total_generated_tokens": total_generated,
        "total_tokens": total_tokens,
        "intervention_steps": len(intervention_steps),
        "tokens_saved_estimate": tokens_saved_estimate,
        "estimated_savings_fraction": savings_fraction,
    }


def compare_trajectory_token_usage(
    baseline: list[TrajectoryRecord],
    intervention: list[TrajectoryRecord],
) -> dict:
    baseline_map = {item.trajectory_id: item for item in baseline}
    intervention_map = {item.trajectory_id: item for item in intervention}
    shared_ids = sorted(set(baseline_map) & set(intervention_map))
    comparisons = []
    for trajectory_id in shared_ids:
        base_meta = baseline_map[trajectory_id].metadata
        int_meta = intervention_map[trajectory_id].metadata
        base_total = int(base_meta.get("total_prompt_tokens", 0)) + int(base_meta.get("total_generated_tokens", 0))
        int_total = int(int_meta.get("total_prompt_tokens", 0)) + int(int_meta.get("total_generated_tokens", 0))
        comparisons.append(
            {
                "trajectory_id": trajectory_id,
                "baseline_tokens": base_total,
                "intervention_tokens": int_total,
                "tokens_saved": base_total - int_total,
            }
        )
    total_saved = sum(item["tokens_saved"] for item in comparisons)
    baseline_total = sum(item["baseline_tokens"] for item in comparisons)
    return {
        "trajectory_count": len(comparisons),
        "total_tokens_saved": total_saved,
        "savings_fraction": (total_saved / baseline_total) if baseline_total else 0.0,
        "per_trajectory": comparisons,
    }


def auroc(predictions: list[ProbePrediction]) -> float:
    positives = [item for item in predictions if item.label == 1]
    negatives = [item for item in predictions if item.label == 0]
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    total = 0.0
    for pos in positives:
        for neg in negatives:
            total += 1.0
            if pos.score > neg.score:
                wins += 1.0
            elif pos.score == neg.score:
                wins += 0.5
    return wins / total if total else 0.5


def auprc(predictions: list[ProbePrediction]) -> float:
    if not predictions:
        return 0.0
    ordered = sorted(predictions, key=lambda item: item.score, reverse=True)
    positives = sum(item.label for item in ordered)
    if positives == 0:
        return 0.0
    true_positives = 0
    false_positives = 0
    previous_recall = 0.0
    area = 0.0
    for item in ordered:
        if item.label == 1:
            true_positives += 1
        else:
            false_positives += 1
        recall = true_positives / positives
        precision = true_positives / max(true_positives + false_positives, 1)
        area += precision * max(recall - previous_recall, 0.0)
        previous_recall = recall
    return area


def brier_score(predictions: list[ProbePrediction]) -> float:
    if not predictions:
        return 0.0
    return sum((item.score - item.label) ** 2 for item in predictions) / len(predictions)


def expected_calibration_error(predictions: list[ProbePrediction], bins: int = 10) -> float:
    if not predictions:
        return 0.0
    total = len(predictions)
    error = 0.0
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        bucket = [
            item
            for item in predictions
            if lower <= item.score < upper or (index == bins - 1 and item.score == 1.0)
        ]
        if not bucket:
            continue
        confidence = sum(item.score for item in bucket) / len(bucket)
        accuracy = sum(int((item.score >= 0.5) == bool(item.label)) for item in bucket) / len(bucket)
        error += len(bucket) / total * abs(confidence - accuracy)
    return error


def bootstrap_ci(
    predictions: list[ProbePrediction],
    metric_fn,
    samples: int = 200,
    seed: int = 13,
) -> list[float]:
    if len(predictions) < 2:
        value = metric_fn(predictions)
        return [value, value]
    rng = random.Random(seed)
    values = []
    for _ in range(samples):
        sample = [predictions[rng.randrange(len(predictions))] for _ in predictions]
        values.append(metric_fn(sample))
    values.sort()
    lower_index = int(0.025 * (len(values) - 1))
    upper_index = int(0.975 * (len(values) - 1))
    return [values[lower_index], values[upper_index]]


def save_plot_placeholders(output_dir: Path) -> None:
    ensure_dir(output_dir)
    placeholders = {
        "lead_time_auroc.txt": "Install matplotlib to generate lead-time AUROC plots.",
        "layerwise_performance.txt": "Install matplotlib to generate layer-wise performance plots.",
        "baseline_comparison.txt": "Install matplotlib to generate baseline comparison plots.",
        "intervention_ablation.txt": "Install matplotlib to generate intervention tables and figures.",
    }
    for filename, content in placeholders.items():
        (output_dir / filename).write_text(content, encoding="utf-8")
