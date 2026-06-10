from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import asdict, replace

from .types import FeatureRow


def split_by_trajectory(
    rows: list[FeatureRow],
    train_fraction: float,
    validation_fraction: float,
    seed: int,
) -> dict[str, list[FeatureRow]]:
    grouped: dict[str, list[FeatureRow]] = defaultdict(list)
    for row in rows:
        grouped[row.trajectory_id].append(row)

    trajectory_ids = list(grouped)
    random.Random(seed).shuffle(trajectory_ids)

    total = len(trajectory_ids)
    train_cutoff = int(total * train_fraction)
    validation_cutoff = train_cutoff + int(total * validation_fraction)

    buckets = {
        "train": trajectory_ids[:train_cutoff],
        "validation": trajectory_ids[train_cutoff:validation_cutoff],
        "test": trajectory_ids[validation_cutoff:],
    }
    return {
        split: [row for tid in tids for row in grouped[tid]]
        for split, tids in buckets.items()
    }


def rows_to_serializable(rows: list[FeatureRow]) -> list[dict]:
    return [asdict(row) for row in rows]


def lead_time_subset(rows: list[FeatureRow], minimum_steps_ahead: int) -> list[FeatureRow]:
    if minimum_steps_ahead <= 0:
        return rows
    target_name = f"failure_within_{minimum_steps_ahead}"
    if not rows or not hasattr(rows[0], target_name):
        return []
    return [
        replace(row, label=int(getattr(row, target_name)))
        for row in rows
    ]


def validate_split_integrity(splits: dict[str, list[FeatureRow]]) -> dict:
    memberships: dict[str, set[str]] = defaultdict(set)
    for split_name, rows in splits.items():
        for row in rows:
            memberships[row.trajectory_id].add(split_name)
    leaking = sorted(tid for tid, names in memberships.items() if len(names) > 1)
    return {
        "trajectory_leakage_count": len(leaking),
        "leaking_trajectory_ids": leaking,
        "ok": not leaking,
    }


def validate_label_integrity(rows: list[FeatureRow]) -> dict:
    by_trajectory_step: dict[tuple[str, int], list[FeatureRow]] = defaultdict(list)
    for row in rows:
        by_trajectory_step[(row.trajectory_id, row.step_id)].append(row)
    nonmonotonic = []
    for trajectory_id in sorted({row.trajectory_id for row in rows}):
        step_rows = [
            items[0]
            for (tid, _), items in sorted(by_trajectory_step.items(), key=lambda item: item[0][1])
            if tid == trajectory_id
        ]
        seen_positive = False
        for row in step_rows:
            if row.label == 1:
                seen_positive = True
            elif seen_positive:
                nonmonotonic.append(trajectory_id)
                break
    return {
        "step_count": len(by_trajectory_step),
        "feature_row_count": len(rows),
        "nonmonotonic_trajectory_count": len(set(nonmonotonic)),
        "nonmonotonic_trajectory_ids": sorted(set(nonmonotonic)),
        "ok": not nonmonotonic,
    }
