from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .types import FeatureRow, ProbePrediction

try:
    from sklearn.linear_model import LogisticRegression  # type: ignore
    from sklearn.neural_network import MLPClassifier  # type: ignore
except Exception:  # pragma: no cover
    LogisticRegression = None
    MLPClassifier = None


@dataclass(slots=True)
class TrainedProbe:
    layer_id: int
    model_name: str
    weights: list[float]
    bias: float
    feature_mean: list[float] | None = None
    feature_std: list[float] | None = None
    threshold: float = 0.5

    def score(self, features: list[float]) -> float:
        if self.feature_mean is not None and self.feature_std is not None:
            features = [
                (value - mean) / std if std else value - mean
                for value, mean, std in zip(features, self.feature_mean, self.feature_std)
            ]
        total = self.bias
        for weight, value in zip(self.weights, features):
            total += weight * value
        return 1.0 / (1.0 + math.exp(-total))

    def to_dict(self) -> dict:
        return {
            "layer_id": self.layer_id,
            "model_name": self.model_name,
            "weights": self.weights,
            "bias": self.bias,
            "feature_mean": self.feature_mean,
            "feature_std": self.feature_std,
            "threshold": self.threshold,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "TrainedProbe":
        return cls(
            layer_id=int(payload["layer_id"]),
            model_name=str(payload["model_name"]),
            weights=[float(value) for value in payload["weights"]],
            bias=float(payload["bias"]),
            feature_mean=[float(value) for value in payload["feature_mean"]] if payload.get("feature_mean") else None,
            feature_std=[float(value) for value in payload["feature_std"]] if payload.get("feature_std") else None,
            threshold=float(payload.get("threshold", 0.5)),
        )


def _rows_by_layer(rows: list[FeatureRow]) -> dict[int, list[FeatureRow]]:
    grouped: dict[int, list[FeatureRow]] = defaultdict(list)
    for row in rows:
        grouped[row.layer_id].append(row)
    return grouped


def train_logistic_probes(rows: list[FeatureRow]) -> dict[int, TrainedProbe]:
    probes: dict[int, TrainedProbe] = {}
    for layer_id, layer_rows in _rows_by_layer(rows).items():
        raw_features = [row.hidden_state for row in layer_rows]
        features, feature_mean, feature_std = normalize_feature_matrix(raw_features)
        labels = [row.label for row in layer_rows]
        if LogisticRegression is not None and len(set(labels)) > 1:
            model = LogisticRegression(max_iter=500)
            model.fit(features, labels)
            weights = [float(value) for value in model.coef_[0]]
            bias = float(model.intercept_[0])
        else:
            weights, bias = _train_logistic_fallback(features, labels)
        probes[layer_id] = TrainedProbe(
            layer_id=layer_id,
            model_name="logistic_regression",
            weights=weights,
            bias=bias,
            feature_mean=feature_mean,
            feature_std=feature_std,
        )
    return probes


def train_mlp_probes(rows: list[FeatureRow]) -> dict[int, TrainedProbe]:
    probes: dict[int, TrainedProbe] = {}
    for layer_id, layer_rows in _rows_by_layer(rows).items():
        raw_features = [row.hidden_state for row in layer_rows]
        features, feature_mean, feature_std = normalize_feature_matrix(raw_features)
        labels = [row.label for row in layer_rows]
        if MLPClassifier is not None and len(set(labels)) > 1:
            model = MLPClassifier(hidden_layer_sizes=(16,), max_iter=500, random_state=0)
            model.fit(features, labels)
            input_weights = model.coefs_[0]
            output_weights = model.coefs_[1]
            collapsed = [sum(float(input_weights[i][j]) * float(output_weights[j][0]) for j in range(len(output_weights))) for i in range(len(input_weights))]
            bias = float(model.intercepts_[1][0])
            weights = collapsed
        else:
            weights, bias = _train_logistic_fallback(features, labels, learning_rate=0.03, epochs=250)
        probes[layer_id] = TrainedProbe(
            layer_id=layer_id,
            model_name="mlp_1layer_proxy",
            weights=weights,
            bias=bias,
            feature_mean=feature_mean,
            feature_std=feature_std,
        )
    return probes


def predict(rows: list[FeatureRow], probes: dict[int, TrainedProbe]) -> list[ProbePrediction]:
    predictions: list[ProbePrediction] = []
    for row in rows:
        probe = probes.get(row.layer_id)
        if probe is None:
            continue
        predictions.append(
            ProbePrediction(
                trajectory_id=row.trajectory_id,
                task_id=row.task_id,
                step_id=row.step_id,
                layer_id=row.layer_id,
                label=row.label,
                score=probe.score(row.hidden_state),
            )
        )
    return predictions


def select_threshold(
    validation_rows: list[FeatureRow],
    probes: dict[int, TrainedProbe],
    candidates: list[float] | None = None,
) -> dict[int, float]:
    candidates = candidates or [index / 100 for index in range(5, 100, 5)]
    thresholds: dict[int, float] = {}
    predictions_by_layer: dict[int, list[ProbePrediction]] = defaultdict(list)
    for prediction in predict(validation_rows, probes):
        predictions_by_layer[prediction.layer_id].append(prediction)
    for layer_id, predictions in predictions_by_layer.items():
        best_threshold = 0.5
        best_f1 = -1.0
        for threshold in candidates:
            f1 = _f1_at_threshold(predictions, threshold)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        thresholds[layer_id] = best_threshold
        probes[layer_id].threshold = best_threshold
    return thresholds


def save_probe_checkpoint(path: Path, probes: dict[int, TrainedProbe], metadata: dict | None = None) -> None:
    payload = {
        "metadata": metadata or {},
        "probes": {str(layer_id): probe.to_dict() for layer_id, probe in sorted(probes.items())},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_probe_checkpoint(path: Path) -> dict[int, TrainedProbe]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        int(layer_id): TrainedProbe.from_dict(probe_payload)
        for layer_id, probe_payload in payload.get("probes", {}).items()
    }


def normalize_feature_matrix(features: list[list[float]]) -> tuple[list[list[float]], list[float], list[float]]:
    if not features:
        return [], [], []
    width = len(features[0])
    means = []
    stds = []
    for index in range(width):
        values = [vector[index] for vector in features]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        means.append(mean)
        stds.append(math.sqrt(variance) or 1.0)
    normalized = [
        [(value - means[index]) / stds[index] for index, value in enumerate(vector)]
        for vector in features
    ]
    return normalized, means, stds


def _train_logistic_fallback(
    features: list[list[float]],
    labels: list[int],
    learning_rate: float = 0.05,
    epochs: int = 200,
) -> tuple[list[float], float]:
    if not features:
        return [], 0.0
    feature_count = len(features[0])
    weights = [0.0] * feature_count
    bias = 0.0
    for _ in range(epochs):
        for vector, label in zip(features, labels):
            total = bias + sum(weight * value for weight, value in zip(weights, vector))
            prediction = 1.0 / (1.0 + math.exp(-total))
            error = prediction - label
            for index, value in enumerate(vector):
                weights[index] -= learning_rate * error * value
            bias -= learning_rate * error
    return weights, bias


def _f1_at_threshold(predictions: list[ProbePrediction], threshold: float) -> float:
    true_positive = 0
    false_positive = 0
    false_negative = 0
    for prediction in predictions:
        predicted = prediction.score >= threshold
        actual = bool(prediction.label)
        if predicted and actual:
            true_positive += 1
        elif predicted and not actual:
            false_positive += 1
        elif not predicted and actual:
            false_negative += 1
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    return 2 * precision * recall / max(precision + recall, 1e-9)
