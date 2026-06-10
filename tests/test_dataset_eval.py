import tempfile
import unittest
from pathlib import Path

from whitebox_probe.dataset import lead_time_subset, split_by_trajectory, validate_label_integrity, validate_split_integrity
from whitebox_probe.evaluation import auroc, run_probe_evaluation
from whitebox_probe.probes import load_probe_checkpoint, predict, save_probe_checkpoint, train_logistic_probes
from whitebox_probe.types import FeatureRow, ProbePrediction


class DatasetEvaluationTests(unittest.TestCase):
    def test_split_prevents_trajectory_leakage(self) -> None:
        rows = [
            FeatureRow("a", "task", 0, 0, 0, None, [0.1], 0.1, -0.1, 1.0, 0, 3, 1, False),
            FeatureRow("a", "task", 1, 0, 1, 0, [0.2], 0.2, -0.2, 1.1, 1, 3, 1, False),
            FeatureRow("b", "task", 0, 0, 0, None, [0.3], 0.3, -0.3, 1.2, 0, 3, 1, False),
            FeatureRow("c", "task", 0, 0, 1, 0, [0.4], 0.4, -0.4, 1.3, 2, 3, 1, True),
        ]
        splits = split_by_trajectory(rows, 0.5, 0.25, seed=1)
        memberships = {}
        for split_name, split_rows in splits.items():
            for row in split_rows:
                memberships.setdefault(row.trajectory_id, set()).add(split_name)
        self.assertTrue(all(len(value) == 1 for value in memberships.values()))
        self.assertTrue(validate_split_integrity(splits)["ok"])

    def test_auroc_orders_positive_scores_higher(self) -> None:
        predictions = [
            ProbePrediction("a", "task", 0, 0, 0, 0.1),
            ProbePrediction("b", "task", 0, 0, 1, 0.8),
            ProbePrediction("c", "task", 0, 0, 0, 0.2),
            ProbePrediction("d", "task", 0, 0, 1, 0.9),
        ]
        self.assertGreater(auroc(predictions), 0.9)

    def test_run_probe_evaluation_writes_metrics(self) -> None:
        rows = [
            FeatureRow("a", "task", 0, 0, 0, None, [0.0, 0.1], 0.1, -0.1, 1.0, 0, 5, 1, False),
            FeatureRow("a", "task", 1, 0, 1, 0, [1.0, 1.1], 0.9, -1.0, 2.0, 4, 5, 3, True),
            FeatureRow("b", "task", 0, 0, 0, None, [0.1, 0.0], 0.2, -0.2, 1.1, 1, 5, 1, False),
            FeatureRow("c", "task", 0, 0, 1, 0, [1.1, 0.9], 1.0, -1.1, 2.1, 7, 5, 4, True),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            metrics = run_probe_evaluation(rows, Path(tmpdir), 0.5, 0.25, 2)
            self.assertIn("logistic", metrics)
            self.assertIn("integrity", metrics)
            self.assertTrue((Path(tmpdir) / "evaluation_metrics.json").exists())
            self.assertTrue((Path(tmpdir) / "checkpoints" / "logistic.json").exists())

    def test_lead_time_subset_uses_forecast_targets(self) -> None:
        rows = [
            FeatureRow("a", "task", 0, 0, 0, 1, [0.1], 0.1, -0.1, 1.0, 0, 3, 1, False, failure_within_1=1),
            FeatureRow("a", "task", 1, 0, 1, 0, [0.2], 0.2, -0.2, 1.1, 1, 3, 1, False, failure_within_1=1),
            FeatureRow("b", "task", 0, 0, 0, None, [0.3], 0.3, -0.3, 1.2, 0, 3, 1, False),
        ]
        subset = lead_time_subset(rows, 1)
        self.assertEqual([row.label for row in subset], [1, 1, 0])

    def test_label_integrity_detects_nonmonotonic_labels(self) -> None:
        rows = [
            FeatureRow("a", "task", 0, 0, 1, 0, [0.1], 0.1, -0.1, 1.0, 0, 3, 1, False),
            FeatureRow("a", "task", 1, 0, 0, None, [0.2], 0.2, -0.2, 1.1, 0, 3, 1, False),
        ]
        self.assertFalse(validate_label_integrity(rows)["ok"])

    def test_probe_checkpoint_roundtrip_preserves_predictions(self) -> None:
        rows = [
            FeatureRow("a", "task", 0, 0, 0, None, [0.0, 0.1], 0.1, -0.1, 1.0, 0, 5, 1, False),
            FeatureRow("b", "task", 0, 0, 1, 0, [1.1, 0.9], 1.0, -1.1, 2.1, 7, 5, 4, True),
        ]
        probes = train_logistic_probes(rows)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "probe.json"
            save_probe_checkpoint(path, probes)
            loaded = load_probe_checkpoint(path)
            original_scores = [item.score for item in predict(rows, probes)]
            loaded_scores = [item.score for item in predict(rows, loaded)]
            self.assertEqual(original_scores, loaded_scores)


if __name__ == "__main__":
    unittest.main()
