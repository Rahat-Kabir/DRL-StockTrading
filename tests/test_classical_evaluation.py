from __future__ import annotations

import unittest

from src.classical.dataset import build_binary_classification_dataset
from src.classical.evaluation import run_baseline_experiment

from tests.test_classical_dataset import _make_cfg, _make_df


class ClassicalEvaluationTests(unittest.TestCase):
    def test_all_models_train_and_metrics_are_bounded(self) -> None:
        dataset = build_binary_classification_dataset(_make_df(rows=160), "TEST", _make_cfg())
        summary, detailed = run_baseline_experiment(dataset, random_state=7)

        self.assertEqual(set(summary["model"]), {"logistic_regression", "svm", "random_forest"})
        for metric in ("accuracy", "precision", "recall", "f1"):
            self.assertTrue(((summary[metric] >= 0.0) & (summary[metric] <= 1.0)).all())

        for model_name, result in detailed.items():
            self.assertEqual(len(result["confusion_matrix"]), 2)
            self.assertEqual(len(result["confusion_matrix"][0]), 2)
            self.assertIn(model_name, {"logistic_regression", "svm", "random_forest"})


if __name__ == "__main__":
    unittest.main()
