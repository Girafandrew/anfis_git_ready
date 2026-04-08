import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from anfis_optimized import ANFISProOptimized, run_anfis_optimization  # noqa: E402


def make_balanced_data(n_per_class=12, n_features=8, seed=42):
    rng = np.random.default_rng(seed)
    class0 = rng.normal(loc=-1.5, scale=0.4, size=(n_per_class, n_features))
    class1 = rng.normal(loc=1.5, scale=0.4, size=(n_per_class, n_features))
    X = np.vstack([class0, class1])
    y = np.array([0] * n_per_class + [1] * n_per_class)
    X = StandardScaler().fit_transform(X)
    return X, y


class DummyEnsemble:
    def __init__(self, n_models, n_rules, n_epochs):
        self.n_models = n_models
        self.n_rules = n_rules
        self.n_epochs = n_epochs
        self.fit_called = False
        self.received_shapes = None

    def fit(self, X_train, y_train, X_val=None, y_val=None, verbose=True):
        self.fit_called = True
        self.received_shapes = {
            "train": X_train.shape,
            "val": None if X_val is None else X_val.shape,
        }

    def predict(self, X):
        probabilities = (X[:, 0] > 0).astype(float)
        predictions = (probabilities > 0.5).astype(int)
        return predictions, probabilities


class TestANFISProOptimized(unittest.TestCase):
    def test_forward_and_predict_shapes(self):
        model = ANFISProOptimized(n_rules=4, n_epochs=1, n_features=8)
        model.centers = np.zeros((4, 8))
        model.widths = np.ones((4, 8))
        model.weights = np.array([-1.0, -0.5, 0.5, 1.0])
        model.bias = 0.0

        X = np.zeros((5, 8))

        output, norm_activation, memberships, rule_activation, l2_penalty = model._forward_pass(X)
        predictions, probabilities = model.predict(X)

        self.assertEqual(output.shape, (5,))
        self.assertEqual(norm_activation.shape, (5, 4))
        self.assertEqual(memberships.shape, (5, 4, 8))
        self.assertEqual(rule_activation.shape, (5, 4))
        self.assertIsInstance(l2_penalty, float)
        self.assertEqual(predictions.shape, (5,))
        self.assertEqual(probabilities.shape, (5,))
        self.assertTrue(np.all(probabilities >= 0.0))
        self.assertTrue(np.all(probabilities <= 1.0))

    def test_fit_runs_on_synthetic_data(self):
        X, y = make_balanced_data(n_per_class=10, n_features=8)
        X_train, X_val = X[:16], X[16:]
        y_train, y_val = y[:16], y[16:]

        model = ANFISProOptimized(n_rules=4, n_epochs=5, initial_lr=0.01, n_features=8)
        model.fit(X_train, y_train, X_val, y_val, verbose=False)

        predictions, probabilities = model.predict(X_val)

        self.assertGreater(len(model.history["train_loss"]), 0)
        self.assertGreater(len(model.history["train_acc"]), 0)
        self.assertEqual(model.centers.shape, (4, 8))
        self.assertEqual(model.widths.shape, (4, 8))
        self.assertEqual(predictions.shape, y_val.shape)
        self.assertEqual(probabilities.shape, y_val.shape)

    def test_pipeline_runs_with_temp_dataset(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            dataset_path = temp_path / "dataset_corrigido_20260225_004659.csv"

            X, y = make_balanced_data(n_per_class=20, n_features=8)
            df = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)])
            df["label"] = y
            df.to_csv(dataset_path, index=False)

            current_dir = Path.cwd()
            try:
                os.chdir(temp_path)
                with patch("anfis_optimized.EnsembleANFIS", DummyEnsemble):
                    ensemble, scaler, selector, metrics = run_anfis_optimization(
                        dataset_path=str(dataset_path),
                        test_size=0.2,
                        val_size=0.1,
                    )
            finally:
                os.chdir(current_dir)

            report_files = list(temp_path.glob("ANFIS_PRO_97_Report_*.txt"))

            self.assertIsInstance(ensemble, DummyEnsemble)
            self.assertTrue(ensemble.fit_called)
            self.assertEqual(ensemble.received_shapes["train"][1], 8)
            self.assertIsNotNone(scaler)
            self.assertIsNotNone(selector)
            self.assertIn("Test", metrics)
            self.assertIn("Accuracy", metrics["Test"])
            self.assertGreaterEqual(len(report_files), 1)


if __name__ == "__main__":
    unittest.main()