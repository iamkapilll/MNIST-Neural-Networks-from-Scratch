"""Tests for held-out model evaluation."""

from __future__ import annotations

import unittest

import numpy as np

from src.evaluate import evaluate_model
from src.neural_network import NeuralNetwork


class EvaluateModelTests(unittest.TestCase):
    def test_evaluates_batches_and_returns_all_required_metrics(self) -> None:
        network = NeuralNetwork(input_size=2, hidden_size=3, output_size=2, seed=5)
        network.W1.fill(0.0)
        network.b1.fill(0.0)
        network.W2.fill(0.0)
        network.b2.fill(0.0)
        X_test = np.arange(10, dtype=np.float64).reshape(5, 2)
        Y_test = np.eye(2)[[0, 1, 0, 1, 1]]
        parameter_snapshots = {
            name: getattr(network, name).copy() for name in ("W1", "b1", "W2", "b2")
        }

        metrics = evaluate_model(network, X_test, Y_test, batch_size=2)

        np.testing.assert_array_equal(
            metrics["confusion_matrix"], np.array([[2, 0], [3, 0]])
        )
        self.assertAlmostEqual(metrics["accuracy"], 0.4)
        np.testing.assert_allclose(metrics["precision"], [0.4, 0.0])
        np.testing.assert_allclose(metrics["recall"], [1.0, 0.0])
        np.testing.assert_allclose(metrics["f1"], [4.0 / 7.0, 0.0])
        self.assertAlmostEqual(metrics["macro_precision"], 0.2)
        self.assertAlmostEqual(metrics["macro_recall"], 0.5)
        self.assertAlmostEqual(metrics["macro_f1"], 2.0 / 7.0)
        for name, snapshot in parameter_snapshots.items():
            np.testing.assert_array_equal(getattr(network, name), snapshot)

    def test_rejects_bad_shapes_and_empty_test_sets(self) -> None:
        network = NeuralNetwork(input_size=2, hidden_size=3, output_size=2, seed=5)
        with self.assertRaisesRegex(ValueError, "matching sample counts"):
            evaluate_model(network, np.ones((2, 2)), np.ones((1, 2)))
        with self.assertRaisesRegex(ValueError, "empty test set"):
            evaluate_model(network, np.empty((0, 2)), np.empty((0, 2)))


if __name__ == "__main__":
    unittest.main()
