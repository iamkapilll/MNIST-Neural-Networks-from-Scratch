"""Unit tests for :mod:`src.loss`."""

from __future__ import annotations

import unittest

import numpy as np

from src.loss import categorical_cross_entropy


class CategoricalCrossEntropyTests(unittest.TestCase):
    def test_known_batch_loss(self) -> None:
        y_true = np.array([[1.0, 0.0], [0.0, 1.0]])
        y_pred = np.array([[0.8, 0.2], [0.25, 0.75]])

        loss = categorical_cross_entropy(y_true, y_pred)

        self.assertAlmostEqual(loss, -(np.log(0.8) + np.log(0.75)) / 2)

    def test_confident_correct_predictions_have_small_loss(self) -> None:
        y_true = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        y_pred = np.array([[0.999, 0.0005, 0.0005], [0.0005, 0.999, 0.0005]])

        self.assertLess(categorical_cross_entropy(y_true, y_pred), 0.01)

    def test_incorrect_predictions_have_larger_loss(self) -> None:
        y_true = np.array([[1.0, 0.0]])
        correct = categorical_cross_entropy(y_true, np.array([[0.9, 0.1]]))
        incorrect = categorical_cross_entropy(y_true, np.array([[0.1, 0.9]]))

        self.assertGreater(incorrect, correct)

    def test_loss_is_averaged_over_batch(self) -> None:
        y_true = np.array([[1.0, 0.0], [0.0, 1.0]])
        y_pred = np.array([[0.5, 0.5], [0.25, 0.75]])
        first_loss = categorical_cross_entropy(y_true[:1], y_pred[:1])
        second_loss = categorical_cross_entropy(y_true[1:], y_pred[1:])

        self.assertAlmostEqual(
            categorical_cross_entropy(y_true, y_pred),
            (first_loss + second_loss) / 2,
        )

    def test_accepts_single_sample_vectors(self) -> None:
        loss = categorical_cross_entropy(np.array([0.0, 1.0]), np.array([0.2, 0.8]))

        self.assertAlmostEqual(loss, -np.log(0.8))

    def test_rejects_shape_mismatches(self) -> None:
        with self.assertRaisesRegex(ValueError, "matching shapes"):
            categorical_cross_entropy(np.zeros((2, 3)), np.zeros((2, 4)))
        with self.assertRaises(ValueError):
            categorical_cross_entropy(np.zeros((2, 3)), np.zeros((3,)))

    def test_zero_probabilities_produce_finite_loss(self) -> None:
        y_true = np.array([[1.0, 0.0], [0.0, 1.0]])
        y_pred = np.array([[0.0, 1.0], [1.0, 0.0]])

        loss = categorical_cross_entropy(y_true, y_pred)

        self.assertTrue(np.isfinite(loss))
        self.assertGreater(loss, 0.0)

    def test_rejects_empty_batch(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            categorical_cross_entropy(np.empty((0, 3)), np.empty((0, 3)))


if __name__ == "__main__":
    unittest.main()
