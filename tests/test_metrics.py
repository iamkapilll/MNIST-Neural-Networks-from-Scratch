"""Tests for NumPy classification metrics."""

from __future__ import annotations

import unittest

import numpy as np

from src.metrics import classification_metrics, confusion_matrix


class ClassificationMetricsTests(unittest.TestCase):
    def test_confusion_matrix_and_classification_scores(self) -> None:
        y_true = np.array([0, 0, 1, 1, 2])
        y_pred = np.array([0, 1, 1, 1, 0])

        matrix = confusion_matrix(y_true, y_pred, num_classes=3)
        metrics = classification_metrics(y_true, y_pred, num_classes=3)

        np.testing.assert_array_equal(
            matrix,
            np.array([[1, 1, 0], [0, 2, 0], [1, 0, 0]]),
        )
        np.testing.assert_array_equal(metrics["confusion_matrix"], matrix)
        self.assertAlmostEqual(metrics["accuracy"], 0.6)
        np.testing.assert_allclose(metrics["precision"], [0.5, 2.0 / 3.0, 0.0])
        np.testing.assert_allclose(metrics["recall"], [0.5, 1.0, 0.0])
        np.testing.assert_allclose(metrics["f1"], [0.5, 0.8, 0.0])
        self.assertAlmostEqual(metrics["macro_precision"], 7.0 / 18.0)
        self.assertAlmostEqual(metrics["macro_recall"], 0.5)
        self.assertAlmostEqual(metrics["macro_f1"], 1.3 / 3.0)

    def test_zero_denominators_produce_zero_scores(self) -> None:
        metrics = classification_metrics(
            np.array([0, 0]),
            np.array([0, 1]),
            num_classes=3,
        )

        np.testing.assert_allclose(metrics["precision"], [1.0, 0.0, 0.0])
        np.testing.assert_allclose(metrics["recall"], [0.5, 0.0, 0.0])
        np.testing.assert_allclose(metrics["f1"], [2.0 / 3.0, 0.0, 0.0])
        self.assertTrue(np.all(np.isfinite(metrics["precision"])))
        self.assertTrue(np.all(np.isfinite(metrics["recall"])))
        self.assertTrue(np.all(np.isfinite(metrics["f1"])))

    def test_rejects_mismatched_or_out_of_range_labels(self) -> None:
        with self.assertRaisesRegex(ValueError, "matching shapes"):
            confusion_matrix(np.array([0, 1]), np.array([0]), num_classes=2)
        with self.assertRaisesRegex(ValueError, r"in \[0, 1\]"):
            confusion_matrix(np.array([2]), np.array([0]), num_classes=2)


if __name__ == "__main__":
    unittest.main()
