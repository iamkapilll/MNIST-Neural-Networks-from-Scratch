"""Unit tests for :mod:`src.activations`."""

from __future__ import annotations

import unittest

import numpy as np

from src.activations import relu, relu_derivative, softmax


class ReluTests(unittest.TestCase):
    def test_positive_negative_and_zero_values(self) -> None:
        values = np.array([-3.0, 0.0, 2.5])
        np.testing.assert_array_equal(relu(values), [0.0, 0.0, 2.5])

    def test_supports_multiple_dimensions_and_preserves_shape(self) -> None:
        values = np.arange(-8.0, 8.0).reshape(2, 2, 4)
        result = relu(values)

        self.assertEqual(result.shape, values.shape)
        np.testing.assert_array_equal(result, np.maximum(values, 0))

    def test_does_not_modify_input(self) -> None:
        values = np.array([[-2.0, 1.0], [0.0, 3.0]])
        original = values.copy()

        relu(values)

        np.testing.assert_array_equal(values, original)


class ReluDerivativeTests(unittest.TestCase):
    def test_returns_one_only_for_positive_values(self) -> None:
        values = np.array([-1.0, 0.0, 1.0, 3.0])
        np.testing.assert_array_equal(relu_derivative(values), [0.0, 0.0, 1.0, 1.0])

    def test_preserves_shape_and_does_not_modify_input(self) -> None:
        values = np.array([[-1.0, 2.0], [0.0, 4.0]])
        original = values.copy()
        result = relu_derivative(values)

        self.assertEqual(result.shape, values.shape)
        np.testing.assert_array_equal(values, original)


class SoftmaxTests(unittest.TestCase):
    def test_single_sample_probabilities(self) -> None:
        scores = np.array([1.0, 2.0, 3.0])

        probabilities = softmax(scores)

        expected = np.exp(scores - scores.max())
        expected /= expected.sum()
        np.testing.assert_allclose(probabilities, expected)
        self.assertEqual(probabilities.shape, scores.shape)

    def test_batch_is_normalized_row_by_row(self) -> None:
        scores = np.array([[1.0, 2.0, 3.0], [3.0, 1.0, 0.0]])

        probabilities = softmax(scores)

        self.assertEqual(probabilities.shape, scores.shape)
        np.testing.assert_allclose(probabilities.sum(axis=1), [1.0, 1.0])

    def test_is_stable_for_very_large_scores(self) -> None:
        probabilities = softmax(np.array([[10000.0, 10001.0, 9999.0]]))

        self.assertTrue(np.all(np.isfinite(probabilities)))
        np.testing.assert_allclose(probabilities.sum(axis=1), [1.0])

    def test_integer_scores_are_promoted_before_subtraction(self) -> None:
        probabilities = softmax(np.array([[1, 2, 3]], dtype=np.uint8))

        expected = np.exp(np.array([-2.0, -1.0, 0.0]))
        expected /= expected.sum()
        np.testing.assert_allclose(probabilities[0], expected)

    def test_does_not_modify_input(self) -> None:
        scores = np.array([[100.0, 101.0], [-20.0, 2.0]])
        original = scores.copy()

        softmax(scores)

        np.testing.assert_array_equal(scores, original)

    def test_rejects_empty_class_dimension(self) -> None:
        with self.assertRaises(ValueError):
            softmax(np.empty((2, 0)))


if __name__ == "__main__":
    unittest.main()
