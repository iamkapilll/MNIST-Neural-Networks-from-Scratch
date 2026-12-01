"""Unit tests for :mod:`src.neural_network`."""

from __future__ import annotations

import unittest

import numpy as np

from src.loss import categorical_cross_entropy
from src.neural_network import NeuralNetwork


class NeuralNetworkTests(unittest.TestCase):
    def test_default_architecture_and_parameter_shapes(self) -> None:
        network = NeuralNetwork(seed=1)

        self.assertEqual(
            (network.input_size, network.hidden_size, network.output_size),
            (784, 128, 10),
        )
        self.assertEqual(network.W1.shape, (784, 128))
        self.assertEqual(network.b1.shape, (1, 128))
        self.assertEqual(network.W2.shape, (128, 10))
        self.assertEqual(network.b2.shape, (1, 10))

    def test_hidden_weights_follow_he_variance(self) -> None:
        input_size = 400
        network = NeuralNetwork(input_size=input_size, hidden_size=200, seed=9)

        self.assertAlmostEqual(
            float(np.var(network.W1)),
            2.0 / input_size,
            delta=0.001,
        )
        self.assertGreater(np.count_nonzero(network.W1), 0)

    def test_output_weights_follow_xavier_variance_and_biases_start_at_zero(
        self,
    ) -> None:
        network = NeuralNetwork(input_size=200, hidden_size=128, output_size=10, seed=9)
        expected_variance = 2.0 / (128 + 10)

        self.assertAlmostEqual(float(np.var(network.W2)), expected_variance, delta=0.01)
        np.testing.assert_array_equal(network.b1, np.zeros((1, 128)))
        np.testing.assert_array_equal(network.b2, np.zeros((1, 10)))

    def test_initialization_is_reproducible_by_seed(self) -> None:
        first = NeuralNetwork(seed=42)
        second = NeuralNetwork(seed=42)

        np.testing.assert_array_equal(first.W1, second.W1)
        np.testing.assert_array_equal(first.W2, second.W2)

    def test_different_seeds_produce_different_weights(self) -> None:
        first = NeuralNetwork(seed=42)
        second = NeuralNetwork(seed=7)

        self.assertFalse(np.array_equal(first.W1, second.W1))
        self.assertFalse(np.array_equal(first.W2, second.W2))

    def test_forward_pass_returns_batch_probabilities_and_caches_values(self) -> None:
        network = NeuralNetwork(seed=3)
        X = np.random.default_rng(4).random((5, 784))
        original = X.copy()

        probabilities = network.forward(X)

        self.assertEqual(probabilities.shape, (5, 10))
        np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(5))
        self.assertTrue(np.all(np.isfinite(probabilities)))
        np.testing.assert_array_equal(X, original)
        self.assertEqual(network.X.shape, (5, 784))
        self.assertEqual(network.Z1.shape, (5, 128))
        self.assertEqual(network.A1.shape, (5, 128))
        self.assertEqual(network.Z2.shape, (5, 10))
        self.assertEqual(network.A2.shape, (5, 10))

    def test_forward_pass_accepts_single_sample_vector(self) -> None:
        network = NeuralNetwork(input_size=4, hidden_size=3, output_size=2, seed=3)

        probabilities = network.forward(np.array([0.0, 1.0, 0.5, 0.25]))

        self.assertEqual(probabilities.shape, (1, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), [1.0])

    def test_predict_returns_valid_digit_indices(self) -> None:
        network = NeuralNetwork(seed=3)
        predictions = network.predict(np.zeros((4, 784)))

        self.assertEqual(predictions.shape, (4,))
        self.assertTrue(np.issubdtype(predictions.dtype, np.integer))
        self.assertTrue(np.all((predictions >= 0) & (predictions <= 9)))

    def test_compute_loss_uses_categorical_cross_entropy(self) -> None:
        y_true = np.array([[1.0, 0.0], [0.0, 1.0]])
        y_pred = np.array([[0.7, 0.3], [0.2, 0.8]])

        self.assertEqual(
            NeuralNetwork.compute_loss(y_true, y_pred),
            categorical_cross_entropy(y_true, y_pred),
        )

    def test_rejects_invalid_input_dimensions_and_nonfinite_values(self) -> None:
        network = NeuralNetwork(input_size=4, hidden_size=3, output_size=2, seed=3)

        with self.assertRaisesRegex(ValueError, "Expected input"):
            network.forward(np.zeros((2, 5)))
        with self.assertRaisesRegex(ValueError, "finite"):
            network.forward(np.array([[0.0, 1.0, np.nan, 2.0]]))

    def test_rejects_nonpositive_layer_sizes(self) -> None:
        with self.assertRaisesRegex(ValueError, "hidden_size"):
            NeuralNetwork(hidden_size=0)


if __name__ == "__main__":
    unittest.main()
