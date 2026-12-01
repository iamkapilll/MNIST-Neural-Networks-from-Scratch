"""Tests for manual backpropagation in :mod:`src.neural_network`."""

from __future__ import annotations

import unittest

import numpy as np

from src.neural_network import NeuralNetwork


def make_small_network() -> NeuralNetwork:
    """Return a deterministic small network with stable ReLU activations."""
    network = NeuralNetwork(input_size=3, hidden_size=4, output_size=3, seed=5)
    network.W1[:] = np.array(
        [
            [0.2, -0.3, 0.5, 0.1],
            [-0.4, 0.2, -0.1, 0.4],
            [0.3, 0.6, 0.2, -0.2],
        ]
    )
    network.b1[:] = np.array([[0.3, 0.5, 0.4, -0.5]])
    network.W2[:] = np.array(
        [
            [0.3, -0.2, 0.1],
            [-0.4, 0.5, 0.2],
            [0.2, 0.1, -0.3],
            [0.1, -0.2, 0.4],
        ]
    )
    network.b2[:] = np.array([[0.1, -0.1, 0.05]])
    return network


class BackpropagationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.X = np.array([[0.2, 0.7, 0.4], [0.8, 0.1, 0.3]])
        self.Y = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    def test_backward_requires_a_preceding_forward_pass(self) -> None:
        network = make_small_network()

        with self.assertRaisesRegex(ValueError, r"forward\(\) must be called"):
            network.backward(self.Y)

    def test_default_network_gradients_have_expected_shapes(self) -> None:
        network = NeuralNetwork(seed=23)
        X = np.random.default_rng(24).random((2, 784))
        y_true = np.eye(10)[[1, 8]]
        parameter_snapshots = {
            name: getattr(network, name).copy() for name in ("W1", "b1", "W2", "b2")
        }

        network.forward(X)
        gradients = network.backward(y_true)

        expected_shapes = {
            "W1": (784, 128),
            "b1": (1, 128),
            "W2": (128, 10),
            "b2": (1, 10),
        }
        for name, shape in expected_shapes.items():
            self.assertEqual(gradients[name].shape, shape)
            self.assertTrue(np.all(np.isfinite(gradients[name])))
            np.testing.assert_array_equal(getattr(network, name), parameter_snapshots[name])

    def test_single_sample_vector_returns_finite_gradients_without_updates(self) -> None:
        network = make_small_network()
        X = self.X[:1]
        y_true = self.Y[0]
        parameter_snapshots = {
            name: getattr(network, name).copy() for name in ("W1", "b1", "W2", "b2")
        }

        network.forward(X)
        gradients = network.backward(y_true)

        expected_shapes = {
            "W1": (3, 4),
            "b1": (1, 4),
            "W2": (4, 3),
            "b2": (1, 3),
        }
        self.assertEqual(set(gradients), set(expected_shapes))
        for name, shape in expected_shapes.items():
            self.assertEqual(gradients[name].shape, shape)
            self.assertTrue(np.all(np.isfinite(gradients[name])))
            np.testing.assert_array_equal(getattr(network, name), parameter_snapshots[name])

    def test_batch_gradients_are_mean_of_single_sample_gradients(self) -> None:
        network = make_small_network()
        parameter_snapshots = {
            name: getattr(network, name).copy() for name in ("W1", "b1", "W2", "b2")
        }

        network.forward(self.X)
        batch_gradients = network.backward(self.Y)

        single_gradients = {name: [] for name in batch_gradients}
        for x_row, y_row in zip(self.X, self.Y):
            network.forward(x_row)
            gradients = network.backward(y_row)
            for name, gradient in gradients.items():
                single_gradients[name].append(gradient)

        expected_shapes = {
            "W1": (3, 4),
            "b1": (1, 4),
            "W2": (4, 3),
            "b2": (1, 3),
        }
        for name, shape in expected_shapes.items():
            self.assertEqual(batch_gradients[name].shape, shape)
            self.assertTrue(np.all(np.isfinite(batch_gradients[name])))
            np.testing.assert_allclose(
                batch_gradients[name], np.mean(single_gradients[name], axis=0)
            )
            np.testing.assert_array_equal(getattr(network, name), parameter_snapshots[name])

    def test_backward_rejects_invalid_target_shapes_and_nonfinite_values(self) -> None:
        network = make_small_network()
        network.forward(self.X)

        with self.assertRaisesRegex(ValueError, "Expected y_true"):
            network.backward(np.zeros((2, 2)))
        with self.assertRaisesRegex(ValueError, "finite"):
            network.backward(np.array([[1.0, 0.0, 0.0], [np.nan, 0.0, 1.0]]))

    def test_backward_rejects_empty_cached_batch(self) -> None:
        network = make_small_network()
        network.forward(np.empty((0, 3)))

        with self.assertRaisesRegex(ValueError, "empty batch"):
            network.backward(np.empty((0, 3)))

    def test_gradients_match_central_finite_differences(self) -> None:
        network = make_small_network()
        network.forward(self.X)
        analytical = network.backward(self.Y)
        epsilon = 1e-5

        for name in ("W1", "b1", "W2", "b2"):
            parameter = getattr(network, name)
            original = parameter.copy()
            numerical = np.zeros_like(parameter)

            for index in np.ndindex(parameter.shape):
                parameter[index] = original[index] + epsilon
                loss_plus = network.compute_loss(self.Y, network.forward(self.X))
                parameter[index] = original[index] - epsilon
                loss_minus = network.compute_loss(self.Y, network.forward(self.X))
                parameter[index] = original[index]
                numerical[index] = (loss_plus - loss_minus) / (2.0 * epsilon)

            np.testing.assert_allclose(
                analytical[name], numerical, rtol=2e-5, atol=2e-7,
                err_msg=f"Finite-difference mismatch for {name}",
            )
            np.testing.assert_array_equal(parameter, original)


if __name__ == "__main__":
    unittest.main()
