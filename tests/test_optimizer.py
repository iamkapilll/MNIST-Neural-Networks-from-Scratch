"""Tests for the manual SGD optimizer."""

from __future__ import annotations

import unittest

import numpy as np

from src.neural_network import NeuralNetwork
from src.optimizer import SGD


class SGDTests(unittest.TestCase):
    def test_step_applies_parameter_minus_learning_rate_times_gradient(self) -> None:
        network = NeuralNetwork(input_size=2, hidden_size=3, output_size=2, seed=4)
        parameters = {
            name: getattr(network, name).copy() for name in ("W1", "b1", "W2", "b2")
        }
        gradients = {
            name: np.full_like(value, fill_value=index + 1.0)
            for index, (name, value) in enumerate(
                (name, getattr(network, name)) for name in ("W1", "b1", "W2", "b2")
            )
        }
        optimizer = SGD(learning_rate=0.125)

        optimizer.step(network, gradients)

        for index, name in enumerate(("W1", "b1", "W2", "b2"), start=1):
            np.testing.assert_allclose(
                getattr(network, name), parameters[name] - 0.125 * gradients[name]
            )

    def test_rejects_nonpositive_or_nonfinite_learning_rates(self) -> None:
        for learning_rate in (0.0, -0.1, np.nan, np.inf, -np.inf, True):
            with self.subTest(learning_rate=learning_rate):
                with self.assertRaisesRegex(ValueError, "learning_rate"):
                    SGD(learning_rate=learning_rate)

    def test_rejects_gradient_shape_mismatch_without_partial_update(self) -> None:
        network = NeuralNetwork(input_size=2, hidden_size=3, output_size=2, seed=4)
        snapshots = {
            name: getattr(network, name).copy() for name in ("W1", "b1", "W2", "b2")
        }
        gradients = {
            name: np.ones_like(getattr(network, name))
            for name in ("W1", "b1", "W2", "b2")
        }
        gradients["W2"] = np.ones((1, 1))

        with self.assertRaisesRegex(ValueError, "Gradient W2 must have shape"):
            SGD(learning_rate=0.1).step(network, gradients)

        for name, snapshot in snapshots.items():
            np.testing.assert_array_equal(getattr(network, name), snapshot)

    def test_rejects_missing_gradient_keys(self) -> None:
        network = NeuralNetwork(input_size=2, hidden_size=3, output_size=2, seed=4)
        gradients = {name: np.ones_like(getattr(network, name)) for name in ("W1", "b1", "W2")}

        with self.assertRaisesRegex(ValueError, "gradients must contain exactly"):
            SGD().step(network, gradients)

    def test_rejects_nonfinite_gradient_values(self) -> None:
        network = NeuralNetwork(input_size=2, hidden_size=3, output_size=2, seed=4)
        gradients = {
            name: np.ones_like(getattr(network, name))
            for name in ("W1", "b1", "W2", "b2")
        }
        gradients["b2"][0, 0] = np.nan

        with self.assertRaisesRegex(ValueError, "finite"):
            SGD().step(network, gradients)


if __name__ == "__main__":
    unittest.main()
