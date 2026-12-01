"""Tests for pickle-free neural-network persistence."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.model_io import load_model, save_model
from src.neural_network import NeuralNetwork


class ModelPersistenceTests(unittest.TestCase):
    def test_save_and_load_preserve_architecture_parameters_and_predictions(self) -> None:
        network = NeuralNetwork(input_size=4, hidden_size=3, output_size=2, seed=10)
        X = np.random.default_rng(11).random((5, 4))
        expected_predictions = network.predict(X)

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "nested" / "network.npz"
            saved_path = save_model(network, path)
            restored = load_model(saved_path)

        self.assertEqual(
            (restored.input_size, restored.hidden_size, restored.output_size),
            (4, 3, 2),
        )
        for name in ("W1", "b1", "W2", "b2"):
            np.testing.assert_array_equal(getattr(restored, name), getattr(network, name))
        np.testing.assert_array_equal(restored.predict(X), expected_predictions)

    def test_loads_into_a_compatible_network_and_rejects_incompatible_one(self) -> None:
        source = NeuralNetwork(input_size=4, hidden_size=3, output_size=2, seed=1)
        compatible = NeuralNetwork(input_size=4, hidden_size=3, output_size=2, seed=2)
        incompatible = NeuralNetwork(input_size=4, hidden_size=5, output_size=2, seed=2)

        with tempfile.TemporaryDirectory() as temp_dir:
            path = save_model(source, Path(temp_dir) / "model.npz")
            returned = load_model(path, network=compatible)
            snapshots = {
                name: getattr(incompatible, name).copy()
                for name in ("W1", "b1", "W2", "b2")
            }
            with self.assertRaisesRegex(ValueError, "architecture does not match"):
                load_model(path, network=incompatible)

        self.assertIs(returned, compatible)
        for name in ("W1", "b1", "W2", "b2"):
            np.testing.assert_array_equal(getattr(compatible, name), getattr(source, name))
            np.testing.assert_array_equal(getattr(incompatible, name), snapshots[name])

    def test_archive_contains_numeric_arrays_loadable_without_pickle(self) -> None:
        network = NeuralNetwork(input_size=2, hidden_size=2, output_size=2, seed=3)

        with tempfile.TemporaryDirectory() as temp_dir:
            path = save_model(network, Path(temp_dir) / "model.npz")
            with np.load(path, allow_pickle=False) as archive:
                self.assertEqual(int(archive["format_version"]), 1)
                self.assertEqual(int(archive["input_size"]), 2)
                self.assertEqual(int(archive["hidden_size"]), 2)
                self.assertEqual(int(archive["output_size"]), 2)
                for name in ("W1", "b1", "W2", "b2"):
                    self.assertNotEqual(archive[name].dtype, object)


if __name__ == "__main__":
    unittest.main()
