"""Tests for mini-batch creation and the training pipeline."""

from __future__ import annotations

import unittest

import numpy as np

from src.neural_network import NeuralNetwork
from src.train import create_mini_batches, train_model


def make_training_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(91)
    X_train = rng.random((7, 3))
    Y_train = np.eye(3)[[0, 1, 2, 0, 1, 2, 0]]
    X_val = rng.random((4, 3))
    Y_val = np.eye(3)[[0, 2, 1, 0]]
    return X_train, Y_train, X_val, Y_val


class MiniBatchTests(unittest.TestCase):
    def test_keeps_final_incomplete_batch_and_input_label_pairs(self) -> None:
        X = np.arange(5).reshape(5, 1)
        Y = (X[:, 0] * 10).reshape(5, 1)

        batches = create_mini_batches(X, Y, batch_size=2)

        self.assertEqual([batch_X.shape[0] for batch_X, _ in batches], [2, 2, 1])
        for batch_X, batch_Y in batches:
            np.testing.assert_array_equal(batch_Y[:, 0], batch_X[:, 0] * 10)

    def test_shuffle_is_seedable_and_keeps_pairs_aligned(self) -> None:
        X = np.arange(8).reshape(8, 1)
        Y = (X[:, 0] + 100).reshape(8, 1)

        first = create_mini_batches(
            X, Y, 3, shuffle=True, rng=np.random.default_rng(17)
        )
        second = create_mini_batches(
            X, Y, 3, shuffle=True, rng=np.random.default_rng(17)
        )

        for (first_X, first_Y), (second_X, second_Y) in zip(first, second):
            np.testing.assert_array_equal(first_X, second_X)
            np.testing.assert_array_equal(first_Y, second_Y)
            np.testing.assert_array_equal(first_Y[:, 0], first_X[:, 0] + 100)

    def test_mini_batch_creation_rejects_invalid_batch_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "batch_size"):
            create_mini_batches(np.ones((2, 1)), np.ones((2, 1)), 0)


class TrainingTests(unittest.TestCase):
    def test_tracks_losses_accuracy_and_changes_weights(self) -> None:
        X_train, Y_train, X_val, Y_val = make_training_data()
        network = NeuralNetwork(input_size=3, hidden_size=5, output_size=3, seed=12)
        initial_parameters = {
            name: getattr(network, name).copy() for name in ("W1", "b1", "W2", "b2")
        }

        history = train_model(
            network,
            X_train,
            Y_train,
            X_val,
            Y_val,
            epochs=1,
            batch_size=3,
            learning_rate=0.1,
            seed=31,
        )

        self.assertEqual(history["epochs_completed"], 1)
        self.assertEqual(len(history["train_loss"]), 1)
        self.assertEqual(len(history["val_loss"]), 1)
        self.assertEqual(len(history["val_accuracy"]), 1)
        self.assertTrue(np.isfinite(history["train_loss"][0]))
        self.assertTrue(np.isfinite(history["val_loss"][0]))
        self.assertGreaterEqual(history["val_accuracy"][0], 0.0)
        self.assertLessEqual(history["val_accuracy"][0], 1.0)
        for name in ("W1", "W2"):
            self.assertFalse(np.array_equal(getattr(network, name), initial_parameters[name]))
        expected_accuracy = np.mean(
            network.predict(X_val) == np.argmax(Y_val, axis=1)
        )
        self.assertEqual(history["val_accuracy"][0], expected_accuracy)

    def test_training_is_reproducible_with_fixed_model_and_shuffle_seeds(self) -> None:
        X_train, Y_train, X_val, Y_val = make_training_data()
        first = NeuralNetwork(input_size=3, hidden_size=5, output_size=3, seed=22)
        second = NeuralNetwork(input_size=3, hidden_size=5, output_size=3, seed=22)

        first_history = train_model(
            first, X_train, Y_train, X_val, Y_val,
            epochs=3, batch_size=4, learning_rate=0.05, seed=23,
        )
        second_history = train_model(
            second, X_train, Y_train, X_val, Y_val,
            epochs=3, batch_size=4, learning_rate=0.05, seed=23,
        )

        self.assertEqual(first_history, second_history)
        for name in ("W1", "b1", "W2", "b2"):
            np.testing.assert_array_equal(getattr(first, name), getattr(second, name))

    def test_early_stopping_restores_best_validation_checkpoint(self) -> None:
        X_train = np.array([[1.0, 0.0], [0.0, 1.0]])
        Y_train = np.eye(2)[[0, 0]]
        X_val = X_train.copy()
        Y_val = np.eye(2)[[1, 1]]
        network = NeuralNetwork(input_size=2, hidden_size=5, output_size=2, seed=7)
        history = train_model(
            network,
            X_train,
            Y_train,
            X_val,
            Y_val,
            epochs=20,
            batch_size=2,
            learning_rate=0.2,
            patience=2,
            seed=8,
        )

        self.assertTrue(history["stopped_early"])
        self.assertLess(history["epochs_completed"], 20)
        self.assertLessEqual(history["best_epoch"], history["epochs_completed"])

        replay = NeuralNetwork(input_size=2, hidden_size=5, output_size=2, seed=7)
        replay_history = train_model(
            replay,
            X_train,
            Y_train,
            X_val,
            Y_val,
            epochs=history["best_epoch"],
            batch_size=2,
            learning_rate=0.2,
            patience=None,
            seed=8,
        )
        self.assertEqual(replay_history["best_epoch"], history["best_epoch"])
        for name in ("W1", "b1", "W2", "b2"):
            np.testing.assert_allclose(getattr(network, name), getattr(replay, name))

    def test_rejects_mismatched_dataset_shapes(self) -> None:
        X_train, Y_train, X_val, Y_val = make_training_data()
        network = NeuralNetwork(input_size=3, hidden_size=5, output_size=3, seed=2)

        with self.assertRaisesRegex(ValueError, "same number of samples"):
            train_model(
                network,
                X_train,
                Y_train[:-1],
                X_val,
                Y_val,
                epochs=1,
            )


if __name__ == "__main__":
    unittest.main()
