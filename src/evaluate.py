"""Final evaluation helpers for a trained NumPy neural network."""

from __future__ import annotations

import numpy as np

from src.metrics import classification_metrics
from src.neural_network import NeuralNetwork


def evaluate_model(
    network: NeuralNetwork,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    *,
    batch_size: int = 1024,
) -> dict[str, np.ndarray | float]:
    """Evaluate a selected model once over a held-out feature/one-hot-label set.

    Samples are forwarded in batches to limit memory use. The function does
    not train or modify model parameters. ``Y_test`` is expected to contain
    one-hot targets; predictions and targets are converted to class indices
    before the NumPy metrics are calculated.
    """
    if not isinstance(network, NeuralNetwork):
        raise ValueError("network must be a NeuralNetwork instance.")
    if (
        isinstance(batch_size, (bool, np.bool_))
        or not isinstance(batch_size, (int, np.integer))
        or batch_size <= 0
    ):
        raise ValueError(f"batch_size must be a positive integer; got {batch_size!r}.")

    X_test = np.asarray(X_test, dtype=np.float64)
    Y_test = np.asarray(Y_test, dtype=np.float64)
    if X_test.ndim != 2 or X_test.shape[1] != network.input_size:
        raise ValueError(
            f"X_test must have shape (N, {network.input_size}); got {X_test.shape}."
        )
    if Y_test.ndim != 2 or Y_test.shape[1] != network.output_size:
        raise ValueError(
            f"Y_test must have shape (N, {network.output_size}); got {Y_test.shape}."
        )
    if X_test.shape[0] != Y_test.shape[0]:
        raise ValueError(
            f"X_test and Y_test must have matching sample counts; "
            f"got {X_test.shape[0]} and {Y_test.shape[0]}."
        )
    if X_test.shape[0] == 0:
        raise ValueError("Cannot evaluate an empty test set.")
    if not np.all(np.isfinite(X_test)) or not np.all(np.isfinite(Y_test)):
        raise ValueError("Test data must contain only finite values.")

    predictions: list[np.ndarray] = []
    for start in range(0, X_test.shape[0], int(batch_size)):
        predictions.append(network.predict(X_test[start : start + batch_size]))

    y_true = np.argmax(Y_test, axis=1)
    y_pred = np.concatenate(predictions)
    return classification_metrics(y_true, y_pred, num_classes=network.output_size)
