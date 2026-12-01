"""Loss functions for the NumPy neural network."""

from __future__ import annotations

import numpy as np


def categorical_cross_entropy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Return the mean categorical cross-entropy for a batch.

    ``y_true`` contains one-hot target rows and ``y_pred`` contains
    corresponding probability rows. A single pair of one-dimensional rows
    is also accepted. Predictions are clipped before taking logarithms so
    that a zero probability produces a finite loss.

    Raises
    ------
    ValueError
        If the arrays do not have matching sample and class dimensions, or
        if the batch is empty.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if y_true.ndim == 1 and y_pred.ndim == 1:
        y_true = y_true[np.newaxis, :]
        y_pred = y_pred[np.newaxis, :]
    if y_true.ndim != 2 or y_pred.ndim != 2:
        raise ValueError(
            "Expected y_true and y_pred to have shape (N, classes) "
            "or matching one-dimensional class rows."
        )
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred must have matching shapes; "
            f"got {y_true.shape} and {y_pred.shape}."
        )
    if y_true.shape[0] == 0 or y_true.shape[1] == 0:
        raise ValueError("Cross-entropy requires a non-empty batch and classes.")
    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred)):
        raise ValueError("y_true and y_pred must contain only finite values.")

    safe_predictions = np.clip(y_pred, 1e-12, 1.0 - 1e-12)
    sample_losses = -np.sum(y_true * np.log(safe_predictions), axis=1)
    return float(np.mean(sample_losses))
