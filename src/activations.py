"""Activation functions used by the NumPy neural network."""

from __future__ import annotations

import numpy as np


def relu(z: np.ndarray) -> np.ndarray:
    """Apply the ReLU function element by element.

    Negative values become zero, while zero and positive values are
    preserved. The input array is not modified.
    """
    return np.maximum(np.asarray(z), 0)


def relu_derivative(z: np.ndarray) -> np.ndarray:
    """Return the derivative of ReLU: 1 where ``z > 0``, otherwise 0."""
    values = np.asarray(z)
    # A floating-point mask works directly in later gradient calculations.
    return (values > 0).astype(np.result_type(values.dtype, np.float32))


def softmax(scores: np.ndarray) -> np.ndarray:
    """Convert one score vector or a batch of score rows to probabilities.

    The maximum score in each sample is subtracted before exponentiation to
    avoid overflow. A one-dimensional input is treated as one sample; a
    two-dimensional input is normalized one row at a time.
    """
    scores = np.asarray(scores)
    if scores.ndim not in (1, 2):
        raise ValueError(
            "Expected scores with shape (classes,) or (N, classes); "
            f"got {scores.shape}."
        )
    if scores.shape[-1] == 0:
        raise ValueError("Softmax requires at least one class score.")
    if not np.issubdtype(scores.dtype, np.number) or np.iscomplexobj(scores):
        raise ValueError(f"Scores must be real numeric values; got {scores.dtype}.")

    # Promote integers before subtracting the maximum; unsigned integer
    # subtraction would otherwise wrap around for scores below that maximum.
    scores = scores.astype(np.float64, copy=False)
    shifted_scores = scores - np.max(scores, axis=-1, keepdims=True)
    exponentials = np.exp(shifted_scores)
    return exponentials / np.sum(exponentials, axis=-1, keepdims=True)
