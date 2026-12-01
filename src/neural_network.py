"""A small fully connected MNIST network implemented with NumPy."""

from __future__ import annotations

import numpy as np

from src.activations import relu, relu_derivative, softmax
from src.loss import categorical_cross_entropy


class NeuralNetwork:
    """Two-layer MLP with a ReLU hidden layer and softmax output.

    The default architecture is ``784 -> 128 -> 10``. This class implements
    initialization, inference, and manual gradient calculation. It does not
    update parameters or implement a training loop.
    """

    def __init__(
        self,
        input_size: int = 784,
        hidden_size: int = 128,
        output_size: int = 10,
        seed: int | None = None,
    ) -> None:
        """Create the network and initialize its weights and biases.

        Hidden weights use He initialization for ReLU. Output weights use
        Xavier (Glorot) initialization. Both bias arrays start at zero.
        """
        for name, size in (
            ("input_size", input_size),
            ("hidden_size", hidden_size),
            ("output_size", output_size),
        ):
            if not isinstance(size, (int, np.integer)) or size <= 0:
                raise ValueError(f"{name} must be a positive integer; got {size!r}.")

        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.output_size = int(output_size)
        self.seed = seed

        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(
            loc=0.0,
            scale=np.sqrt(2.0 / self.input_size),
            size=(self.input_size, self.hidden_size),
        )
        self.b1 = np.zeros((1, self.hidden_size), dtype=np.float64)
        self.W2 = rng.normal(
            loc=0.0,
            scale=np.sqrt(2.0 / (self.hidden_size + self.output_size)),
            size=(self.hidden_size, self.output_size),
        )
        self.b2 = np.zeros((1, self.output_size), dtype=np.float64)

        # Forward-pass cache used by backward() to calculate gradients.
        self.X: np.ndarray | None = None
        self.Z1: np.ndarray | None = None
        self.A1: np.ndarray | None = None
        self.Z2: np.ndarray | None = None
        self.A2: np.ndarray | None = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Return class probabilities for a feature vector or batch.

        A single feature vector with shape ``(input_size,)`` is treated as a
        batch containing one sample. The returned array always has shape
        ``(N, output_size)``. Intermediate arrays are cached on the instance.
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[np.newaxis, :]
        if X.ndim != 2 or X.shape[1] != self.input_size:
            raise ValueError(
                f"Expected input with shape (N, {self.input_size}) "
                f"or ({self.input_size},); got {X.shape}."
            )
        if not np.all(np.isfinite(X)):
            raise ValueError("Input features must contain only finite values.")

        self.X = X.copy()
        self.Z1 = self.X @ self.W1 + self.b1
        self.A1 = relu(self.Z1)
        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = softmax(self.Z2)
        return self.A2

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return the most likely class index for each input sample."""
        return np.argmax(self.forward(X), axis=1)

    def backward(self, y_true: np.ndarray) -> dict[str, np.ndarray]:
        """Calculate mean-batch gradients for all weights and biases.

        Call :meth:`forward` first with the input batch that corresponds to
        ``y_true``. Targets should be one-hot rows with shape
        ``(batch_size, output_size)``. For a one-sample batch, a single
        one-hot vector with shape ``(output_size,)`` is also accepted.

        Returns
        -------
        dict[str, np.ndarray]
            Gradients of the batch-mean categorical cross-entropy, keyed by
            ``"W1"``, ``"b1"``, ``"W2"``, and ``"b2"``. Each array has the
            same shape as its corresponding parameter. This method only
            calculates gradients; it does not update any parameters.

        Raises
        ------
        ValueError
            If no forward pass has been performed, the batch is empty, or
            target shapes do not match the cached predictions.
        """
        cached_values = (self.X, self.Z1, self.A1, self.Z2, self.A2)
        if any(value is None for value in cached_values):
            raise ValueError("forward() must be called before backward().")

        # The cache check above narrows these values to arrays for both
        # humans and static type checkers.
        X, Z1, A1, A2 = self.X, self.Z1, self.A1, self.A2
        assert X is not None and Z1 is not None and A1 is not None and A2 is not None

        batch_size = X.shape[0]
        if batch_size == 0:
            raise ValueError("Cannot calculate gradients for an empty batch.")

        y_true = np.asarray(y_true, dtype=np.float64)
        if y_true.ndim == 1 and batch_size == 1:
            y_true = y_true[np.newaxis, :]
        if y_true.ndim != 2 or y_true.shape != A2.shape:
            raise ValueError(
                f"Expected y_true with shape {A2.shape}; got {y_true.shape}."
            )
        if not np.all(np.isfinite(y_true)):
            raise ValueError("y_true must contain only finite values.")

        # For softmax followed by categorical cross-entropy,
        # dL/dZ2 simplifies to (predictions - targets) / batch_size.
        dZ2 = (A2 - y_true) / batch_size
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * relu_derivative(Z1)
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    @staticmethod
    def compute_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute mean categorical cross-entropy for predicted probabilities."""
        return categorical_cross_entropy(y_true, y_pred)
