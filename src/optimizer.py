"""Basic optimizers for the NumPy neural network."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


class SGD:
    """Stochastic gradient descent for a :class:`NeuralNetwork` instance.

    Each call to :meth:`step` applies one update using the supplied gradients::

        parameter = parameter - learning_rate * gradient

    The gradients are typically produced by ``network.backward(y_true)``.
    This optimizer has no momentum or other state.

    Parameters
    ----------
    learning_rate:
        A finite positive scalar controlling the size of each update.
    """

    _PARAMETERS = ("W1", "b1", "W2", "b2")

    def __init__(self, learning_rate: float = 0.01) -> None:
        if (
            isinstance(learning_rate, (bool, np.bool_))
            or not isinstance(learning_rate, (int, float, np.integer, np.floating))
            or not np.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            raise ValueError(
                "learning_rate must be a finite positive number; "
                f"got {learning_rate!r}."
            )
        self.learning_rate = float(learning_rate)

    def step(self, network: object, gradients: Mapping[str, np.ndarray]) -> None:
        """Update the network's weights and biases in place.

        All four named gradients must be present, finite, real-valued arrays
        with shapes matching ``W1``, ``b1``, ``W2``, and ``b2``. The complete
        gradient mapping is validated before any parameter is changed.

        Parameters
        ----------
        network:
            An object with writable NumPy arrays named ``W1``, ``b1``,
            ``W2``, and ``b2`` (normally a ``NeuralNetwork``).
        gradients:
            Mapping returned by ``network.backward(y_true)``.

        Raises
        ------
        ValueError
            If gradients are missing, have unexpected keys or shapes, or
            contain non-finite or non-real values.
        """
        if not isinstance(gradients, Mapping):
            raise ValueError("gradients must be a mapping of parameter names to arrays.")

        expected = set(self._PARAMETERS)
        supplied = set(gradients)
        if supplied != expected:
            missing = sorted(expected - supplied)
            unexpected = sorted(supplied - expected)
            raise ValueError(
                f"gradients must contain exactly {sorted(expected)}; "
                f"missing={missing}, unexpected={unexpected}."
            )

        validated: list[tuple[np.ndarray, np.ndarray]] = []
        for name in self._PARAMETERS:
            parameter = getattr(network, name, None)
            if not isinstance(parameter, np.ndarray):
                raise ValueError(f"network parameter {name} must be a NumPy array.")

            gradient = np.asarray(gradients[name])
            if gradient.shape != parameter.shape:
                raise ValueError(
                    f"Gradient {name} must have shape {parameter.shape}; "
                    f"got {gradient.shape}."
                )
            if not np.issubdtype(gradient.dtype, np.number) or np.iscomplexobj(gradient):
                raise ValueError(f"Gradient {name} must contain real numeric values.")
            if not np.all(np.isfinite(gradient)):
                raise ValueError(f"Gradient {name} must contain only finite values.")

            validated.append((parameter, gradient.astype(np.float64, copy=False)))

        for parameter, gradient in validated:
            parameter -= self.learning_rate * gradient
