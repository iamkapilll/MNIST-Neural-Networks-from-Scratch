"""Mini-batch SGD training for the NumPy MNIST neural network."""

from __future__ import annotations

import numpy as np

from src.neural_network import NeuralNetwork
from src.optimizer import SGD


def _require_positive_integer(name: str, value: int) -> None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer; got {value!r}.")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer; got {value!r}.")


def create_mini_batches(
    X: np.ndarray,
    Y: np.ndarray,
    batch_size: int,
    *,
    shuffle: bool = False,
    rng: np.random.Generator | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split paired sample arrays into mini-batches.

    The final batch is retained even when its sample count is less than
    ``batch_size``. When ``shuffle`` is true, one shared permutation keeps
    each input paired with its corresponding label.
    """
    _require_positive_integer("batch_size", batch_size)
    X = np.asarray(X)
    Y = np.asarray(Y)
    if X.ndim == 0 or Y.ndim == 0:
        raise ValueError("X and Y must have a sample axis.")
    if X.shape[0] != Y.shape[0]:
        raise ValueError(
            "X and Y must contain the same number of samples; "
            f"got {X.shape[0]} and {Y.shape[0]}."
        )
    if X.shape[0] == 0:
        raise ValueError("Cannot create mini-batches from an empty dataset.")

    indices = np.arange(X.shape[0])
    if shuffle:
        if rng is None:
            rng = np.random.default_rng()
        if not isinstance(rng, np.random.Generator):
            raise ValueError("rng must be a NumPy Generator when provided.")
        indices = rng.permutation(indices)

    return [
        (X[indices[start : start + batch_size]], Y[indices[start : start + batch_size]])
        for start in range(0, X.shape[0], batch_size)
    ]


def _prepare_dataset(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    input_size: int,
    output_size: int,
    name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and convert one feature/one-hot-label dataset pair."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != input_size:
        raise ValueError(
            f"{name} X must have shape (N, {input_size}); got {X.shape}."
        )
    if Y.ndim != 2 or Y.shape[1] != output_size:
        raise ValueError(
            f"{name} Y must have shape (N, {output_size}); got {Y.shape}."
        )
    if X.shape[0] != Y.shape[0]:
        raise ValueError(
            f"{name} X and Y must contain the same number of samples; "
            f"got {X.shape[0]} and {Y.shape[0]}."
        )
    if X.shape[0] == 0:
        raise ValueError(f"{name} dataset must not be empty.")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y)):
        raise ValueError(f"{name} data must contain only finite values.")
    return X, Y


def train_model(
    network: NeuralNetwork,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    *,
    epochs: int = 10,
    batch_size: int = 64,
    learning_rate: float = 0.01,
    patience: int | None = None,
    seed: int | None = 42,
) -> dict[str, list[float] | int | bool]:
    """Train ``network`` with shuffled mini-batch SGD and validation.

    The training arrays and validation arrays contain normalized feature rows
    and one-hot label rows. Training samples are shuffled once per epoch using
    a local NumPy random generator. Per-epoch losses and validation accuracy
    are returned in a history dictionary.

    The best checkpoint is the set of parameters with the lowest validation
    loss. If ``patience`` is set, training stops after that many consecutive
    epochs without a validation-loss improvement. The best parameters are
    restored before this function returns.

    Parameters
    ----------
    network:
        Network instance to train. Its initial weights are not reset.
    X_train, Y_train:
        Training features and one-hot targets.
    X_val, Y_val:
        Validation features and one-hot targets.
    epochs:
        Maximum number of complete passes over the training set.
    batch_size:
        Number of samples per update; the final smaller batch is included.
    learning_rate:
        Positive learning rate passed to :class:`src.optimizer.SGD`.
    patience:
        Number of consecutive non-improving validation epochs before stopping.
        ``None`` disables early stopping.
    seed:
        Seed for reproducible per-epoch shuffling. To reproduce the full run,
        initialize the network with a fixed seed as well.

    Returns
    -------
    dict
        ``train_loss``, ``val_loss``, and ``val_accuracy`` lists (one value
        per completed epoch), plus ``best_epoch``, ``epochs_completed``, and
        ``stopped_early``. Epoch numbers are one-based.
    """
    if not isinstance(network, NeuralNetwork):
        raise ValueError("network must be a NeuralNetwork instance.")
    _require_positive_integer("epochs", epochs)
    _require_positive_integer("batch_size", batch_size)
    if patience is not None:
        _require_positive_integer("patience", patience)

    X_train, Y_train = _prepare_dataset(
        X_train,
        Y_train,
        input_size=network.input_size,
        output_size=network.output_size,
        name="Training",
    )
    X_val, Y_val = _prepare_dataset(
        X_val,
        Y_val,
        input_size=network.input_size,
        output_size=network.output_size,
        name="Validation",
    )

    optimizer = SGD(learning_rate=learning_rate)
    rng = np.random.default_rng(seed)
    history: dict[str, list[float] | int | bool] = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "best_epoch": 0,
        "epochs_completed": 0,
        "stopped_early": False,
    }

    best_val_loss = float("inf")
    best_parameters: dict[str, np.ndarray] | None = None
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, int(epochs) + 1):
        epoch_loss_sum = 0.0
        for batch_X, batch_Y in create_mini_batches(
            X_train, Y_train, int(batch_size), shuffle=True, rng=rng
        ):
            probabilities = network.forward(batch_X)
            batch_loss = network.compute_loss(batch_Y, probabilities)
            gradients = network.backward(batch_Y)
            optimizer.step(network, gradients)
            epoch_loss_sum += batch_loss * batch_X.shape[0]

        mean_train_loss = epoch_loss_sum / X_train.shape[0]
        val_probabilities = network.forward(X_val)
        val_loss = network.compute_loss(Y_val, val_probabilities)
        val_accuracy = float(
            np.mean(
                np.argmax(val_probabilities, axis=1) == np.argmax(Y_val, axis=1)
            )
        )

        history["train_loss"].append(float(mean_train_loss))  # type: ignore[union-attr]
        history["val_loss"].append(float(val_loss))  # type: ignore[union-attr]
        history["val_accuracy"].append(val_accuracy)  # type: ignore[union-attr]
        history["epochs_completed"] = epoch

        if val_loss < best_val_loss:
            best_val_loss = float(val_loss)
            best_epoch = epoch
            best_parameters = {
                name: getattr(network, name).copy() for name in SGD._PARAMETERS
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if patience is not None and epochs_without_improvement >= patience:
            history["stopped_early"] = True
            break

    # At least one epoch always runs, so a best checkpoint has been recorded.
    assert best_parameters is not None
    for name, values in best_parameters.items():
        getattr(network, name)[:] = values

    # The last cached activations may have been computed using non-best
    # parameters. Require a fresh forward pass before any later backward call.
    network.X = network.Z1 = network.A1 = network.Z2 = network.A2 = None

    history["best_epoch"] = best_epoch
    return history
