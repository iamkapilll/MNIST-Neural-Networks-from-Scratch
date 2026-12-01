"""Safe NumPy persistence for :class:`src.neural_network.NeuralNetwork`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.neural_network import NeuralNetwork

_FORMAT_VERSION = 1
_PARAMETERS = ("W1", "b1", "W2", "b2")


def save_model(network: NeuralNetwork, path: str | Path) -> Path:
    """Save network parameters and architecture in a pickle-free ``.npz``.

    The destination's parent directory is created when needed. Parameters and
    metadata are stored as numeric NumPy arrays, so the archive can be opened
    with ``allow_pickle=False``.
    """
    if not isinstance(network, NeuralNetwork):
        raise ValueError("network must be a NeuralNetwork instance.")

    expected_shapes = {
        "W1": (network.input_size, network.hidden_size),
        "b1": (1, network.hidden_size),
        "W2": (network.hidden_size, network.output_size),
        "b2": (1, network.output_size),
    }
    parameters: dict[str, np.ndarray] = {}
    for name in _PARAMETERS:
        value = getattr(network, name)
        if not isinstance(value, np.ndarray) or value.shape != expected_shapes[name]:
            raise ValueError(
                f"Network parameter {name} must have shape {expected_shapes[name]}."
            )
        if (
            not np.issubdtype(value.dtype, np.number)
            or np.iscomplexobj(value)
            or not np.all(np.isfinite(value))
        ):
            raise ValueError(f"Network parameter {name} must contain finite real values.")
        parameters[name] = value

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as model_file:
        np.savez(
            model_file,
            format_version=np.asarray(_FORMAT_VERSION, dtype=np.int64),
            input_size=np.asarray(network.input_size, dtype=np.int64),
            hidden_size=np.asarray(network.hidden_size, dtype=np.int64),
            output_size=np.asarray(network.output_size, dtype=np.int64),
            **parameters,
        )
    return path


def _read_positive_integer(archive: np.lib.npyio.NpzFile, key: str) -> int:
    value = np.asarray(archive[key])
    if value.shape != () or not np.issubdtype(value.dtype, np.integer):
        raise ValueError(f"Model metadata {key!r} must be an integer scalar.")
    result = int(value.item())
    if result <= 0:
        raise ValueError(f"Model metadata {key!r} must be positive; got {result}.")
    return result


def load_model(
    path: str | Path,
    network: NeuralNetwork | None = None,
) -> NeuralNetwork:
    """Load an ``.npz`` model, optionally into a compatible network.

    When ``network`` is omitted, it is constructed from the architecture
    metadata in the file. When supplied, its layer sizes must match. Files are
    read with ``allow_pickle=False`` and every array is validated before the
    network is modified.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        required = {"format_version", "input_size", "hidden_size", "output_size", *_PARAMETERS}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"Model file is missing arrays: {sorted(missing)}.")

        version_array = np.asarray(archive["format_version"])
        if (
            version_array.shape != ()
            or not np.issubdtype(version_array.dtype, np.integer)
            or int(version_array.item()) != _FORMAT_VERSION
        ):
            raise ValueError("Unsupported or invalid model format version.")

        input_size = _read_positive_integer(archive, "input_size")
        hidden_size = _read_positive_integer(archive, "hidden_size")
        output_size = _read_positive_integer(archive, "output_size")
        expected_shapes = {
            "W1": (input_size, hidden_size),
            "b1": (1, hidden_size),
            "W2": (hidden_size, output_size),
            "b2": (1, output_size),
        }
        parameters: dict[str, np.ndarray] = {}
        for name, shape in expected_shapes.items():
            value = np.asarray(archive[name])
            if value.shape != shape:
                raise ValueError(
                    f"Saved parameter {name} must have shape {shape}; got {value.shape}."
                )
            if (
                not np.issubdtype(value.dtype, np.number)
                or np.iscomplexobj(value)
                or not np.all(np.isfinite(value))
            ):
                raise ValueError(f"Saved parameter {name} must contain finite real values.")
            parameters[name] = value.astype(np.float64, copy=True)

    if network is None:
        network = NeuralNetwork(
            input_size=input_size,
            hidden_size=hidden_size,
            output_size=output_size,
            seed=0,
        )
    elif not isinstance(network, NeuralNetwork):
        raise ValueError("network must be a NeuralNetwork instance.")
    elif (network.input_size, network.hidden_size, network.output_size) != (
        input_size,
        hidden_size,
        output_size,
    ):
        raise ValueError(
            "Provided network architecture does not match the saved model: "
            f"expected {(input_size, hidden_size, output_size)}, got "
            f"{(network.input_size, network.hidden_size, network.output_size)}."
        )

    for name, value in parameters.items():
        getattr(network, name)[:] = value
    network.X = network.Z1 = network.A1 = network.Z2 = network.A2 = None
    return network
