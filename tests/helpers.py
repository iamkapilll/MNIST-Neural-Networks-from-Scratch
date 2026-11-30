"""Helpers for building tiny synthetic IDX files in unit tests.

The tests must not depend on downloading the real 11 MB MNIST archive.  These
helpers write gzip-compressed files that follow the exact IDX layout, so the
real parsers can be exercised on small, fast, deterministic data.
"""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np

IDX_MAGIC_IMAGES = 0x00000803
IDX_MAGIC_LABELS = 0x00000801


def write_idx_images(path: str | Path, images: np.ndarray) -> Path:
    """Write ``(N, rows, cols)`` images to a gzip-compressed IDX file."""
    images = np.asarray(images, dtype=np.uint8)
    if images.ndim != 3:
        raise ValueError(f"Expected (N, rows, cols) images; got {images.shape}.")

    count, rows, cols = images.shape
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with gzip.open(path, "wb") as file:
        file.write(struct.pack(">IIII", IDX_MAGIC_IMAGES, count, rows, cols))
        file.write(images.tobytes())
    return path


def write_idx_labels(path: str | Path, labels: np.ndarray) -> Path:
    """Write ``(N,)`` labels to a gzip-compressed IDX file."""
    labels = np.asarray(labels, dtype=np.uint8)
    if labels.ndim != 1:
        raise ValueError(f"Expected (N,) labels; got {labels.shape}.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with gzip.open(path, "wb") as file:
        file.write(struct.pack(">II", IDX_MAGIC_LABELS, labels.shape[0]))
        file.write(labels.tobytes())
    return path


def create_synthetic_mnist(
    data_dir: str | Path,
    *,
    train_count: int = 20,
    test_count: int = 8,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a complete four-file synthetic MNIST directory.

    Returns the raw arrays written: ``(X_train, y_train, X_test, y_test)``.
    """
    data_dir = Path(data_dir)
    rng = np.random.default_rng(seed)

    X_train = rng.integers(0, 256, size=(train_count, 28, 28), dtype=np.uint8)
    y_train = rng.integers(0, 10, size=train_count, dtype=np.uint8)
    X_test = rng.integers(0, 256, size=(test_count, 28, 28), dtype=np.uint8)
    y_test = rng.integers(0, 10, size=test_count, dtype=np.uint8)

    write_idx_images(data_dir / "train-images-idx3-ubyte.gz", X_train)
    write_idx_labels(data_dir / "train-labels-idx1-ubyte.gz", y_train)
    write_idx_images(data_dir / "t10k-images-idx3-ubyte.gz", X_test)
    write_idx_labels(data_dir / "t10k-labels-idx1-ubyte.gz", y_test)

    return X_train, y_train, X_test, y_test
