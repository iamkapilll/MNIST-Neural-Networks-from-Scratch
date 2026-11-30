"""Preprocess MNIST into model-ready NumPy arrays.

Pipeline
--------
1. Load raw ``uint8`` images ``(N, 28, 28)`` and labels ``(N,)``.
2. Flatten each image to 784 features: ``(N, 784)``.
3. Normalize pixel values from ``0..255`` to ``0.0..1.0``.
4. Split the *training* set into train/validation (55,000 / 5,000).
5. One-hot encode labels: ``(N,)`` -> ``(N, 10)``.

The test set is only flattened and normalized; it never participates in the
train/validation split, so it stays a clean held-out set.

Running this module directly performs the whole pipeline, prints a summary,
and saves a grid of sample digits to ``results/sample_digits.png``::

    python -m src.preprocessing
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from src.data_loader import load_mnist

# MNIST-specific constants.  They make the shapes below easy to read.
IMAGE_SIDE = 28
NUM_FEATURES = IMAGE_SIDE * IMAGE_SIDE  # 784
NUM_CLASSES = 10
MAX_PIXEL_VALUE = 255.0

DatasetBundle = Dict[str, np.ndarray]


def flatten_images(images: np.ndarray) -> np.ndarray:
    """Flatten ``(N, 28, 28)`` images into ``(N, 784)`` feature rows.

    Parameters
    ----------
    images:
        Array with shape ``(N, rows, cols)``.

    Returns
    -------
    numpy.ndarray
        Array with shape ``(N, rows * cols)``.  For MNIST this is
        ``(N, 784)``.  Row-major (C) order matches the IDX storage order, so
        pixel ``(r, c)`` lands at index ``r * 28 + c``.

    Why flatten?
        A fully connected layer expects each sample to be a vector.  The
        spatial structure is discarded here; that is acceptable for an MLP.

    Raises
    ------
    ValueError
        If ``images`` is not a 3-dimensional array.
    """
    images = np.asarray(images)
    if images.ndim != 3:
        raise ValueError(
            f"Expected images with shape (N, rows, cols); got {images.shape}."
        )

    # reshape returns a view when possible; shape: (N, 28, 28) -> (N, 784).
    return images.reshape(images.shape[0], -1)


def normalize_pixels(
    pixels: np.ndarray,
    max_value: float = MAX_PIXEL_VALUE,
) -> np.ndarray:
    """Scale pixel values into the range ``[0.0, 1.0]``.

    Parameters
    ----------
    pixels:
        Array of raw pixel values, normally ``uint8`` in ``0..255``.
    max_value:
        Value that maps to ``1.0``.  Defaults to ``255.0``.

    Returns
    -------
    numpy.ndarray
        ``float32`` array with the same shape as ``pixels``.

    Why normalize?
        Large input values make gradients large and training unstable.
        Scaling to ``0..1`` keeps activations and gradients in a reasonable
        range and generally speeds up convergence.

    Raises
    ------
    ValueError
        If any pixel is negative or greater than ``max_value``.
    """
    pixels = np.asarray(pixels)

    if pixels.size > 0:
        minimum = pixels.min()
        maximum = pixels.max()
        if minimum < 0 or maximum > max_value:
            raise ValueError(
                f"Pixel values must be in [0, {max_value}]; "
                f"got [{minimum}, {maximum}]."
            )

    # astype creates a float32 copy; dividing by np.float32 keeps float32.
    # Shape is unchanged, e.g. (55000, 784) -> (55000, 784).
    return pixels.astype(np.float32) / np.float32(max_value)


def one_hot_encode(
    labels: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> np.ndarray:
    """Convert integer class labels into one-hot row vectors.

    Parameters
    ----------
    labels:
        Integer array with shape ``(N,)`` and values in
        ``0 .. num_classes - 1``.
    num_classes:
        Number of classes (10 for MNIST).

    Returns
    -------
    numpy.ndarray
        ``float32`` array with shape ``(N, num_classes)``.  For MNIST this is
        ``(N, 10)`` and every row sums to ``1.0``.

    Why one-hot?
        The softmax output layer produces one probability per class.  To
        compute cross-entropy we compare those probabilities with a target
        row that has a single ``1.0`` at the correct class.

    Examples
    --------
    >>> one_hot_encode(np.array([0, 2]), num_classes=3)
    array([[1., 0., 0.],
           [0., 0., 1.]], dtype=float32)

    Raises
    ------
    ValueError
        If ``labels`` is not 1-dimensional, is not an integer array, or
        contains a value outside ``0 .. num_classes - 1``.
    """
    labels = np.asarray(labels)

    if labels.ndim != 1:
        raise ValueError(
            f"Expected labels with shape (N,); got {labels.shape}."
        )
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(
            f"Labels must have an integer dtype; got {labels.dtype}."
        )
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive; got {num_classes}.")
    if labels.size > 0 and (labels.min() < 0 or labels.max() >= num_classes):
        raise ValueError(
            f"Labels must be in [0, {num_classes - 1}]; "
            f"got [{labels.min()}, {labels.max()}]."
        )

    # Allocate an (N, num_classes) matrix of zeros, then place a 1.0 in the
    # column named by each label.  Fancy indexing updates one cell per row.
    encoded = np.zeros((labels.shape[0], num_classes), dtype=np.float32)
    encoded[np.arange(labels.shape[0]), labels] = 1.0
    return encoded


def split_train_validation(
    X: np.ndarray,
    y: np.ndarray,
    val_size: int = 5000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle and split arrays into training and validation portions.

    Parameters
    ----------
    X:
        Feature array with shape ``(N, ...)``.
    y:
        Label array with shape ``(N,)``, or any array whose first axis
        matches ``X``.
    val_size:
        Number of samples reserved for validation (default 5,000).
    seed:
        Random seed for reproducibility (default 42).

    Returns
    -------
    tuple
        ``(X_train, y_train, X_val, y_val)``.  For the default MNIST setup
        this is::

            X_train (55000, 784), y_train (55000, ...)
            X_val   ( 5000, 784), y_val   ( 5000, ...)

    Why shuffle?
        The raw MNIST file is ordered in a way that is not guaranteed to be
        class-balanced.  Shuffling before splitting avoids a validation set
        that accidentally contains only a few digit classes.

    Why ``np.random.default_rng(seed)``?
        It creates an independent generator.  Calling this function twice
        with the same seed yields exactly the same split, which makes
        experiments reproducible without touching NumPy's global RNG state.

    Raises
    ------
    ValueError
        If ``X`` and ``y`` have different first-axis lengths, or if
        ``val_size`` is not strictly between 0 and ``N``.
    """
    X = np.asarray(X)
    y = np.asarray(y)

    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"X and y must contain the same number of samples; "
            f"got {X.shape[0]} and {y.shape[0]}."
        )

    n_samples = X.shape[0]
    if not 0 < val_size < n_samples:
        raise ValueError(
            f"val_size must be between 1 and {n_samples - 1}; got {val_size}."
        )

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)

    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    return (
        X[train_indices],
        y[train_indices],
        X[val_indices],
        y[val_indices],
    )


def labels_from_one_hot(Y: np.ndarray) -> np.ndarray:
    """Recover integer labels from a one-hot matrix.

    Parameters
    ----------
    Y:
        One-hot array with shape ``(N, num_classes)``.

    Returns
    -------
    numpy.ndarray
        Integer array with shape ``(N,)`` containing the index of the
        maximum value in each row.

    This is useful for inspection and for accuracy calculations; it does not
    modify the one-hot data used for training.
    """
    Y = np.asarray(Y)
    if Y.ndim != 2:
        raise ValueError(
            f"Expected one-hot labels with shape (N, num_classes); got {Y.shape}."
        )
    return np.argmax(Y, axis=1)


def prepare_datasets(
    data_dir: str | Path = "data/mnist",
    *,
    val_size: int = 5000,
    seed: int = 42,
    download: bool = True,
    verbose: bool = False,
) -> DatasetBundle:
    """Run the complete Phase 1 preprocessing pipeline.

    Parameters
    ----------
    data_dir:
        Directory containing the MNIST ``.gz`` files.
    val_size:
        Validation-set size carved out of the 60,000 training images.
    seed:
        Random seed for the reproducible train/validation split.
    download:
        Download missing MNIST files when ``True``.
    verbose:
        Print download progress.

    Returns
    -------
    dict
        Dictionary with the following arrays::

            X_train (55000, 784) float32   Y_train (55000, 10) float32
            X_val   ( 5000, 784) float32   Y_val   ( 5000, 10) float32
            X_test  (10000, 784) float32   Y_test  (10000, 10) float32

    The test set is never included in the split, so it remains untouched by
    training and validation.
    """
    X_train_raw, y_train_raw, X_test_raw, y_test_raw = load_mnist(
        data_dir,
        download=download,
        verbose=verbose,
    )

    # Shape: (60000, 28, 28) -> (60000, 784); (55000, 784) after the split.
    X_train_flat = flatten_images(X_train_raw)
    # Shape: (10000, 28, 28) -> (10000, 784).
    X_test_flat = flatten_images(X_test_raw)

    # Cast to float32 and scale to [0, 1].
    X_train = normalize_pixels(X_train_flat)
    X_test = normalize_pixels(X_test_flat)

    # Split only the training pool; the test set stays separate.
    # Shapes: X_train (55000, 784), X_val (5000, 784).
    X_train, y_train, X_val, y_val = split_train_validation(
        X_train,
        y_train_raw,
        val_size=val_size,
        seed=seed,
    )

    return {
        "X_train": X_train,
        "Y_train": one_hot_encode(y_train),
        "X_val": X_val,
        "Y_val": one_hot_encode(y_val),
        "X_test": X_test,
        "Y_test": one_hot_encode(y_test_raw),
    }


def summarize_dataset(bundle: DatasetBundle) -> None:
    """Print counts, shapes, ranges, and the first ten labels.

    This is the textual half of the Phase 1 dataset inspection.  It does not
    change any data.
    """
    X_train = bundle["X_train"]
    X_val = bundle["X_val"]
    X_test = bundle["X_test"]
    Y_train = bundle["Y_train"]

    train_labels = labels_from_one_hot(Y_train)

    print("MNIST dataset summary")
    print("---------------------")
    print(f"Training images:   {X_train.shape[0]:,}")
    print(f"Validation images: {X_val.shape[0]:,}")
    print(f"Test images:       {X_test.shape[0]:,}")
    print(
        f"Image dimensions:  {IMAGE_SIDE} x {IMAGE_SIDE} "
        f"({NUM_FEATURES} flattened features)"
    )
    print(
        f"Pixel value range: [{X_train.min():.1f}, {X_train.max():.1f}] "
        "(normalized)"
    )
    print(f"X_train shape:     {X_train.shape}")
    print(f"Y_train shape:     {Y_train.shape}")
    print(f"First 10 labels:   {train_labels[:10].tolist()}")
    print("First 10 one-hot encoded labels:")
    # astype(int) prints compact 0/1 rows instead of 0.0/1.0 rows.
    print(Y_train[:10].astype(int))


def plot_sample_digits(
    X: np.ndarray,
    labels: np.ndarray,
    save_path: str | Path = "results/sample_digits.png",
    n: int = 10,
    show: bool = False,
) -> Path:
    """Plot the first ``n`` flattened digits in a grid and save the figure.

    Parameters
    ----------
    X:
        Flattened images with shape ``(N, 784)``, normalized to ``[0, 1]``.
    labels:
        Integer labels with shape ``(N,)``.
    save_path:
        Output image path.  Parent directories are created automatically.
    n:
        Number of digits to show (default 10, laid out as 2 x 5).
    show:
        If ``True``, also open an interactive window.  By default the figure
        is only saved, which works on headless machines.

    Returns
    -------
    pathlib.Path
        Path to the saved PNG.
    """
    # Import Matplotlib lazily so unit tests that only exercise preprocessing
    # do not pay the import cost or require a display.
    import matplotlib

    if not show:
        matplotlib.use("Agg")  # headless backend; must precede pyplot import

    import matplotlib.pyplot as plt

    X = np.asarray(X)
    labels = np.asarray(labels)

    if X.ndim != 2 or X.shape[1] != NUM_FEATURES:
        raise ValueError(
            f"Expected flattened images with shape (N, {NUM_FEATURES}); "
            f"got {X.shape}."
        )
    if labels.ndim != 1 or labels.shape[0] < n:
        raise ValueError(
            f"Expected at least {n} labels with shape (N,); got {labels.shape}."
        )
    if not 0 < n <= X.shape[0]:
        raise ValueError(f"n must be between 1 and {X.shape[0]}; got {n}.")

    # Shape: (n, 784) -> (n, 28, 28) for imshow.
    images = X[:n].reshape(n, IMAGE_SIDE, IMAGE_SIDE)

    columns = 5
    rows = (n + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(2 * columns, 2 * rows))
    axes = np.ravel(axes)

    for axis, image, label in zip(axes, images, labels[:n]):
        axis.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
        axis.set_title(f"Label: {int(label)}")
        axis.axis("off")

    # Hide any unused subplot cells (e.g. when n is not a multiple of 5).
    for axis in axes[n:]:
        axis.axis("off")

    figure.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(figure)
    return save_path


def inspect_dataset(
    bundle: DatasetBundle,
    save_path: str | Path = "results/sample_digits.png",
    show: bool = False,
) -> Path:
    """Print dataset statistics and save a grid of ten sample digits.

    Combines :func:`summarize_dataset` and :func:`plot_sample_digits` so the
    Phase 1 inspection can be triggered with one call.

    Returns
    -------
    pathlib.Path
        Path to the saved sample-grid image.
    """
    summarize_dataset(bundle)
    return plot_sample_digits(
        bundle["X_train"],
        labels_from_one_hot(bundle["Y_train"]),
        save_path=save_path,
        n=10,
        show=show,
    )


def main() -> None:
    """Run preprocessing end-to-end and perform the dataset inspection."""
    print("Preparing MNIST (download + preprocess)...")
    bundle = prepare_datasets(verbose=True)
    print()

    figure_path = inspect_dataset(bundle)
    print(f"\nSaved sample digit grid to: {figure_path}")


if __name__ == "__main__":
    main()
