"""Download and parse the MNIST handwritten-digit dataset.

MNIST is distributed in the *IDX* binary format.  The files are gzip
compressed, so we use the standard-library :mod:`gzip` module to decompress
them and :mod:`struct` to read their big-endian headers.

IDX format
----------
Every IDX file starts with a 4-byte *magic number* that encodes both the
data type and the number of dimensions::

    magic = 0x00000803  -> unsigned bytes, 3 dimensions (images)
    magic = 0x00000801  -> unsigned bytes, 1 dimension  (labels)

Image file layout (``*-images-idx3-ubyte.gz``)::

    [ magic (4 bytes) ][ count (4) ][ rows (4) ][ cols (4) ][ pixels ... ]

``count`` images follow, each stored as ``rows * cols`` unsigned bytes in
row-major order (28 * 28 = 784 bytes per image).

Label file layout (``*-labels-idx1-ubyte.gz``)::

    [ magic (4 bytes) ][ count (4) ][ labels ... ]

``count`` labels follow, each one unsigned byte in the range 0-9.

All integers are **big-endian** (network byte order), which is why the
:mod:`struct` format strings below start with ``>``.

This module deliberately uses only the Python standard library plus NumPy,
in line with the assignment's library restrictions.
"""

from __future__ import annotations

import gzip
import struct
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

# Public mirror of the original MNIST files.  The original LeCun host is
# frequently unavailable, so we use this well-known S3 mirror.
MNIST_BASE_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"

# Logical name -> file name.  Keeping the names in one place avoids typos.
MNIST_FILES: Dict[str, str] = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

# Magic numbers defined by the IDX specification.
_IDX_MAGIC_IMAGES = 0x00000803
_IDX_MAGIC_LABELS = 0x00000801

# Which magic number each logical file must contain.
_EXPECTED_MAGIC: Dict[str, int] = {
    "train_images": _IDX_MAGIC_IMAGES,
    "train_labels": _IDX_MAGIC_LABELS,
    "test_images": _IDX_MAGIC_IMAGES,
    "test_labels": _IDX_MAGIC_LABELS,
}

_DOWNLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB


class MNISTDownloadError(RuntimeError):
    """Raised when an MNIST file cannot be downloaded or validated."""


def read_idx_images(path: str | Path) -> np.ndarray:
    """Read an IDX image file and return a ``uint8`` array of images.

    Parameters
    ----------
    path:
        Path to a gzip-compressed ``*-images-idx3-ubyte.gz`` file.

    Returns
    -------
    numpy.ndarray
        Array with shape ``(count, rows, cols)`` and dtype ``uint8``.
        For MNIST this is ``(60000, 28, 28)`` for training and
        ``(10000, 28, 28)`` for testing.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the gzip stream is corrupt, the magic number is wrong, the header
        is truncated, the pixel count is wrong, or extra bytes are present.

    Notes
    -----
    The file is opened with :func:`gzip.open`, which transparently
    decompresses it.  ``struct.unpack(">IIII", header)`` reads four
    unsigned 32-bit big-endian integers (``I`` = 4-byte unsigned int,
    ``>`` = big-endian).
    """
    path = Path(path)

    try:
        with gzip.open(path, "rb") as file:
            # 4 integers * 4 bytes = 16-byte image header.
            header = file.read(16)
            if len(header) != 16:
                raise ValueError(
                    f"Malformed IDX image header in '{path}': expected 16 bytes, "
                    f"got {len(header)}."
                )

            magic, count, rows, cols = struct.unpack(">IIII", header)

            if magic != _IDX_MAGIC_IMAGES:
                raise ValueError(
                    f"Invalid IDX image magic number in '{path}': "
                    f"expected 0x{_IDX_MAGIC_IMAGES:08X}, got 0x{magic:08X}."
                )
            if count <= 0 or rows <= 0 or cols <= 0:
                raise ValueError(
                    f"Invalid IDX image dimensions in '{path}': "
                    f"count={count}, rows={rows}, cols={cols}."
                )

            expected_bytes = count * rows * cols
            raw_pixels = file.read(expected_bytes)
            if len(raw_pixels) != expected_bytes:
                raise ValueError(
                    f"Truncated IDX image file '{path}': expected "
                    f"{expected_bytes} pixel bytes, got {len(raw_pixels)}."
                )

            # A valid IDX file must end exactly after the pixel data.
            if file.read(1):
                raise ValueError(
                    f"Unexpected trailing bytes in IDX image file '{path}'."
                )
    except FileNotFoundError:
        raise
    except (OSError, EOFError) as exc:
        # gzip.BadGzipFile is a subclass of OSError.
        raise ValueError(f"Could not read IDX image file '{path}': {exc}") from exc

    # np.frombuffer is zero-copy, so .copy() gives us an independent, writable
    # array that does not keep the decompressed byte buffer alive.
    # Shape: (count, rows, cols) -> (60000, 28, 28) for the training set.
    return np.frombuffer(raw_pixels, dtype=np.uint8).reshape(count, rows, cols).copy()


def read_idx_labels(path: str | Path) -> np.ndarray:
    """Read an IDX label file and return a ``uint8`` array of labels.

    Parameters
    ----------
    path:
        Path to a gzip-compressed ``*-labels-idx1-ubyte.gz`` file.

    Returns
    -------
    numpy.ndarray
        Array with shape ``(count,)`` and dtype ``uint8``.
        For MNIST this is ``(60000,)`` for training and ``(10000,)`` for
        testing.  Each value is a digit in ``0..9``.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the gzip stream is corrupt, the magic number is wrong, the header
        is truncated, the label count is wrong, or extra bytes are present.
    """
    path = Path(path)

    try:
        with gzip.open(path, "rb") as file:
            # 2 integers * 4 bytes = 8-byte label header.
            header = file.read(8)
            if len(header) != 8:
                raise ValueError(
                    f"Malformed IDX label header in '{path}': expected 8 bytes, "
                    f"got {len(header)}."
                )

            magic, count = struct.unpack(">II", header)

            if magic != _IDX_MAGIC_LABELS:
                raise ValueError(
                    f"Invalid IDX label magic number in '{path}': "
                    f"expected 0x{_IDX_MAGIC_LABELS:08X}, got 0x{magic:08X}."
                )
            if count <= 0:
                raise ValueError(
                    f"Invalid IDX label count in '{path}': count={count}."
                )

            raw_labels = file.read(count)
            if len(raw_labels) != count:
                raise ValueError(
                    f"Truncated IDX label file '{path}': expected {count} "
                    f"labels, got {len(raw_labels)}."
                )

            if file.read(1):
                raise ValueError(
                    f"Unexpected trailing bytes in IDX label file '{path}'."
                )
    except FileNotFoundError:
        raise
    except (OSError, EOFError) as exc:
        raise ValueError(f"Could not read IDX label file '{path}': {exc}") from exc

    # Shape: (count,) -> (60000,) for the training set.
    return np.frombuffer(raw_labels, dtype=np.uint8).copy()


def _validate_idx_file(path: Path, magic: int) -> bool:
    """Return ``True`` if ``path`` is a readable, complete IDX file.

    Validation reads the header *and* streams through the payload, which
    catches truncated downloads and corrupt gzip streams without holding the
    full decompressed array in memory.
    """
    try:
        with gzip.open(path, "rb") as file:
            if magic == _IDX_MAGIC_LABELS:
                header = file.read(8)
                if len(header) != 8:
                    return False
                actual_magic, count = struct.unpack(">II", header)
                expected_bytes = count
            else:
                header = file.read(16)
                if len(header) != 16:
                    return False
                actual_magic, count, rows, cols = struct.unpack(">IIII", header)
                expected_bytes = count * rows * cols

            if (
                actual_magic != magic
                or count <= 0
                or expected_bytes <= 0
            ):
                return False

            remaining = expected_bytes
            while remaining > 0:
                chunk = file.read(min(_DOWNLOAD_CHUNK_SIZE, remaining))
                if not chunk:
                    return False
                remaining -= len(chunk)

            # The payload must end exactly at EOF.
            return file.read(1) == b""
    except (OSError, EOFError, struct.error):
        return False


def download_file(
    url: str,
    destination: str | Path,
    *,
    timeout: float = 60.0,
    chunk_size: int = _DOWNLOAD_CHUNK_SIZE,
    verbose: bool = False,
) -> Path:
    """Download ``url`` to ``destination`` atomically.

    The response is written to ``<destination>.part`` first and renamed only
    after the transfer completes.  A failed or partial download therefore
    never looks like a valid cache file on the next run.

    Parameters
    ----------
    url:
        HTTP(S) URL to download.
    destination:
        Final path on disk.
    timeout:
        Socket timeout in seconds.
    chunk_size:
        Number of bytes read per iteration.
    verbose:
        If ``True``, print a simple progress indicator.

    Returns
    -------
    pathlib.Path
        The final destination path.

    Raises
    ------
    MNISTDownloadError
        If the network request fails, the file is empty, or the local write
        fails.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_name(destination.name + ".part")

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "mnist-from-scratch/1.0"},
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            total_header = response.headers.get("Content-Length")
            total = int(total_header) if total_header and total_header.isdigit() else None

            downloaded = 0
            with temp_path.open("wb") as output:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    output.write(chunk)
                    downloaded += len(chunk)

                    if verbose and total:
                        percent = 100.0 * downloaded / total
                        print(
                            f"\r  {destination.name}: "
                            f"{downloaded:,}/{total:,} bytes ({percent:5.1f}%)",
                            end="",
                            flush=True,
                        )

        if verbose and total:
            print()  # finish the progress line
        if verbose:
            print(f"  saved {downloaded:,} bytes")
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        temp_path.unlink(missing_ok=True)
        raise MNISTDownloadError(f"Failed to download '{url}': {exc}") from exc

    if not temp_path.exists() or temp_path.stat().st_size == 0:
        temp_path.unlink(missing_ok=True)
        raise MNISTDownloadError(f"Downloaded file is empty: '{url}'.")

    # os.replace semantics: atomically move the completed file into place.
    temp_path.replace(destination)
    return destination


def download_mnist(
    data_dir: str | Path = "data/mnist",
    *,
    force: bool = False,
    verbose: bool = False,
) -> Dict[str, Path]:
    """Ensure all four MNIST files exist locally, downloading when needed.

    Existing files are validated first (gzip readable, IDX header correct,
    payload complete).  Valid files are never re-downloaded unless
    ``force=True``.

    Parameters
    ----------
    data_dir:
        Directory where the ``.gz`` files are stored.  Created if missing.
    force:
        Re-download even if a valid cached file exists.
    verbose:
        Print progress information.

    Returns
    -------
    dict
        Mapping of logical names (``"train_images"``, ``"train_labels"``,
        ``"test_images"``, ``"test_labels"``) to :class:`pathlib.Path`
        objects.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, Path] = {}

    for key, filename in MNIST_FILES.items():
        destination = data_dir / filename
        magic = _EXPECTED_MAGIC[key]

        if (
            not force
            and destination.exists()
            and _validate_idx_file(destination, magic)
        ):
            if verbose:
                print(f"[cached]   {filename}")
        else:
            if verbose:
                print(f"[download] {filename}")
            download_file(
                MNIST_BASE_URL + filename,
                destination,
                verbose=verbose,
            )
            if not _validate_idx_file(destination, magic):
                destination.unlink(missing_ok=True)
                raise MNISTDownloadError(
                    f"Downloaded file failed IDX validation: '{destination}'."
                )

        paths[key] = destination

    return paths


def _validate_image_label_pair(
    images: np.ndarray,
    labels: np.ndarray,
    split_name: str,
) -> None:
    """Raise ``ValueError`` if images and labels do not describe a dataset."""
    if images.ndim != 3:
        raise ValueError(
            f"{split_name} images must have shape (N, rows, cols); "
            f"got {images.shape}."
        )
    if labels.ndim != 1:
        raise ValueError(
            f"{split_name} labels must have shape (N,); got {labels.shape}."
        )
    if images.shape[0] != labels.shape[0]:
        raise ValueError(
            f"{split_name} has {images.shape[0]} images but "
            f"{labels.shape[0]} labels."
        )


def load_mnist(
    data_dir: str | Path = "data/mnist",
    *,
    download: bool = True,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the four MNIST splits as NumPy arrays.

    Parameters
    ----------
    data_dir:
        Directory containing the four ``.gz`` files.
    download:
        If ``True`` (default), download any missing files first.
        If ``False``, raise ``FileNotFoundError`` when a file is missing.
    verbose:
        Print download progress.

    Returns
    -------
    tuple of numpy.ndarray
        ``(X_train, y_train, X_test, y_test)`` where

        * ``X_train`` has shape ``(60000, 28, 28)``, dtype ``uint8``
        * ``y_train`` has shape ``(60000,)``, dtype ``uint8``
        * ``X_test``  has shape ``(10000, 28, 28)``, dtype ``uint8``
        * ``y_test``  has shape ``(10000,)``, dtype ``uint8``

    Raises
    ------
    FileNotFoundError
        If ``download=False`` and one or more files are missing.
    MNISTDownloadError
        If a download or post-download validation fails.
    ValueError
        If image and label counts disagree, or a file is malformed.
    """
    data_dir = Path(data_dir)

    if download:
        paths = download_mnist(data_dir, verbose=verbose)
    else:
        paths = {key: data_dir / filename for key, filename in MNIST_FILES.items()}
        missing = [str(path) for path in paths.values() if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing MNIST file(s):\n  " + "\n  ".join(missing)
            )

    X_train = read_idx_images(paths["train_images"])
    y_train = read_idx_labels(paths["train_labels"])
    X_test = read_idx_images(paths["test_images"])
    y_test = read_idx_labels(paths["test_labels"])

    _validate_image_label_pair(X_train, y_train, "Training set")
    _validate_image_label_pair(X_test, y_test, "Test set")

    return X_train, y_train, X_test, y_test
