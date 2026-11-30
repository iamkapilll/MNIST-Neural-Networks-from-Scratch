"""Unit tests for :mod:`src.data_loader`.

All tests use synthetic IDX files, so no network access is required.
"""

from __future__ import annotations

import gzip
import struct
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import numpy as np

from src import data_loader
from src.data_loader import (
    MNISTDownloadError,
    download_file,
    download_mnist,
    load_mnist,
    read_idx_images,
    read_idx_labels,
)
from tests.helpers import (
    IDX_MAGIC_IMAGES,
    IDX_MAGIC_LABELS,
    create_synthetic_mnist,
    write_idx_images,
    write_idx_labels,
)


class ReadIdxImagesTests(unittest.TestCase):
    """Tests for the IDX image parser."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_parses_header_shape_and_pixels(self) -> None:
        images = np.arange(3 * 28 * 28, dtype=np.uint16).reshape(3, 28, 28)
        images = (images % 256).astype(np.uint8)
        path = write_idx_images(self.root / "images.gz", images)

        parsed = read_idx_images(path)

        self.assertEqual(parsed.shape, (3, 28, 28))
        self.assertEqual(parsed.dtype, np.uint8)
        np.testing.assert_array_equal(parsed, images)
        # Returned array must be writable and independent of the file buffer.
        self.assertTrue(parsed.flags.writeable)

    def test_rejects_wrong_magic_number(self) -> None:
        path = self.root / "bad-images.gz"
        with gzip.open(path, "wb") as file:
            file.write(struct.pack(">IIII", 0xDEADBEEF, 1, 28, 28))
            file.write(bytes(28 * 28))

        with self.assertRaisesRegex(ValueError, "magic number"):
            read_idx_images(path)

    def test_rejects_truncated_header(self) -> None:
        path = self.root / "short-header.gz"
        with gzip.open(path, "wb") as file:
            file.write(b"\x00\x00\x08")

        with self.assertRaisesRegex(ValueError, "header"):
            read_idx_images(path)

    def test_rejects_truncated_pixel_payload(self) -> None:
        path = self.root / "short-pixels.gz"
        with gzip.open(path, "wb") as file:
            file.write(struct.pack(">IIII", IDX_MAGIC_IMAGES, 2, 2, 2))
            file.write(b"\x01\x02\x03")  # 3 bytes instead of 8

        with self.assertRaisesRegex(ValueError, "Truncated"):
            read_idx_images(path)

    def test_rejects_trailing_bytes(self) -> None:
        path = self.root / "extra-bytes.gz"
        with gzip.open(path, "wb") as file:
            file.write(struct.pack(">IIII", IDX_MAGIC_IMAGES, 1, 1, 1))
            file.write(b"\x05")
            file.write(b"\x06")

        with self.assertRaisesRegex(ValueError, "trailing"):
            read_idx_images(path)

    def test_rejects_zero_dimensions(self) -> None:
        path = self.root / "zero-dim.gz"
        with gzip.open(path, "wb") as file:
            file.write(struct.pack(">IIII", IDX_MAGIC_IMAGES, 1, 0, 28))

        with self.assertRaisesRegex(ValueError, "dimensions"):
            read_idx_images(path)

    def test_missing_file_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            read_idx_images(self.root / "does-not-exist.gz")


class ReadIdxLabelsTests(unittest.TestCase):
    """Tests for the IDX label parser."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_parses_labels(self) -> None:
        labels = np.array([0, 3, 9, 7, 5], dtype=np.uint8)
        path = write_idx_labels(self.root / "labels.gz", labels)

        parsed = read_idx_labels(path)

        self.assertEqual(parsed.shape, (5,))
        self.assertEqual(parsed.dtype, np.uint8)
        np.testing.assert_array_equal(parsed, labels)

    def test_rejects_wrong_magic_number(self) -> None:
        path = self.root / "bad-labels.gz"
        with gzip.open(path, "wb") as file:
            file.write(struct.pack(">II", 0x12345678, 2))
            file.write(b"\x01\x02")

        with self.assertRaisesRegex(ValueError, "magic number"):
            read_idx_labels(path)

    def test_rejects_truncated_label_payload(self) -> None:
        path = self.root / "short-labels.gz"
        with gzip.open(path, "wb") as file:
            file.write(struct.pack(">II", IDX_MAGIC_LABELS, 4))
            file.write(b"\x01\x02")

        with self.assertRaisesRegex(ValueError, "Truncated"):
            read_idx_labels(path)

    def test_rejects_trailing_bytes(self) -> None:
        path = self.root / "extra-label-bytes.gz"
        with gzip.open(path, "wb") as file:
            file.write(struct.pack(">II", IDX_MAGIC_LABELS, 1))
            file.write(b"\x01\x02")

        with self.assertRaisesRegex(ValueError, "trailing"):
            read_idx_labels(path)


class LoadMnistTests(unittest.TestCase):
    """End-to-end tests for loading a synthetic four-file dataset."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_loads_expected_shapes_and_values(self) -> None:
        expected = create_synthetic_mnist(
            self.root, train_count=20, test_count=7, seed=1
        )

        X_train, y_train, X_test, y_test = load_mnist(self.root, download=False)

        self.assertEqual(X_train.shape, (20, 28, 28))
        self.assertEqual(y_train.shape, (20,))
        self.assertEqual(X_test.shape, (7, 28, 28))
        self.assertEqual(y_test.shape, (7,))

        np.testing.assert_array_equal(X_train, expected[0])
        np.testing.assert_array_equal(y_train, expected[1])
        np.testing.assert_array_equal(X_test, expected[2])
        np.testing.assert_array_equal(y_test, expected[3])

    def test_rejects_image_label_count_mismatch(self) -> None:
        create_synthetic_mnist(self.root, train_count=20, test_count=7)
        # Overwrite the training labels with one fewer entry.
        write_idx_labels(
            self.root / "train-labels-idx1-ubyte.gz",
            np.zeros(19, dtype=np.uint8),
        )

        with self.assertRaisesRegex(ValueError, "images but"):
            load_mnist(self.root, download=False)

    def test_missing_files_raise_file_not_found(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "Missing MNIST"):
            load_mnist(self.root, download=False)


class DownloadTests(unittest.TestCase):
    """Tests for caching, download failure handling, and validation."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    @mock.patch("src.data_loader.download_file")
    def test_does_not_redownload_valid_cached_files(self, mock_download: mock.Mock) -> None:
        create_synthetic_mnist(self.root, train_count=5, test_count=3)

        paths = download_mnist(self.root)

        self.assertEqual(len(paths), 4)
        mock_download.assert_not_called()

    @mock.patch("src.data_loader.urllib.request.urlopen")
    def test_download_failure_raises_and_cleans_temp_file(
        self, mock_urlopen: mock.Mock
    ) -> None:
        mock_urlopen.side_effect = urllib.error.URLError("network unavailable")
        destination = self.root / "missing.gz"

        with self.assertRaises(MNISTDownloadError):
            download_file("https://example.invalid/missing.gz", destination)

        self.assertFalse(destination.exists())
        self.assertFalse((self.root / "missing.gz.part").exists())

    def test_invalid_cached_file_is_replaced(self) -> None:
        # Corrupt the first file; download_file is mocked to write a valid one.
        create_synthetic_mnist(self.root, train_count=5, test_count=3)
        bad_path = self.root / "train-images-idx3-ubyte.gz"
        bad_path.write_bytes(b"not a gzip file")

        def fake_download(url: str, destination: Path, **kwargs: object) -> Path:
            if "train-images" in str(destination):
                write_idx_images(
                    destination, np.zeros((5, 28, 28), dtype=np.uint8)
                )
            elif "train-labels" in str(destination):
                write_idx_labels(destination, np.zeros(5, dtype=np.uint8))
            elif "t10k-images" in str(destination):
                write_idx_images(
                    destination, np.zeros((3, 28, 28), dtype=np.uint8)
                )
            else:
                write_idx_labels(destination, np.zeros(3, dtype=np.uint8))
            return Path(destination)

        with mock.patch(
            "src.data_loader.download_file", side_effect=fake_download
        ) as mock_download:
            download_mnist(self.root)

        self.assertEqual(mock_download.call_count, 1)
        self.assertGreater(bad_path.stat().st_size, 0)
        # The repaired file must now parse.
        self.assertEqual(read_idx_images(bad_path).shape, (5, 28, 28))

    def test_validate_rejects_corrupt_gzip(self) -> None:
        corrupt = self.root / "corrupt.gz"
        corrupt.write_bytes(b"definitely not gzip")

        self.assertFalse(data_loader._validate_idx_file(corrupt, IDX_MAGIC_IMAGES))

    def test_validate_rejects_truncated_payload(self) -> None:
        path = self.root / "truncated.gz"
        with gzip.open(path, "wb") as file:
            file.write(struct.pack(">IIII", IDX_MAGIC_IMAGES, 1, 2, 2))
            file.write(b"\x00\x01")

        self.assertFalse(data_loader._validate_idx_file(path, IDX_MAGIC_IMAGES))


if __name__ == "__main__":
    unittest.main()
