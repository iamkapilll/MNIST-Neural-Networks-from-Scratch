"""Unit tests for :mod:`src.preprocessing`."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.preprocessing import (
    NUM_FEATURES,
    flatten_images,
    labels_from_one_hot,
    normalize_pixels,
    one_hot_encode,
    prepare_datasets,
    split_train_validation,
)
from tests.helpers import create_synthetic_mnist


class FlattenImagesTests(unittest.TestCase):
    def test_flattens_row_major(self) -> None:
        images = np.arange(2 * 28 * 28, dtype=np.uint16).reshape(2, 28, 28)

        flattened = flatten_images(images)

        self.assertEqual(flattened.shape, (2, NUM_FEATURES))
        # Pixel (r, c) must land at index r * 28 + c.
        np.testing.assert_array_equal(flattened[0], images[0].ravel())
        np.testing.assert_array_equal(flattened[1], images[1].ravel())

    def test_rejects_non_3d_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "3-dimensional|shape"):
            flatten_images(np.zeros((10, 784), dtype=np.uint8))


class NormalizePixelsTests(unittest.TestCase):
    def test_scales_0_255_to_0_1_float32(self) -> None:
        raw = np.array([[0, 255, 128]], dtype=np.uint8)

        normalized = normalize_pixels(raw)

        self.assertEqual(normalized.dtype, np.float32)
        self.assertEqual(normalized.shape, raw.shape)
        self.assertAlmostEqual(float(normalized[0, 0]), 0.0)
        self.assertAlmostEqual(float(normalized[0, 1]), 1.0)
        self.assertAlmostEqual(float(normalized[0, 2]), 128 / 255, places=6)

    def test_rejects_values_above_255(self) -> None:
        with self.assertRaisesRegex(ValueError, "Pixel values"):
            normalize_pixels(np.array([0, 256], dtype=np.uint16))

    def test_rejects_negative_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "Pixel values"):
            normalize_pixels(np.array([-1, 0], dtype=np.int16))


class OneHotEncodeTests(unittest.TestCase):
    def test_encodes_rows_correctly(self) -> None:
        labels = np.array([0, 3, 9], dtype=np.uint8)

        encoded = one_hot_encode(labels, num_classes=10)

        self.assertEqual(encoded.shape, (3, 10))
        self.assertEqual(encoded.dtype, np.float32)
        np.testing.assert_array_equal(
            encoded,
            np.array(
                [
                    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
                ],
                dtype=np.float32,
            ),
        )
        np.testing.assert_array_equal(encoded.sum(axis=1), np.ones(3, dtype=np.float32))

    def test_round_trips_with_labels_from_one_hot(self) -> None:
        labels = np.array([1, 4, 2, 7], dtype=np.uint8)

        recovered = labels_from_one_hot(one_hot_encode(labels))

        np.testing.assert_array_equal(recovered, labels)

    def test_rejects_out_of_range_label(self) -> None:
        with self.assertRaisesRegex(ValueError, "Labels must be in"):
            one_hot_encode(np.array([0, 10], dtype=np.uint8), num_classes=10)

    def test_rejects_negative_label(self) -> None:
        with self.assertRaisesRegex(ValueError, "Labels must be in"):
            one_hot_encode(np.array([-1], dtype=np.int8), num_classes=10)

    def test_rejects_non_integer_labels(self) -> None:
        with self.assertRaisesRegex(ValueError, "integer dtype"):
            one_hot_encode(np.array([0.0, 1.0], dtype=np.float32))

    def test_rejects_non_1d_labels(self) -> None:
        with self.assertRaisesRegex(ValueError, "shape"):
            one_hot_encode(np.zeros((2, 2), dtype=np.uint8))

    def test_rejects_invalid_num_classes(self) -> None:
        with self.assertRaisesRegex(ValueError, "num_classes"):
            one_hot_encode(np.array([0], dtype=np.uint8), num_classes=0)


class SplitTrainValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.X = np.arange(100 * 5, dtype=np.float32).reshape(100, 5)
        self.y = np.arange(100, dtype=np.int64)

    def test_split_sizes(self) -> None:
        X_train, y_train, X_val, y_val = split_train_validation(
            self.X, self.y, val_size=20, seed=42
        )

        self.assertEqual(X_train.shape, (80, 5))
        self.assertEqual(y_train.shape, (80,))
        self.assertEqual(X_val.shape, (20, 5))
        self.assertEqual(y_val.shape, (20,))

    def test_split_is_reproducible_with_same_seed(self) -> None:
        first = split_train_validation(self.X, self.y, val_size=20, seed=42)
        second = split_train_validation(self.X, self.y, val_size=20, seed=42)

        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)

    def test_different_seed_changes_split(self) -> None:
        first = split_train_validation(self.X, self.y, val_size=20, seed=42)
        second = split_train_validation(self.X, self.y, val_size=20, seed=7)

        self.assertFalse(np.array_equal(first[1], second[1]))

    def test_train_and_validation_are_disjoint_and_complete(self) -> None:
        _, y_train, _, y_val = split_train_validation(
            self.X, self.y, val_size=20, seed=42
        )

        train_ids = set(y_train.tolist())
        val_ids = set(y_val.tolist())

        self.assertTrue(train_ids.isdisjoint(val_ids))
        self.assertEqual(train_ids | val_ids, set(range(100)))

    def test_rejects_zero_validation_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "val_size"):
            split_train_validation(self.X, self.y, val_size=0)

    def test_rejects_validation_size_equal_to_dataset(self) -> None:
        with self.assertRaisesRegex(ValueError, "val_size"):
            split_train_validation(self.X, self.y, val_size=100)

    def test_rejects_mismatched_lengths(self) -> None:
        with self.assertRaisesRegex(ValueError, "same number"):
            split_train_validation(self.X, self.y[:-1], val_size=20)


class PrepareDatasetsTests(unittest.TestCase):
    """End-to-end tests against a tiny synthetic MNIST directory."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.raw = create_synthetic_mnist(
            self.root, train_count=30, test_count=7, seed=3
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_shapes_dtypes_and_ranges(self) -> None:
        bundle = prepare_datasets(
            self.root, val_size=10, seed=42, download=False
        )

        self.assertEqual(bundle["X_train"].shape, (20, NUM_FEATURES))
        self.assertEqual(bundle["Y_train"].shape, (20, 10))
        self.assertEqual(bundle["X_val"].shape, (10, NUM_FEATURES))
        self.assertEqual(bundle["Y_val"].shape, (10, 10))
        self.assertEqual(bundle["X_test"].shape, (7, NUM_FEATURES))
        self.assertEqual(bundle["Y_test"].shape, (7, 10))

        for key in ("X_train", "Y_train", "X_val", "Y_val", "X_test", "Y_test"):
            self.assertEqual(bundle[key].dtype, np.float32, key)

        for key in ("X_train", "X_val", "X_test"):
            self.assertGreaterEqual(float(bundle[key].min()), 0.0)
            self.assertLessEqual(float(bundle[key].max()), 1.0)

    def test_one_hot_rows_sum_to_one(self) -> None:
        bundle = prepare_datasets(
            self.root, val_size=10, seed=42, download=False
        )

        for key in ("Y_train", "Y_val", "Y_test"):
            np.testing.assert_allclose(
                bundle[key].sum(axis=1), 1.0, rtol=0, atol=0
            )

    def test_split_is_reproducible(self) -> None:
        first = prepare_datasets(self.root, val_size=10, seed=42, download=False)
        second = prepare_datasets(self.root, val_size=10, seed=42, download=False)

        for key in first:
            np.testing.assert_array_equal(first[key], second[key], key)

    def test_train_and_validation_partition_training_pool(self) -> None:
        bundle = prepare_datasets(
            self.root, val_size=10, seed=42, download=False
        )

        train_labels = labels_from_one_hot(bundle["Y_train"])
        val_labels = labels_from_one_hot(bundle["Y_val"])

        self.assertEqual(len(train_labels) + len(val_labels), 30)
        # The multiset of labels must match the original 30 training labels.
        np.testing.assert_array_equal(
            np.sort(np.concatenate([train_labels, val_labels])),
            np.sort(self.raw[1]),
        )

    def test_test_set_is_never_used_in_the_split(self) -> None:
        bundle = prepare_datasets(
            self.root, val_size=10, seed=42, download=False
        )

        expected_X_test = normalize_pixels(
            flatten_images(self.raw[2])
        )
        np.testing.assert_array_equal(bundle["X_test"], expected_X_test)
        np.testing.assert_array_equal(
            labels_from_one_hot(bundle["Y_test"]), self.raw[3]
        )


if __name__ == "__main__":
    unittest.main()
