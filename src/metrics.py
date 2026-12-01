"""Classification metrics implemented with NumPy."""

from __future__ import annotations

import numpy as np


def _validate_class_labels(
    labels: np.ndarray,
    *,
    name: str,
    num_classes: int,
) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError(f"{name} must have shape (N,); got {labels.shape}.")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"{name} must contain integer class indices; got {labels.dtype}.")
    if labels.size == 0:
        raise ValueError("Metrics require at least one labeled sample.")
    if np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError(f"{name} values must be in [0, {num_classes - 1}].")
    return labels.astype(np.int64, copy=False)


def _validate_num_classes(num_classes: int) -> int:
    if (
        isinstance(num_classes, (bool, np.bool_))
        or not isinstance(num_classes, (int, np.integer))
        or num_classes <= 0
    ):
        raise ValueError(f"num_classes must be a positive integer; got {num_classes!r}.")
    return int(num_classes)


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 10,
) -> np.ndarray:
    """Build a confusion matrix with true classes as rows and predictions as columns."""
    num_classes = _validate_num_classes(num_classes)
    y_true = _validate_class_labels(y_true, name="y_true", num_classes=num_classes)
    y_pred = _validate_class_labels(y_pred, name="y_pred", num_classes=num_classes)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred must have matching shapes; "
            f"got {y_true.shape} and {y_pred.shape}."
        )

    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 10,
) -> dict[str, np.ndarray | float]:
    """Return accuracy, confusion matrix, per-class scores, and macro averages.

    Classes with a zero precision or recall denominator receive a score of
    zero. Macro averages are the unweighted mean across all ``num_classes``.
    """
    matrix = confusion_matrix(y_true, y_pred, num_classes=num_classes)
    true_positive = np.diag(matrix).astype(np.float64)
    predicted_count = matrix.sum(axis=0).astype(np.float64)
    support = matrix.sum(axis=1).astype(np.float64)

    precision = np.divide(
        true_positive,
        predicted_count,
        out=np.zeros_like(true_positive),
        where=predicted_count != 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros_like(true_positive),
        where=support != 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )

    return {
        "accuracy": float(true_positive.sum() / matrix.sum()),
        "confusion_matrix": matrix,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
    }
