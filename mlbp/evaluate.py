"""Cross-validation evaluation for multi-level LBP LDA classification."""

import numpy as np
from numpy.typing import NDArray

from mlbp.lda import LDA


def stratified_kfold_indices(
    y: NDArray[np.int64], n_splits: int = 10, seed: int = 42
) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
    """Build balanced (train_idx, test_idx) splits across classes."""
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")

    y_arr = np.asarray(y, dtype=np.int64)
    n_samples = len(y_arr)
    fold_ids = np.empty(n_samples, dtype=np.int64)
    rng = np.random.default_rng(seed)

    offset = 0
    for cls in np.unique(y_arr):
        cls_idx = np.where(y_arr == cls)[0]
        if len(cls_idx) < n_splits:
            raise ValueError(
                f"Class {cls} has only {len(cls_idx)} samples, "
                f"fewer than n_splits={n_splits}"
            )
        perm = rng.permutation(cls_idx)
        fold_ids[perm] = (np.arange(len(perm)) + offset) % n_splits
        offset = (offset + len(perm)) % n_splits

    all_idx = np.arange(n_samples, dtype=np.int64)
    splits: list[tuple[NDArray[np.int64], NDArray[np.int64]]] = []
    for fold in range(n_splits):
        test_mask = fold_ids == fold
        splits.append((all_idx[~test_mask], all_idx[test_mask]))
    return splits


def loocv_indices(
    n_samples: int,
) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
    """Build leave-one-out (train_idx, test_idx) splits."""
    if n_samples < 2:
        raise ValueError(f"Need at least 2 samples for LOOCV, got {n_samples}")
    all_idx = np.arange(n_samples, dtype=np.int64)
    return [
        (np.delete(all_idx, i), np.array([i], dtype=np.int64))
        for i in range(n_samples)
    ]


def evaluate(
    x: NDArray[np.float64],
    y: NDArray[np.int64],
    n_splits: int | None = None,
    seed: int = 42,
    reg: float = 0.0,
    loocv: bool | None = None,
    priors: str = "equal",
) -> float:
    """Evaluate LDA accuracy in [0, 1] using LOOCV (default) or stratified k-fold CV."""
    if loocv is True and n_splits is not None:
        raise ValueError("Cannot specify both loocv=True and n_splits")

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    if x_arr.ndim != 2:
        raise ValueError(f"x must be 2D, got shape {x_arr.shape}")
    if y_arr.ndim != 1 or len(y_arr) != len(x_arr):
        raise ValueError(
            f"y must be 1D with length {len(x_arr)}, got shape {y_arr.shape}"
        )

    classes, counts = np.unique(y_arr, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Need at least 2 classes to evaluate classification")
    min_class_count = int(counts.min())
    if min_class_count < 2:
        raise ValueError(
            f"Every class must have at least 2 samples, got minimum {min_class_count}"
        )

    use_loocv = (n_splits is None) if loocv is None else loocv
    if use_loocv:
        splits = loocv_indices(len(y_arr))
    else:
        k = min(n_splits if n_splits is not None else 10, min_class_count)
        splits = stratified_kfold_indices(y_arr, n_splits=k, seed=seed)

    preds = np.empty_like(y_arr)
    for train_idx, test_idx in splits:
        clf = LDA(priors=priors, reg=reg)
        clf.fit(x_arr[train_idx], y_arr[train_idx])
        preds[test_idx] = clf.predict(x_arr[test_idx])

    return float(np.mean(preds == y_arr))
