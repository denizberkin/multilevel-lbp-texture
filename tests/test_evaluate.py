import numpy as np
import pytest

from mlbp.evaluate import evaluate, loocv_indices, stratified_kfold_indices


def test_stratified_kfold_covers_all_samples_and_is_balanced():
    y = np.repeat(np.arange(4, dtype=np.int64), 10)
    splits = stratified_kfold_indices(y, n_splits=5, seed=123)
    assert len(splits) == 5

    seen_test = []
    for train_idx, test_idx in splits:
        assert len(np.intersect1d(train_idx, test_idx)) == 0
        assert len(train_idx) + len(test_idx) == len(y)
        _, counts = np.unique(y[test_idx], return_counts=True)
        assert np.all(counts == 2)
        seen_test.append(test_idx)

    assert np.array_equal(np.sort(np.concatenate(seen_test)), np.arange(len(y)))


def test_evaluate_high_accuracy_on_separable_data():
    rng = np.random.default_rng(7)
    xs, ys = [], []
    for c in range(4):
        center = np.zeros(8)
        center[c] = 6.0
        xs.append(rng.normal(center, 0.5, size=(15, 8)))
        ys.append(np.full(15, c, dtype=np.int64))
    X = np.vstack(xs)
    y = np.concatenate(ys)

    acc = evaluate(X, y, n_splits=5, seed=0)
    assert 0.95 <= acc <= 1.0


def test_evaluate_near_chance_on_random_labels():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(120, 6))
    y = np.repeat(np.arange(4, dtype=np.int64), 30)
    acc = evaluate(X, y, n_splits=10, seed=42)
    assert 0.0 <= acc <= 0.45


def test_evaluate_deterministic_with_seed():
    rng = np.random.default_rng(13)
    X = rng.normal(size=(80, 5))
    y = np.repeat(np.arange(4, dtype=np.int64), 20)
    X[:, 0] += y * 0.8

    acc1 = evaluate(X, y, n_splits=5, seed=99)
    acc2 = evaluate(X, y, n_splits=5, seed=99)
    assert acc1 == acc2


def test_evaluate_loocv():
    rng = np.random.default_rng(19)
    X = np.vstack([
        rng.normal([0.0, 0.0], 0.3, size=(10, 2)),
        rng.normal([5.0, 5.0], 0.3, size=(10, 2)),
    ])
    y = np.array([0] * 10 + [1] * 10, dtype=np.int64)

    assert len(loocv_indices(len(y))) == len(y)
    acc = evaluate(X, y, loocv=True)
    assert acc == 1.0


def test_evaluate_rejects_singleton_class():
    X = np.zeros((5, 3))
    y = np.array([0, 0, 1, 1, 2], dtype=np.int64)
    with pytest.raises(ValueError):
        evaluate(X, y)


def test_stratified_kfold_balances_uneven_class_counts():
    # Like USPTex: 191 classes x 12 samples across 10 folds (2292 samples total).
    y = np.repeat(np.arange(191, dtype=np.int64), 12)
    splits = stratified_kfold_indices(y, n_splits=10, seed=42)
    assert len(splits) == 10

    fold_sizes = []
    seen_test = []
    for train_idx, test_idx in splits:
        assert len(np.intersect1d(train_idx, test_idx)) == 0
        _, counts = np.unique(y[test_idx], return_counts=True)
        assert len(counts) == 191
        assert np.all((counts == 1) | (counts == 2))
        fold_sizes.append(len(test_idx))
        seen_test.append(test_idx)

    assert max(fold_sizes) - min(fold_sizes) <= 1
    assert np.array_equal(np.sort(np.concatenate(seen_test)), np.arange(len(y)))


def test_evaluate_defaults_to_loocv():
    rng = np.random.default_rng(23)
    X = np.vstack([
        rng.normal([0.0, 0.0], 0.8, size=(11, 2)),
        rng.normal([1.2, 1.2], 0.8, size=(12, 2)),
    ])
    y = np.array([0] * 11 + [1] * 12, dtype=np.int64)

    assert evaluate(X, y) == evaluate(X, y, loocv=True, priors="equal")


def test_evaluate_rejects_conflicting_loocv_and_n_splits():
    X = np.zeros((10, 2))
    y = np.array([0] * 5 + [1] * 5, dtype=np.int64)
    with pytest.raises(ValueError):
        evaluate(X, y, loocv=True, n_splits=5)
