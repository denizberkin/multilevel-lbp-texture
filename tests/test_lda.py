import numpy as np
import pytest

from mlbp.lda import LDA


def _make_clusters(
    n_classes: int = 4,
    per_class: int = 25,
    n_features: int = 6,
    sep: float = 5.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for c in range(n_classes):
        center = np.zeros(n_features, dtype=np.float64)
        center[c % n_features] = sep * (1 + c // n_features)
        xs.append(rng.normal(loc=center, scale=0.6, size=(per_class, n_features)))
        ys.append(np.full(per_class, c, dtype=np.int64))
    return np.vstack(xs), np.concatenate(ys)


def test_separable_multiclass_perfect_accuracy():
    X, y = _make_clusters(n_classes=4, per_class=30, n_features=6, sep=6.0, seed=1)
    clf = LDA().fit(X, y)
    preds = clf.predict(X)
    assert preds.dtype == np.int64
    assert np.mean(preds == y) == 1.0


def test_scale_invariance():
    X, y = _make_clusters(n_classes=3, per_class=20, n_features=5, sep=2.5, seed=2)
    X_scaled = X.copy()
    X_scaled[:, 0] *= 1e4
    X_scaled[:, 1] *= 1e-4

    preds_orig = LDA().fit(X, y).predict(X)
    preds_scaled = LDA().fit(X_scaled, y).predict(X_scaled)
    assert np.array_equal(preds_orig, preds_scaled)


def test_collinear_and_constant_features():
    X, y = _make_clusters(n_classes=3, per_class=20, n_features=4, sep=5.0, seed=3)
    const_col = np.full((len(X), 1), 7.5)
    dup_col = X[:, :1] * 2.0
    X_aug = np.hstack([X, const_col, dup_col])

    preds_base = LDA().fit(X, y).predict(X)
    preds_aug = LDA().fit(X_aug, y).predict(X_aug)
    assert np.array_equal(preds_base, preds_aug)


def test_regularized_lda_high_dim_small_n():
    rng = np.random.default_rng(4)
    n_classes, per_class, n_features = 3, 5, 40
    X = rng.normal(size=(n_classes * per_class, n_features))
    y = np.repeat(np.arange(n_classes, dtype=np.int64), per_class)
    for c in range(n_classes):
        X[y == c, c] += 5.0

    for reg in (0.0, 0.1):
        preds = LDA(reg=reg).fit(X, y).predict(X)
        assert preds.shape == y.shape
        assert np.mean(preds == y) >= 0.9


def test_unfitted_raises():
    clf = LDA()
    with pytest.raises(RuntimeError):
        clf.predict(np.zeros((3, 4)))


def test_matches_closed_form_bayes_lda():
    rng = np.random.default_rng(42)
    counts = [18, 25, 32]
    n_features = 5
    xs, ys = [], []
    for k, count in enumerate(counts):
        mean = rng.normal(loc=k * 1.5, scale=0.8, size=n_features)
        xs.append(rng.normal(loc=mean, scale=1.0, size=(count, n_features)))
        ys.append(np.full(count, k, dtype=np.int64))
    X = np.vstack(xs)
    y = np.concatenate(ys)

    classes = np.unique(y)
    means = np.vstack([X[y == k].mean(axis=0) for k in classes])
    Xc = X - means[y]
    cov_w = (Xc.T @ Xc) / (len(X) - len(classes))
    inv_cov = np.linalg.inv(cov_w)

    for mode, priors in [
        ("equal", np.full(len(classes), 1.0 / len(classes))),
        ("empirical", np.array([np.mean(y == k) for k in classes])),
    ]:
        expected_scores = np.column_stack([
            X @ (inv_cov @ means[k])
            - 0.5 * (means[k] @ inv_cov @ means[k])
            + np.log(priors[k])
            for k in range(len(classes))
        ])
        clf = LDA(priors=mode).fit(X, y)
        assert np.allclose(clf.decision_function(X), expected_scores, atol=1e-10)
        assert np.array_equal(clf.predict(X), classes[np.argmax(expected_scores, axis=1)])


def test_equal_priors_ignore_class_imbalance():
    rng = np.random.default_rng(9)
    X = np.vstack([
        rng.normal(0.0, 1.0, size=(11, 3)),
        rng.normal(0.5, 1.0, size=(12, 3)),
    ])
    y = np.array([0] * 11 + [1] * 12, dtype=np.int64)

    clf_equal = LDA().fit(X, y)
    assert np.allclose(clf_equal.priors_, [0.5, 0.5])

    clf_emp = LDA(priors="empirical").fit(X, y)
    assert np.allclose(clf_emp.priors_, [11 / 23, 12 / 23])

    with pytest.raises(ValueError):
        LDA(priors="bad")


def test_matches_pinv_on_singular_data():
    rng = np.random.default_rng(7)
    n_classes, per_class, n_base = 4, 20, 6
    xs, ys = [], []
    for k in range(n_classes):
        center = rng.normal(loc=k * 1.2, scale=0.8, size=n_base)
        xs.append(rng.normal(loc=center, scale=0.9, size=(per_class, n_base)))
        ys.append(np.full(per_class, k, dtype=np.int64))
    X_base = np.vstack(xs)
    y = np.concatenate(ys)

    # Add exact linear/affine dependencies (mirroring the 28 dependent L2 means).
    dep1 = X_base[:, 0] + 2.0 * X_base[:, 1]
    dep2 = -0.5 * X_base[:, 2] + 3.0 * X_base[:, 3] - 4.0
    dep3 = X_base[:, 4] - X_base[:, 5]
    X = np.column_stack([X_base, dep1, dep2, dep3])

    classes = np.unique(y)
    means = np.vstack([X[y == k].mean(axis=0) for k in classes])
    Xc = X - means[y]
    cov_w = (Xc.T @ Xc) / (len(X) - len(classes))
    pinv_cov = np.linalg.pinv(cov_w)
    priors = np.full(len(classes), 1.0 / len(classes))

    pinv_scores = np.column_stack([
        X @ (pinv_cov @ means[k])
        - 0.5 * (means[k] @ pinv_cov @ means[k])
        + np.log(priors[k])
        for k in range(len(classes))
    ])

    clf = LDA().fit(X, y)
    svd_scores = clf.decision_function(X)

    svd_rel = svd_scores - svd_scores.max(axis=1, keepdims=True)
    pinv_rel = pinv_scores - pinv_scores.max(axis=1, keepdims=True)
    assert np.allclose(svd_rel, pinv_rel, atol=1e-8)
    assert np.array_equal(clf.predict(X), classes[np.argmax(pinv_scores, axis=1)])


def test_matches_sklearn_lda():
    try:
        from sklearn import datasets
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    except ImportError as exc:
        pytest.skip(f"sklearn unavailable: {exc}")

    for loader in (datasets.load_iris, datasets.load_wine):
        data = loader()
        X, y = data.data, data.target
        ours = LDA(priors="empirical").fit(X, y).predict(X)
        sk = LinearDiscriminantAnalysis(solver="svd").fit(X, y).predict(X)
        assert np.mean(ours == sk) >= 0.99
