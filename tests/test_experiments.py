import numpy as np

from mlbp import experiments
from mlbp.constants import COMBINATIONS, FEATURE_SETS, N_MAPS
from mlbp.features import columns


def test_run_returns_all_14_configs():
    rng = np.random.default_rng(5)
    n_classes, per_class = 6, 20
    X = rng.normal(size=(n_classes * per_class, 3 * N_MAPS))
    y = np.repeat(np.arange(n_classes, dtype=np.int64), per_class)
    for c in range(n_classes):
        X[y == c, c] += 3.0

    scores = experiments.run(X, y, n_splits=5)
    assert set(scores.keys()) == set(FEATURE_SETS.keys())
    for table in FEATURE_SETS:
        assert set(scores[table].keys()) == set(COMBINATIONS.keys())
        for combo_id in COMBINATIONS:
            val = scores[table][combo_id]
            assert isinstance(val, float)
            assert 0.0 <= val <= 1.0


def test_run_uses_correct_columns():
    rng = np.random.default_rng(21)
    n_classes, per_class = 4, 25
    X = rng.normal(0.0, 1.0, size=(n_classes * per_class, 3 * N_MAPS))
    y = np.repeat(np.arange(n_classes, dtype=np.int64), per_class)

    # Inject strong class signal ONLY into L2 contrast columns.
    l2_contrast_cols = columns(("L2",), ("contrast",))
    for c in range(n_classes):
        X[y == c, l2_contrast_cols[c]] += 8.0

    scores = experiments.run(X, y, n_splits=5, seed=0)

    # Table 1 excludes contrast; Table 2 combos without L2 (1, 2, 3) lack the signal.
    for combo_id in range(1, 8):
        assert scores["table1"][combo_id] < 0.5
    for combo_id in (1, 2, 3):
        assert scores["table2"][combo_id] < 0.5
    for combo_id in (4, 5, 6, 7):
        assert scores["table2"][combo_id] > 0.9
