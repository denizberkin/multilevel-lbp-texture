"""Run all 14 level-combination and feature-set experiments on a dataset."""

import numpy as np

from mlbp.constants import COMBINATIONS, FEATURE_SETS, PAPER  # noqa: F401
from mlbp.evaluate import evaluate
from mlbp.features import columns


def run(x: np.ndarray, y: np.ndarray, **eval_kwargs) -> dict[str, dict[int, float]]:
    """Accuracy for each table and id (14 runs), via evaluate() on columns(...) of X."""
    scores: dict[str, dict[int, float]] = {}
    for table_name, stats in FEATURE_SETS.items():
        table_scores: dict[int, float] = {}
        for combo_id, levels in COMBINATIONS.items():
            cols = columns(levels, stats)
            table_scores[combo_id] = evaluate(x[:, cols], y, **eval_kwargs)
        scores[table_name] = table_scores
    return scores
