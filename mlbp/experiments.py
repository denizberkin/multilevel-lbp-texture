import numpy as np

from mlbp.constants import COMBINATIONS, FEATURE_SETS, PAPER  # noqa: F401
from mlbp.evaluate import evaluate
from mlbp.features import columns


def run(x: np.ndarray, y: np.ndarray) -> dict:
    """Accuracy for each table and id (14 runs), via evaluate() on columns(...) of X."""
    raise NotImplementedError
