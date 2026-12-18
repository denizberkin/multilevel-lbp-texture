"""
Cache calculated features (mean, var, contrast) for each (image, 219)
219 = 1 * 3 + 8 * 3 + 64 * 3 (73 level 0, 1 and 2 maps * 3 feature)
"""
from pathlib import Path

import numpy as np

from mlbp.features import FEATURE_VERSION

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"


def _path(dataset: str) -> Path:
    return CACHE_DIR / f"{dataset}_v{FEATURE_VERSION}.npz"


def load(dataset: str) -> tuple[np.ndarray, np.ndarray] | None:
    path = _path(dataset)
    if not path.exists():
        return None
    cached = np.load(path)
    return cached["x"], cached["y"]


def save(dataset: str, x: np.ndarray, y: np.ndarray) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    np.savez(_path(dataset), x=x, y=y)
