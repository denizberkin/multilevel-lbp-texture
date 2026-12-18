import numpy as np
from numpy.typing import NDArray

from mlbp.constants import LEVEL_MAPS, STATS


def histogram_stats(image: NDArray[np.uint8]) -> NDArray[np.float64]:
    raise NotImplementedError


def extract_features(image: NDArray[np.uint8]) -> NDArray[np.float64]:
    raise NotImplementedError


def extract_all(images: list[NDArray[np.uint8]]) -> NDArray[np.float64]:
    return np.stack([extract_features(img) for img in images])


def columns(levels: tuple[str, ...], stats: tuple[str, ...] = STATS) -> NDArray[np.int64]:
    maps = [k for level in levels for k in LEVEL_MAPS[level]]
    return np.array([3 * k + STATS.index(s) for k in maps for s in stats], dtype=np.int64)
