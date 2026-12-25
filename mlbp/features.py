import numpy as np
from numpy.typing import NDArray

from mlbp.constants import LEVEL_MAPS, STATS
from mlbp.lbp import multilevel_maps

BINS = 256
VALUES = np.arange(BINS, dtype=np.float64)  # value of each bin: gray level or LBP code


def histogram(image: NDArray[np.uint8]) -> NDArray[np.float64]:
    """Share of pixels with value i, for i = 0..255 (sums to 1)."""
    return np.bincount(image.ravel(), minlength=BINS) / image.size


def histogram_stats(image: NDArray[np.uint8]) -> NDArray[np.float64]:
    """
    [mean, var, contrast] of the histogram p(i), same order as STATS.

    mean     = sum of i * p(i)
    var      = sum of (i - mean)^2 * p(i)
    contrast = sum of i^2 * p(i), the second moment (paper gives no formula)
    """
    p = histogram(image)
    mean = VALUES @ p
    var = (VALUES - mean) ** 2 @ p
    contrast = VALUES ** 2 @ p
    return np.array([mean, var, contrast])


def extract_features(image: NDArray[np.uint8]) -> NDArray[np.float64]:
    """219 values of one image: stats of map 0, then map 1, ..., map 72."""
    return np.concatenate([histogram_stats(m) for m in multilevel_maps(image)])


def extract_all(images: list[NDArray[np.uint8]]) -> NDArray[np.float64]:
    return np.stack([extract_features(img) for img in images])


def columns(levels: tuple[str, ...], stats: tuple[str, ...] = STATS) -> NDArray[np.int64]:
    maps = [k for level in levels for k in LEVEL_MAPS[level]]
    return np.array([3 * k + STATS.index(s) for k in maps for s in stats], dtype=np.int64)
