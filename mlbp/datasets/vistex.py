from pathlib import Path

import numpy as np

from mlbp.constants import VISTEX_IMAGES, VISTEX_TILE
from mlbp.preprocess import read_gray, tile


def load(raw_dir: Path) -> tuple[list[np.ndarray[np.uint8]], np.ndarray[np.int64]]:
    """load, preprocess and return formatted vistex data"""
    if VISTEX_IMAGES is None:
        paths = sorted(raw_dir.glob("*.ppm"))
    else:
        paths = [raw_dir / f"{name}.ppm" for name in VISTEX_IMAGES]

    images, labels = [], []
    for label, path in enumerate(paths):
        gray = read_gray(path)
        tiles = tile(gray, VISTEX_TILE)
        images += tiles
        labels += [label] * len(tiles)
    return images, np.array(labels, dtype=np.int64)
