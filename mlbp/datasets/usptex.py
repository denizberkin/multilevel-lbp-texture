from pathlib import Path

import numpy as np

from mlbp.preprocess import read_gray


def class_number(path: Path) -> int:
    """crop class id from path and return as int"""
    return int(path.name[1:4])  # c050_003.png -> 50


def load(raw_dir: Path) -> tuple[list[np.ndarray[np.uint8]], np.ndarray[np.int64]]:
    """load, preprocess and return formatted usptex data"""
    # Already tiled into 128x128: cCCC_NNN.png = class CCC (1-191), tile NNN
    paths = sorted(raw_dir.glob("c*_*.png"))
    images = [read_gray(path) for path in paths]
    labels = np.array([class_number(path) - 1 for path in paths], dtype=np.int64)
    return images, labels
