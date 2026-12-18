from pathlib import Path

import numpy as np

from mlbp.constants import BRODATZ_CROP, BRODATZ_CROPS_PER_PLATE, BRODATZ_PLATES
from mlbp.preprocess import crops, read_gray


def plate_number(path: Path) -> int:
    """crop plate number from path and return as int"""
    return int(path.stem[1:])  # D12.gif -> 12


def load(raw_dir: Path) -> tuple[list[np.ndarray[np.uint8]], np.ndarray[np.int64]]:
    """load, preprocess and return formatted brodatz data"""
    if BRODATZ_PLATES is None:
        paths = sorted(raw_dir.glob("D*.gif"), key=plate_number)
    else:
        paths = [raw_dir / f"{name}.gif" for name in BRODATZ_PLATES]

    images, labels = [], []
    for label, path in enumerate(paths):
        plate = read_gray(path)
        plate_crops = crops(plate, BRODATZ_CROP, BRODATZ_CROPS_PER_PLATE)
        images += plate_crops
        labels += [label] * len(plate_crops)
    return images, np.array(labels, dtype=np.int64)
