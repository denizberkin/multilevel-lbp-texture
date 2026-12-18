import numpy as np

from mlbp.constants import DATASETS, RAW_DIR
from mlbp.datasets import brodatz, usptex, vistex

LOADERS = {"vistex": vistex.load, "brodatz": brodatz.load, "usptex": usptex.load}


def load_dataset(name: str) -> tuple[list[np.ndarray[np.uint8]], np.ndarray[np.int64]]:
    """Grayscale (H, W) uint8 images and int labels."""
    if name not in LOADERS:
        raise ValueError(f"unknown dataset {name!r}, expected one of {DATASETS}")
    return LOADERS[name](RAW_DIR / name)
