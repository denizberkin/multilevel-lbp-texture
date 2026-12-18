from pathlib import Path

import numpy as np

from mlbp.datasets import brodatz, usptex, vistex

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"

LOADERS = {"vistex": vistex.load, "brodatz": brodatz.load, "usptex": usptex.load}
DATASETS = tuple(LOADERS)


def load_dataset(name: str) -> tuple[list[np.ndarray[np.uint8]], np.ndarray[np.int64]]:
    """Grayscale (H, W) uint8 images and int labels."""
    if name not in LOADERS:
        raise ValueError(f"unknown dataset {name!r}, expected one of {DATASETS}")
    return LOADERS[name](RAW_DIR / name)
