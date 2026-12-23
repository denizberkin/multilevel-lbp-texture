"""
Extract the 219 features of each dataset and cache them. Does not need the classifier.

Usage: python scripts/extract_features.py [vistex brodatz usptex]

Writes cache/<dataset>_v<FEATURE_VERSION>.npz   all images, read back with cache.load(dataset)
       results/sample_features_<dataset>.csv    first image only, one row per map
"""
import csv
import sys
import time

import numpy as np

from mlbp import cache
from mlbp.constants import DATASETS, LEVEL_MAPS, RESULTS_DIR, STATS
from mlbp.data import load_dataset
from mlbp.features import extract_all


def save_sample(name: str, features: np.ndarray) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / f"sample_features_{name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["level", "map", *STATS])
        for level, maps in LEVEL_MAPS.items():
            for k in maps:
                writer.writerow([level, k, *(f"{v:.4f}" for v in features[3 * k:3 * k + 3])])


def main(datasets: list[str]) -> None:
    for name in datasets:
        images, y = load_dataset(name)
        if not images:
            print(f"{name}: no images found, run scripts/download_{name}.py first")
            continue
        start = time.perf_counter()
        x = extract_all(images)
        cache.save(name, x, y)
        save_sample(name, x[0])
        print(f"{name}: x {x.shape}, y {y.shape}, {len(np.unique(y))} classes, "
              f"{time.perf_counter() - start:.0f} s -> cache/ and results/")


if __name__ == "__main__":
    main(sys.argv[1:] or list(DATASETS))
