"""Usage: python scripts/subset_sensitivity.py -> results/subset_sensitivity.csv
Accuracy of id 7 (Table II features) on 20 random class subsets per dataset.
"""
import csv

import numpy as np

from mlbp.constants import (
    BRODATZ_CROP,
    BRODATZ_CROPS_PER_PLATE,
    CACHE_DIR,
    COMBINATIONS,
    FEATURE_SETS,
    FEATURE_VERSION,
    RAW_DIR,
    RESULTS_DIR,
    VISTEX_TILE,
)
from mlbp.datasets.brodatz import plate_number
from mlbp.evaluate import evaluate
from mlbp.features import columns, extract_all
from mlbp.preprocess import crops, read_gray, tile

SUBSET_SIZES = {"vistex": 54, "brodatz": 40}
SEEDS = range(20)


def full_images(dataset: str) -> tuple[list[np.ndarray], np.ndarray]:
    raw_dir = RAW_DIR / dataset
    if dataset == "brodatz":
        paths = sorted(raw_dir.glob("D*.gif"), key=plate_number)
    else:
        paths = sorted(raw_dir.glob("*.ppm"))

    images, labels = [], []
    for label, path in enumerate(paths):
        gray = read_gray(path)
        if dataset == "brodatz":
            parts = crops(gray, BRODATZ_CROP, BRODATZ_CROPS_PER_PLATE)
        else:
            parts = tile(gray, VISTEX_TILE)
        images += parts
        labels += [label] * len(parts)
    return images, np.array(labels, dtype=np.int64)


def full_features(dataset: str) -> tuple[np.ndarray, np.ndarray]:
    path = CACHE_DIR / f"{dataset}_full_v{FEATURE_VERSION}.npz"
    if path.exists():
        data = np.load(path)
        return data["x"], data["y"]
    images, y = full_images(dataset)
    x = extract_all(images)
    CACHE_DIR.mkdir(exist_ok=True)
    np.savez(path, x=x, y=y)
    return x, y


def subset_accuracy(x: np.ndarray, y: np.ndarray, size: int, seed: int) -> float:
    n_classes = len(np.unique(y))
    keep = np.random.default_rng(seed).choice(n_classes, size=size, replace=False)
    mask = np.isin(y, keep)
    _, y_sub = np.unique(y[mask], return_inverse=True)
    return evaluate(x[mask], y_sub)


def main() -> None:
    cols = columns(COMBINATIONS[7], FEATURE_SETS["table2"])
    rows = []
    for dataset, size in SUBSET_SIZES.items():
        x, y = full_features(dataset)
        for seed in SEEDS:
            acc = subset_accuracy(x[:, cols], y, size, seed)
            rows.append([dataset, size, seed, f"{100 * acc:.2f}"])
            print(dataset, seed, rows[-1][-1], flush=True)

    with open(RESULTS_DIR / "subset_sensitivity.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "n_classes", "seed", "acc_pct"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
