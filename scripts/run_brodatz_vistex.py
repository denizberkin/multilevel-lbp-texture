"""Run reproducible Brodatz & VisTex subset and full-dataset evaluations.

Usage:
    python scripts/run_brodatz_vistex.py [target ...]

Targets (all run by default):
    brodatz_subset40            40 seed=42 plates x 10 crops (400 samples)
    brodatz_subset40_nooverlap  same 40 plates x 9 non-overlapping 200x200 tiles (360 samples)
    brodatz_full111             all 111 plates x 10 crops (1110 samples)
    vistex_subset54             54 seed=42 images x 16 tiles (864 samples)
    vistex_full167              all 167 images x 16 tiles (2672 samples)

Writes results/subset_selection.json plus <target>_results.{csv,md} and <target>_comparison.png.
"""

import json
import sys
import time

import numpy as np

from mlbp import cache, experiments, results
from mlbp.constants import (
    BRODATZ_CROP,
    BRODATZ_CROPS_PER_PLATE,
    BRODATZ_PLATES,
    CACHE_DIR,
    FEATURE_VERSION,
    RAW_DIR,
    RESULTS_DIR,
    VISTEX_IMAGES,
    VISTEX_TILE,
)
from mlbp.data import load_dataset
from mlbp.datasets.brodatz import plate_number
from mlbp.features import extract_all
from mlbp.preprocess import crops, read_gray, tile

SUBSET_SEED = 42
BRODATZ_N = 40
VISTEX_N = 54

ALL_TARGETS = (
    "brodatz_subset40",
    "brodatz_subset40_nooverlap",
    "brodatz_full111",
    "vistex_subset54",
    "vistex_full167",
)


def _select_indices(total: int, count: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(total, size=count, replace=False))


def _selected_subsets() -> dict:
    brodatz_paths = sorted((RAW_DIR / "brodatz").glob("D*.gif"), key=plate_number)
    vistex_paths = sorted((RAW_DIR / "vistex").glob("*.ppm"))

    if len(brodatz_paths) < BRODATZ_N:
        raise FileNotFoundError(
            f"Expected at least {BRODATZ_N} Brodatz plates in {RAW_DIR / 'brodatz'}, "
            f"found {len(brodatz_paths)}"
        )
    if len(vistex_paths) < VISTEX_N:
        raise FileNotFoundError(
            f"Expected at least {VISTEX_N} VisTex images in {RAW_DIR / 'vistex'}, "
            f"found {len(vistex_paths)}"
        )

    b_idx = _select_indices(len(brodatz_paths), BRODATZ_N, SUBSET_SEED)
    v_idx = _select_indices(len(vistex_paths), VISTEX_N, SUBSET_SEED)

    return {
        "seed": SUBSET_SEED,
        "brodatz": {
            "total_classes": len(brodatz_paths),
            "selected_count": len(b_idx),
            "class_indices": b_idx,
            "plates": [brodatz_paths[i].stem for i in b_idx],
        },
        "vistex": {
            "total_classes": len(vistex_paths),
            "selected_count": len(v_idx),
            "class_indices": v_idx,
            "images": [vistex_paths[i].stem for i in v_idx],
        },
    }


def _filter_classes(
    x: np.ndarray, y: np.ndarray, keep_ids: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isin(y, keep_ids)
    x_sub = x[mask]
    _, y_sub = np.unique(y[mask], return_inverse=True)
    return x_sub, y_sub.astype(np.int64)


def _load_subset(
    dataset: str, class_indices: list[int], expected_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    cached = cache.load(dataset)
    if cached is not None:
        x, y = cached
        n_classes = len(np.unique(y))
        if n_classes == expected_classes:
            return x, y
        if n_classes > expected_classes:
            return _filter_classes(x, y, class_indices)

    print(f"\nExtracting {dataset} subset ({expected_classes} classes) ...", flush=True)
    t0 = time.perf_counter()
    images, y = load_dataset(dataset)
    x = extract_all(images)
    print(f"Extracted in {time.perf_counter() - t0:.1f} s", flush=True)

    n_classes = len(np.unique(y))
    if n_classes == expected_classes:
        cache.save(dataset, x, y)
        return x, y
    return _filter_classes(x, y, class_indices)


def _extract_full(dataset: str) -> tuple[np.ndarray, np.ndarray]:
    raw_dir = RAW_DIR / dataset
    images: list[np.ndarray] = []
    labels: list[int] = []
    if dataset == "brodatz":
        paths = sorted(raw_dir.glob("D*.gif"), key=plate_number)
        for label, path in enumerate(paths):
            plate = read_gray(path)
            plate_crops = crops(plate, BRODATZ_CROP, BRODATZ_CROPS_PER_PLATE)
            images.extend(plate_crops)
            labels.extend([label] * len(plate_crops))
    elif dataset == "vistex":
        paths = sorted(raw_dir.glob("*.ppm"))
        for label, path in enumerate(paths):
            gray = read_gray(path)
            tiles = tile(gray, VISTEX_TILE)
            images.extend(tiles)
            labels.extend([label] * len(tiles))
    else:
        raise ValueError(f"Unsupported full dataset extraction for {dataset!r}")

    print(
        f"\nExtracting full {dataset}: {len(paths)} classes -> {len(images)} images ...",
        flush=True,
    )
    t0 = time.perf_counter()
    x = extract_all(images)
    print(f"Extracted in {time.perf_counter() - t0:.1f} s", flush=True)
    return x, np.array(labels, dtype=np.int64)


def _load_full(dataset: str, expected_total: int) -> tuple[np.ndarray, np.ndarray]:
    full_cache = CACHE_DIR / f"{dataset}_full_v{FEATURE_VERSION}.npz"
    if full_cache.exists():
        data = np.load(full_cache)
        return data["x"], data["y"]

    legacy_cache = CACHE_DIR / f"{dataset}_v1.npz"
    if legacy_cache.exists():
        data = np.load(legacy_cache)
        if len(np.unique(data["y"])) == expected_total:
            return data["x"], data["y"]

    x, y = _extract_full(dataset)
    CACHE_DIR.mkdir(exist_ok=True)
    np.savez(full_cache, x=x, y=y)
    return x, y


def _run_and_save(
    target: str, x: np.ndarray, y: np.ndarray, paper_dataset: str
) -> None:
    print(
        f"\nRunning {target}: x={x.shape}, classes={len(np.unique(y))} ...",
        flush=True,
    )
    t0 = time.perf_counter()
    scores = experiments.run(x, y)
    elapsed = time.perf_counter() - t0
    results.save(target, scores, paper_dataset=paper_dataset)
    print(f"Finished {target} in {elapsed:.1f} s", flush=True)


def _extract_brodatz_nooverlap(plates: list[str]) -> tuple[np.ndarray, np.ndarray]:
    images: list[np.ndarray] = []
    labels: list[int] = []
    for label, name in enumerate(plates):
        plate = read_gray(RAW_DIR / "brodatz" / f"{name}.gif")
        crops_9 = tile(plate, BRODATZ_CROP)
        images.extend(crops_9)
        labels.extend([label] * len(crops_9))
    print(
        f"\nExtracting Brodatz non-overlapping 3x3 tiles: "
        f"{len(plates)} plates -> {len(images)} images ...",
        flush=True,
    )
    t0 = time.perf_counter()
    x = extract_all(images)
    print(f"Extracted in {time.perf_counter() - t0:.1f} s", flush=True)
    return x, np.array(labels, dtype=np.int64)


def main(targets: list[str]) -> None:
    unknown = [t for t in targets if t not in ALL_TARGETS]
    if unknown:
        raise ValueError(f"Unknown target(s) {unknown}; expected subset of {ALL_TARGETS}")

    subsets = _selected_subsets()
    if BRODATZ_PLATES is not None:
        assert BRODATZ_PLATES == tuple(subsets["brodatz"]["plates"]), (
            "BRODATZ_PLATES in mlbp/constants.py does not match seed=42 selection"
        )
    if VISTEX_IMAGES is not None:
        assert VISTEX_IMAGES == tuple(subsets["vistex"]["images"]), (
            "VISTEX_IMAGES in mlbp/constants.py does not match seed=42 selection"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    subset_path = RESULTS_DIR / "subset_selection.json"
    subset_path.write_text(json.dumps(subsets, indent=2), encoding="utf-8")
    print(f"Saved subset definitions to {subset_path}", flush=True)

    for target in targets:
        if target == "brodatz_subset40":
            x_sub, y_sub = _load_subset(
                "brodatz", subsets["brodatz"]["class_indices"], BRODATZ_N
            )
            _run_and_save(target, x_sub, y_sub, "brodatz")
        elif target == "brodatz_subset40_nooverlap":
            x_no, y_no = _extract_brodatz_nooverlap(subsets["brodatz"]["plates"])
            _run_and_save(target, x_no, y_no, "brodatz")
        elif target == "brodatz_full111":
            x_full, y_full = _load_full("brodatz", subsets["brodatz"]["total_classes"])
            _run_and_save(target, x_full, y_full, "brodatz")
        elif target == "vistex_subset54":
            x_sub, y_sub = _load_subset(
                "vistex", subsets["vistex"]["class_indices"], VISTEX_N
            )
            _run_and_save(target, x_sub, y_sub, "vistex")
        elif target == "vistex_full167":
            x_full, y_full = _load_full("vistex", subsets["vistex"]["total_classes"])
            _run_and_save(target, x_full, y_full, "vistex")


if __name__ == "__main__":
    main(sys.argv[1:] or list(ALL_TARGETS))
