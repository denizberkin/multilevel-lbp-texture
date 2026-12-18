# TODO (due Jan 10, 2027)

Paper: Backes (2024), [Texture Classification Using Features from Multi-level LBP](https://doi.org/10.23919/EUSIPCO63174.2024.10715084) ([PDF](https://eurasip.org/Proceedings/Eusipco/Eusipco2024/pdfs/0000466.pdf))

**Internal code deadline: Jan 3, 2027.** That leaves a week for the report and the video.

## Decide together first (one short meeting)

These are not stated, or are ambiguous, in the paper. Write each decision here and repeat it in the report's Discussion section.

- [ ] **Feature layout**: `[mean, var, contrast]` per map, 73 maps in order: original (map 0), level 1 (maps 1-8), level 2 (maps 9-72). Map `k` uses columns `3k, 3k+1, 3k+2`. Table I (mean + var) drops the contrast columns.
- [ ] **Mean / variance**: computed from the normalized histogram over the code values, `mean = Σ i·p(i)` and `var = Σ (i - mean)²·p(i)`. The mean of the raw bin counts is the same for every image of the same size, so it carries no information.
- [ ] **Contrast**: the paper doesn't define it for a 1-D histogram. Choose a definition: ___
- [ ] **Borders**: either each level shrinks the map by 1 px (valid region only) or the map is padded: ___
- [ ] **Ties**: equation (2) uses `>=`, but the text says "exceeds" (strictly greater): ___
- [ ] **Validation protocol**: leave-one-out (to check: may be what Backes' earlier work, refs [2] and [12], used) or stratified k-fold: ___

## Shared functions (all parts must follow these signatures)

```python
import numpy as np
from numpy.typing import NDArray

# Part 1: name is "vistex", "brodatz" or "usptex"
# returns grayscale images (H, W) and integer labels (n_images,)
def load_dataset(name: str) -> tuple[list[NDArray[np.uint8]], NDArray[np.int64]]: ...

# Part 2: returns shape (219,), layout as agreed above
def extract_features(image: NDArray[np.uint8]) -> NDArray[np.float64]: ...

# Part 3: X is (n_images, n_features), y is (n_images,); returns accuracy in [0, 1]
def evaluate(X: NDArray[np.float64], y: NDArray[np.int64]) -> float: ...
```

## File structure

```
multilevel-lbp-texture/
├── README.md                  (p1)
├── pyproject.toml             (p1)  install with: pip install -e ".[dev]"
├── main.py                    (p1)  entry point: load -> features (cached) -> experiments
├── mlbp/                            the package: all library code
│   ├── __init__.py
│   ├── data.py                (p1)  load_dataset(): selection, tiling, grayscale
│   ├── lbp.py                 (p2)  lbp_map(), multilevel_maps() -> 73 maps
│   ├── features.py            (p2)  histogram_stats(), extract_features() -> (219,), columns()
│   ├── lda.py                 (p3)  LDA from scratch (fit / predict)
│   ├── evaluate.py            (p3)  evaluate(), validation protocol
│   └── experiments.py         (p3)  7 combinations x 2 feature sets, paper's numbers
├── scripts/                         dataset downloads
│   ├── _download.py           (p1)  shared download helpers
│   ├── download_vistex.py     (p1)  -> data/raw/vistex/
│   ├── download_usptex.py     (p1)  -> data/raw/usptex/
│   └── download_brodatz.py    (p1)  -> data/raw/brodatz/
├── tests/                           run with: pytest
│   ├── test_data.py           (p1)
│   ├── test_lbp.py            (p2)
│   ├── test_features.py       (p2)
│   └── test_lda.py            (p3)
├── data/raw/                  (p1)  downloaded datasets, not committed
├── cache/                     (p1)  cached feature matrices (.npy), not committed
├── figures/                   (p2, p3)  LBP map examples (p2), result plots (p3)
├── results/                   (p3)  result tables (.csv / .tex)
├── report/                    (all)  IEEE LaTeX report, each part writes its own section
└── paper/
    └── backes2024_multilevel_lbp.pdf
```

## Working rules

- Each person works on their own branch and edits only their own files (listed below). Merge into `main` through a PR.
- Only Part 1 edits `README.md`, `pyproject.toml` and `main.py`.
- Library code goes in `mlbp/`, the entry point is `main.py`, download scripts in `scripts/`, tests in `tests/`. Import as `from mlbp.features import extract_features`.
- No external LBP or LDA implementations in the pipeline (the assignment requires everything from scratch). Libraries may be used in tests for comparison only.

## Part 1: Data and repo (owner: ___)

Can start immediately; needs nothing from the others.

Files: `mlbp/data.py`, `tests/test_data.py`, `main.py`, `scripts/`, `README.md`, `pyproject.toml`

- [ ] Repo structure, README (setup, how to run, dataset download instructions)
- [ ] Vistex: 54 images, each split into 16 non-overlapping 128x128 sub-images (864 total), grayscale
- [ ] USPTex: 191 images of 512x384, each split into 12 non-overlapping 128x128 sub-images (2292 total), grayscale
- [ ] Brodatz: 40 classes x 10 images, 200x200, 256 gray levels (find this version or rebuild it; document how)
- [ ] `load_dataset()` + tests (image counts, shapes, labels, class balance)
- [ ] `main.py`: runs the full pipeline end to end and caches features per dataset (e.g. `.npy`)
- [ ] Report: Introduction, Discussion (collects the deviations from the paper)
- [ ] Video: paper overview; final video edit

## Part 2: Multi-level LBP features (owner: ___)

Can start immediately; test on any sample image.

Files: `mlbp/lbp.py`, `mlbp/features.py`, `tests/test_lbp.py`, `tests/test_features.py`

- [ ] LBP from scratch, 3x3 neighborhood, clockwise order
- [ ] 8 starting points, giving 8 level-1 maps
- [ ] Level 2: apply LBP to each level-1 map, giving 64 maps (73 in total with the original)
- [ ] Histogram per map, then mean, variance, contrast
- [ ] `extract_features()` returns `(219,)` in the agreed layout
- [ ] Tests: hand-checked 3x3 cases, map count = 73, output shape and order
- [ ] Figures: example LBP maps and histograms (like the paper's Fig. 1 and 2)
- [ ] Report: Methodology
- [ ] Video: method

## Part 3: Classification and experiments (owner: ___)

Can start immediately on random `(n, 219)` features or a small dataset subset.

Files: `mlbp/lda.py`, `mlbp/evaluate.py`, `mlbp/experiments.py`, `tests/test_lda.py`

- [ ] LDA from scratch (handle a singular within-class scatter, e.g. pseudo-inverse or regularization)
- [ ] Test: compare against sklearn's LDA on toy data (in the test only)
- [ ] `evaluate()` with the agreed validation protocol
- [ ] Column selection for the 7 combinations (Original / L1 / L2) x 2 feature sets (mean + var, mean + var + contrast)
- [ ] Run 14 configs x 3 datasets = 42 experiments
- [ ] Reproduce Tables I and II; compare with the paper (best: 99.54 / 99.25 / 92.98%)
- [ ] Result tables and plots
- [ ] Report: Results
- [ ] Video: results, challenges

## Together

- [ ] Merge the report (IEEE conference format, max 4 pages)
- [ ] Merge the video (max 5 min), upload it, get the link
- [ ] Final check: code documented, README up to date, then submit
