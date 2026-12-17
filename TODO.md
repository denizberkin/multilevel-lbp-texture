# TODO (due Jan 10, 2027)

Paper: Backes (2024), [Texture Classification Using Features from Multi-level LBP](https://doi.org/10.23919/EUSIPCO63174.2024.10715084) ([PDF](https://eurasip.org/Proceedings/Eusipco/Eusipco2024/pdfs/0000466.pdf))

## Shared functions --- all separate parts should use

```python
import numpy as np
from numpy.typing import NDArray

# Part 1: name is "vistex", "brodatz" or "usptex"
# returns grayscale images (H, W) and integer labels (n_images,)
def load_dataset(name: str) -> tuple[list[NDArray[np.uint8]], NDArray[np.int64]]: ...

# Part 2: returns shape (219,), ordered original, level 1, level 2;
# each image gives mean, variance, contrast
def extract_features(image: NDArray[np.uint8]) -> NDArray[np.float64]: ...

# Part 3: X is (n_images, n_features), y is (n_images,); returns accuracy in [0, 1]
def evaluate(X: NDArray[np.float64], y: NDArray[np.int64]) -> float: ...
```

## Part 1: Data and repo
- [ ] Create GitHub repo, structure, README
- [ ] Prepare Vistex (864 images) and USPTex (2292), grayscale 128x128
- [ ] Find or rebuild Brodatz (40 classes x 10, 200x200)
- [ ] Report: Introduction, Discussion
- [ ] Video: paper overview

## Part 2: LBP features
- [ ] LBP from scratch with 8 starting points (8 maps)
- [ ] Level 2 maps (64), 73 images in total
- [ ] Mean, variance, contrast from each histogram
- [ ] Report: Methodology
- [ ] Video: method

## Part 3: Classification and experiments
- [ ] LDA from scratch, choose validation protocol (not stated in paper)
- [ ] Reproduce Tables I and II (7 combinations x 3 datasets)
- [ ] Compare with paper: 99.54 / 99.25 / 92.98%
- [ ] Report: Results
- [ ] Video: results, challenges

## Together
- [ ] Merge report (IEEE format, max 4 pages) and video (max 5 min), then submit
