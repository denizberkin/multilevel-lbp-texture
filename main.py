"""Usage: python main.py [vistex brodatz usptex]"""

import sys

from mlbp import cache, experiments, results
from mlbp.constants import DATASETS
from mlbp.data import load_dataset
from mlbp.features import extract_all


def main(datasets: list[str]) -> None:
    for name in datasets:
        cached = cache.load(name)  # load cached (mean, var, contrast) tuples
        if cached:
            x, y = cached
        else:
            images, y = load_dataset(name)  # read raw + preprocess (grayscale, tiles/crops)
            x = extract_all(images)         # per image: 73 LBP maps -> histogram stats -> 219
            cache.save(name, x, y)

        scores = experiments.run(x, y)      # LDA on 7 combinations x 2 feature sets
        results.save(name, scores)          # tables, plots


if __name__ == "__main__":
    main(sys.argv[1:] or list(DATASETS))
