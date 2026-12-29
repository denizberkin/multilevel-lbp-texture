import csv
import sys
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # mlbp is not installed in the manim env

from mlbp.constants import RESULTS_DIR  # noqa: E402
from mlbp.features import histogram, histogram_stats  # noqa: E402
from mlbp.lbp import multilevel_maps  # noqa: E402

TARGETS = {"usptex": "USPTex (191)", "vistex_subset54": "Vistex (54)",
           "brodatz_subset40": "Brodatz (40)"}


@cache
def example_maps() -> np.ndarray:
    """The 73 maps of the example image (USPTex c050_003)."""
    image = Image.open(ROOT / "presentation" / "figures" / "thumbs" / "l0.png")
    return multilevel_maps(np.asarray(image))


def results(target: str, table: str = "table2") -> list[dict]:
    with open(RESULTS_DIR / f"{target}_results.csv") as f:
        return [row for row in csv.DictReader(f) if row["table"] == table]


def subset_accuracies(dataset: str = "vistex") -> list[float]:
    with open(RESULTS_DIR / "subset_sensitivity.csv") as f:
        return [float(row["acc_pct"]) for row in csv.DictReader(f)
                if row["dataset"] == dataset]
