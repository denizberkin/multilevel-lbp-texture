from pathlib import Path

import numpy as np


def load(raw_dir: Path) -> tuple[list[np.ndarray[np.uint8]], np.ndarray[np.int64]]:
    raise NotImplementedError
