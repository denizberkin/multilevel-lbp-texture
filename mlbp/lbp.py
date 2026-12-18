import numpy as np
from numpy.typing import NDArray


def lbp_map(image: NDArray[np.uint8], start: int) -> NDArray[np.uint8]:
    """Neighbour at `start` (0-7) gets weight 2^0, then clockwise."""
    raise NotImplementedError


def multilevel_maps(image: NDArray[np.uint8]) -> list[NDArray[np.uint8]]:
    """[L0 original, 8 x L1, 64 x L2]; L2 map (i, j) at 9 + 8*i + j."""
    raise NotImplementedError
