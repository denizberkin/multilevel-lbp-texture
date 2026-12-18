import numpy as np
from numpy.typing import NDArray

from mlbp.constants import LBP_PADDING, N_STARTS

# (dy, dx) of the 3x3 neighbours, clockwise from top-left
NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))


def shifted(padded: NDArray[np.uint8], dy: int, dx: int) -> NDArray[np.uint8]:
    """Neighbour at (dy, dx) of every pixel, same shape as the unpadded image."""
    h = padded.shape[0] - 2
    w = padded.shape[1] - 2
    return padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]


def lbp_map(image: NDArray[np.uint8], start: int) -> NDArray[np.uint8]:
    """Neighbour at `start` (0-7) gets weight 2^0, then clockwise."""
    padded = np.pad(image, 1, mode=LBP_PADDING)
    codes = np.zeros(image.shape, dtype=np.uint8)
    for bit in range(8):
        dy, dx = NEIGHBOURS[(start + bit) % 8]
        is_set = (shifted(padded, dy, dx) >= image).astype(np.uint8)
        codes |= is_set << bit
    return codes


def next_level(maps: list[NDArray[np.uint8]]) -> list[NDArray[np.uint8]]:
    """8 LBP maps (one per starting point) of each map, in that order."""
    return [lbp_map(m, start) for m in maps for start in range(N_STARTS)]


def multilevel_maps(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """(73, H, W): L0 original, 8 x L1, 64 x L2; L2 map (i, j) at 9 + 8*i + j."""
    level1 = next_level([image])
    level2 = next_level(level1)
    return np.stack([image] + level1 + level2)
