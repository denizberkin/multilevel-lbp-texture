import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray[np.uint8]:
    raise NotImplementedError


def tile(image: np.ndarray, size: int) -> list[np.ndarray]:
    """Non-overlapping, row by row."""
    raise NotImplementedError


def crops(image: np.ndarray, size: int, n: int) -> list[np.ndarray]:
    """May overlap if n doesn't fit as a grid."""
    raise NotImplementedError
