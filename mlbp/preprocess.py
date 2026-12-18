"""Generic preprocessing methods defined here."""
import math
from pathlib import Path

import numpy as np
from PIL import Image

LUMA = np.array([0.299, 0.587, 0.114])  # old tv/video standard, convert RGB -> grayscale


def read_gray(path: Path) -> np.ndarray[np.uint8]:
    return to_grayscale(np.asarray(Image.open(path)))


def to_grayscale(image: np.ndarray) -> np.ndarray[np.uint8]:
    if image.ndim == 2:
        return image.astype(np.uint8)
    gray = image[..., :3].astype(np.float64) @ LUMA
    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


def tile(image: np.ndarray, size: int) -> list[np.ndarray]:
    """Non-overlapping, row by row."""
    h, w = image.shape[:2]
    return [image[y:y + size, x:x + size]
            for y in range(0, h - size + 1, size)
            for x in range(0, w - size + 1, size)]


def crops(image: np.ndarray, size: int, n: int) -> list[np.ndarray]:
    """First n of an evenly spaced grid, row by row; overlaps if n doesn't fit."""
    h, w = image.shape[:2]
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    ys = np.linspace(0, h - size, rows).round().astype(int)
    xs = np.linspace(0, w - size, cols).round().astype(int)
    return [image[y:y + size, x:x + size] for y in ys for x in xs][:n]
