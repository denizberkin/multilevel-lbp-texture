import numpy as np
import pytest

from mlbp.constants import LBP_PADDING, RAW_DIR
from mlbp.lbp import NEIGHBOURS, lbp_map, multilevel_maps
from mlbp.preprocess import read_gray


def reference_lbp(image: np.ndarray, start: int) -> np.ndarray:
    """Slow, pixel by pixel version of the paper's equation (1)."""
    padded = np.pad(image, 1, mode=LBP_PADDING).astype(int)
    h, w = image.shape
    codes = np.zeros((h, w), dtype=int)
    for y in range(h):
        for x in range(w):
            centre = padded[y + 1, x + 1]
            for bit in range(8):
                dy, dx = NEIGHBOURS[(start + bit) % 8]
                if padded[y + 1 + dy, x + 1 + dx] >= centre:
                    codes[y, x] += 2 ** bit
    return codes


def rotate_right(codes: np.ndarray, k: int) -> np.ndarray:
    codes = codes.astype(int)
    return ((codes >> k) | (codes << (8 - k))) & 0xFF


@pytest.fixture
def sample() -> np.ndarray:
    path = RAW_DIR / "usptex" / "c050_003.png"
    if not path.exists():
        pytest.skip("USPTex not downloaded")
    return read_gray(path)


def test_hand_example():
    # neighbours clockwise from top-left: 9 8 7 / 6 . 4 / 3 2 1 around a centre of 5
    image = np.array([[9, 8, 7], [3, 5, 6], [1, 2, 4]], dtype=np.uint8)
    # start 0 (top-left): bits 1 1 1 1 0 0 0 0 -> 15
    assert lbp_map(image, 0)[1, 1] == 0b00001111
    # start 3 (right): 6 4 2 1 3 9 8 7 -> bits 1 0 0 0 0 1 1 1 -> 1 + 32 + 64 + 128
    assert lbp_map(image, 3)[1, 1] == 0b11100001


def test_ties_count_as_one():
    flat = np.full((5, 5), 100, dtype=np.uint8)
    assert (lbp_map(flat, 0)[1:-1, 1:-1] == 255).all()


@pytest.mark.parametrize("start", range(8))
def test_matches_reference(start):
    image = np.random.default_rng(start).integers(0, 256, (12, 15), dtype=np.uint8)
    assert np.array_equal(lbp_map(image, start), reference_lbp(image, start))


def test_starts_are_bit_rotations(sample):
    # moving the start by k rotates every 8-bit code right by k
    base = lbp_map(sample, 0)
    for k in range(1, 8):
        assert np.array_equal(lbp_map(sample, k), rotate_right(base, k))


def test_multilevel_layout(sample):
    maps = multilevel_maps(sample)
    assert maps.shape == (73, *sample.shape)
    assert maps.dtype == np.uint8
    assert np.array_equal(maps[0], sample)
    for i in range(8):
        assert np.array_equal(maps[1 + i], lbp_map(sample, i))
        for j in range(8):
            assert np.array_equal(maps[9 + 8 * i + j], lbp_map(maps[1 + i], j))


def test_level1_maps_differ(sample):
    maps = multilevel_maps(sample)
    means = [maps[k].mean() for k in range(1, 9)]
    assert len(set(np.round(means, 6))) == 8
