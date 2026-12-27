"""Feature values on synthetic images; real-image tests are in test_features.py."""
import numpy as np
import pytest

from mlbp.constants import COMBINATIONS, FEATURE_SETS
from mlbp.features import (
    columns,
    extract_all,
    extract_features,
    histogram,
    histogram_stats,
)
from mlbp.lbp import multilevel_maps


def random_image(seed: int, size: int = 32) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (size, size), dtype=np.uint8)


# --- histogram and its three statistics ---

def test_histogram_is_a_distribution():
    p = histogram(np.array([[0, 0], [64, 255]], dtype=np.uint8))
    assert p.shape == (256,)
    assert (p[0], p[64], p[255]) == (0.5, 0.25, 0.25)
    assert p.sum() == 1


def test_stats_hand_example():
    # p(0) = 1/2, p(64) = 1/4, p(255) = 1/4
    # mean     = 64/4 + 255/4                                    = 79.75
    # contrast = 64^2/4 + 255^2/4                                = 17280.25
    # var      = 79.75^2/2 + (64 - 79.75)^2/4 + (255 - 79.75)^2/4 = 10920.1875
    image = np.array([[0, 0], [64, 255]], dtype=np.uint8)
    assert np.allclose(histogram_stats(image), [79.75, 10920.1875, 17280.25])


def test_stats_of_a_flat_image():
    flat = np.full((8, 8), 200, dtype=np.uint8)
    assert np.allclose(histogram_stats(flat), [200, 0, 200 ** 2])


def test_stats_match_the_pixels():
    image = random_image(0)
    pixels = image.astype(np.float64)
    expected = [pixels.mean(), pixels.var(), (pixels ** 2).mean()]
    assert np.allclose(histogram_stats(image), expected)


def test_stats_do_not_depend_on_image_size():
    image = random_image(1)
    assert np.allclose(histogram_stats(image), histogram_stats(np.tile(image, (2, 3))))


# --- 219-value vector and its columns ---

def test_vector_layout():
    image = random_image(2)
    f = extract_features(image)
    assert f.shape == (219,)
    for k, m in enumerate(multilevel_maps(image)):
        assert np.array_equal(f[3 * k:3 * k + 3], histogram_stats(m))


def test_extract_all_stacks_images_in_order():
    images = [random_image(s) for s in range(3)]
    x = extract_all(images)
    assert x.shape == (3, 219)
    assert np.array_equal(x[2], extract_features(images[2]))


@pytest.mark.parametrize("table, sizes", [
    ("table1", [2, 16, 18, 128, 130, 144, 146]),
    ("table2", [3, 24, 27, 192, 195, 216, 219]),
])
def test_seven_combinations_have_the_right_size(table, sizes):
    stats = FEATURE_SETS[table]
    found = [len(columns(levels, stats)) for levels in COMBINATIONS.values()]
    assert found == sizes


def test_columns_select_the_right_values():
    image = random_image(3)
    l1_means = extract_features(image)[columns(("L1",), ("mean",))]
    assert np.allclose(l1_means, [m.mean() for m in multilevel_maps(image)[1:9]])


# --- redundancy, used in the report ---

def test_energy_and_entropy_would_be_redundant():
    # a new starting point only reorders the bins, so any feature that ignores the
    # bin order (energy, entropy) is identical in all 8 L1 maps; the mean is not
    bins = [np.sort(histogram(m)) for m in multilevel_maps(random_image(4))[1:9]]
    assert all(np.array_equal(bins[0], b) for b in bins[1:])


def test_l2_means_are_linearly_dependent():
    # two pixels are equal in one L1 map iff they are equal in all 8, which ties the 64 L2
    # means together: the LDA scatter matrix is singular, so use pinv instead of inv
    x = extract_all([random_image(s, size=16) for s in range(150)])
    means = x[:, columns(("L2",), ("mean",))]
    z = (means - means.mean(axis=0)) / means.std(axis=0)
    assert np.linalg.matrix_rank(z, tol=1e-6) < 64
