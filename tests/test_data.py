import numpy as np
import pytest
from PIL import Image

from mlbp.constants import RAW_DIR
from mlbp.data import load_dataset
from mlbp.preprocess import crops, tile, to_grayscale


def test_grayscale_matches_pil():
    rgb = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    ours = to_grayscale(rgb).astype(int)
    pil = np.asarray(Image.fromarray(rgb).convert("L")).astype(int)
    assert np.abs(ours - pil).max() <= 1


def test_tile_row_by_row():
    image = np.arange(512 * 512).reshape(512, 512)
    tiles = tile(image, 128)
    assert len(tiles) == 16
    assert tiles[1][0, 0] == image[0, 128]   # 2nd tile: right of the 1st
    assert tiles[4][0, 0] == image[128, 0]   # 5th tile: start of the 2nd row
    assert sum(t.sum() for t in tiles) == image.sum()  # covers every pixel once


def test_crops_inside_and_distinct():
    image = np.random.default_rng(0).integers(0, 256, (640, 640), dtype=np.uint8)
    out = crops(image, 200, 10)
    assert len(out) == 10
    assert all(c.shape == (200, 200) for c in out)
    assert len({c.tobytes() for c in out}) == 10


@pytest.mark.parametrize("name, n_classes, per_class, size", [
    ("vistex", None, 16, 128),
    ("usptex", 191, 12, 128),
    ("brodatz", None, 10, 200),
])
def test_loader(name, n_classes, per_class, size):
    if not (RAW_DIR / name).exists():
        pytest.skip(f"{name} not downloaded")
    images, labels = load_dataset(name)
    assert len(images) == len(labels)
    assert all(img.dtype == np.uint8 and img.shape == (size, size) for img in images)
    classes, counts = np.unique(labels, return_counts=True)
    assert np.array_equal(classes, np.arange(len(classes)))   # labels 0..C-1
    assert (counts == per_class).all()
    if n_classes:
        assert len(classes) == n_classes
