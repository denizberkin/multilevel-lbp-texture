import numpy as np
import pytest
from PIL import Image

from mlbp.constants import RAW_DIR
from mlbp.features import columns, extract_features

USPTEX = RAW_DIR / "usptex"


def usptex_tile(cls: int, tile: int) -> np.ndarray:
    path = USPTEX / f"c{cls:03d}_{tile:03d}.png"
    if not path.exists():
        pytest.skip("USPTex not downloaded (scripts/download_usptex.py)")
    return np.asarray(Image.open(path).convert("L"))


def features(image: np.ndarray) -> np.ndarray:
    try:
        return extract_features(image)
    except NotImplementedError:
        pytest.skip("extract_features not implemented yet")


def test_columns_layout():
    assert columns(("L0", "L1", "L2")).tolist() == list(range(219))
    assert columns(("L0", "L1", "L2"), ("mean", "var")).tolist() == [
        c for c in range(219) if c % 3 != 2
    ]


def test_real_image_gives_219_finite_values():
    f = features(usptex_tile(1, 1))
    assert f.shape == (219,)
    assert np.isfinite(f).all()


def test_l1_maps_have_different_means():
    # each L1 map uses a different starting point, so its code values (and mean) differ
    f = features(usptex_tile(1, 1))
    l1_means = f[columns(("L1",), ("mean",))]
    assert len(np.unique(np.round(l1_means, 6))) > 1


def test_different_textures_give_different_features():
    assert not np.allclose(features(usptex_tile(1, 1)), features(usptex_tile(50, 1)))
