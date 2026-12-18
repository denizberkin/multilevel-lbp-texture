"""Usage: python scripts/plot_lbp_examples.py -> figures/lbp_<dataset>.png"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mlbp.constants import BRODATZ_CROP, RAW_DIR, ROOT, VISTEX_TILE
from mlbp.lbp import multilevel_maps
from mlbp.preprocess import crops, read_gray, tile

FIGURES = ROOT / "figures"


def samples() -> dict[str, np.ndarray]:
    vistex = read_gray(RAW_DIR / "vistex" / "Fabric.0000.ppm")
    brodatz = read_gray(RAW_DIR / "brodatz" / "D1.gif")
    return {
        "vistex": tile(vistex, VISTEX_TILE)[0],
        "usptex": read_gray(RAW_DIR / "usptex" / "c050_003.png"),
        "brodatz": crops(brodatz, BRODATZ_CROP, 1)[0],
    }


def show(ax: plt.Axes, image: np.ndarray, title: str) -> None:
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def plot_histogram(ax: plt.Axes, image: np.ndarray, title: str) -> None:
    counts = np.bincount(image.ravel(), minlength=256)
    ax.bar(range(256), counts, width=1)
    ax.set_title(title, fontsize=9)
    ax.set_yticks([])


def plot(name: str, image: np.ndarray) -> None:
    maps = multilevel_maps(image)
    fig, axes = plt.subplots(4, 9, figsize=(18, 8.5))
    show(axes[0, 0], maps[0], "L0 original")
    for s in range(8):
        show(axes[0, s + 1], maps[1 + s], f"L1 start {s}")
        show(axes[1, s + 1], maps[9 + s], f"L2 (0, {s})")
        show(axes[2, s + 1], maps[9 + 8 * s], f"L2 ({s}, 0)")
    axes[1, 0].axis("off")
    axes[2, 0].axis("off")
    hists = {
        "L0": maps[0],
        "L1 start 0": maps[1],
        "L1 start 1": maps[2],
        "L1 start 4": maps[5],
        "L2 (0, 0)": maps[9],
        "L2 (7, 7)": maps[72],
    }
    for ax, (title, m) in zip(axes[3], hists.items()):
        plot_histogram(ax, m, f"histogram {title}")
    for ax in axes[3, len(hists):]:
        ax.axis("off")
    fig.suptitle(f"{name}: rows = L1 maps, L2 of L1 start 0, start 0 of each L1")
    fig.tight_layout()
    fig.savefig(FIGURES / f"lbp_{name}.png", dpi=90)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    for name, image in samples().items():
        plot(name, image)
        print(f"saved figures/lbp_{name}.png")


if __name__ == "__main__":
    main()
