"""Usage: python scripts/plot_report_figures.py -> figures/, presentation/figures/"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from mlbp.constants import BRODATZ_CROP, RAW_DIR, RESULTS_DIR, ROOT, VISTEX_TILE
from mlbp.features import histogram, histogram_stats
from mlbp.lbp import multilevel_maps
from mlbp.preprocess import crops, read_gray, tile

FIGURES = ROOT / "figures"
SLIDE_FIGURES = ROOT / "presentation" / "figures"  # used only by the slides
OURS = "#1757ac"
ORANGE = "#f4a06a"
PAPER = ORANGE
TEXT = "#191919"
MUTED = "#666666"
TARGETS = {
    "usptex": "USPTex (191)",
    "vistex_subset54": "Vistex (54)",
    "brodatz_subset40": "Brodatz (40)",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


def save(fig: plt.Figure, name: str, exts: tuple[str, ...] = ("pdf",),
         folder: Path = FIGURES) -> None:
    for ext in exts:  # pdf for LaTeX, png for the markdown files
        fig.savefig(folder / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02,
                    dpi=150)
    plt.close(fig)


def read_results(target: str) -> list[dict]:
    with open(RESULTS_DIR / f"{target}_results.csv") as f:
        return list(csv.DictReader(f))


def show(ax: plt.Axes, image: np.ndarray) -> None:
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def dataset_samples() -> dict[str, list[np.ndarray]]:
    vistex = ["Bark.0000", "Fabric.0000", "Flowers.0000", "Water.0001"]
    usptex = ["c030_001", "c050_003", "c100_002", "c150_004"]
    brodatz = ["D1", "D20", "D57", "D84"]
    return {
        "Vistex": [tile(read_gray(RAW_DIR / "vistex" / f"{n}.ppm"), VISTEX_TILE)[5]
                   for n in vistex],
        "USPTex": [read_gray(RAW_DIR / "usptex" / f"{n}.png") for n in usptex],
        "Brodatz": [crops(read_gray(RAW_DIR / "brodatz" / f"{n}.gif"), BRODATZ_CROP, 1)[0]
                    for n in brodatz],
    }


def plot_datasets() -> None:
    samples = dataset_samples()
    fig, axes = plt.subplots(3, 4, figsize=(4.2, 3.3))
    for row, (name, images) in zip(axes, samples.items()):
        for ax, image in zip(row, images):
            show(ax, image)
        row[0].set_ylabel(name, fontsize=9)
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    save(fig, "datasets")


def example_image() -> np.ndarray:
    return read_gray(RAW_DIR / "usptex" / "c050_003.png")


def plot_levels() -> None:
    maps = multilevel_maps(example_image())
    picks = [(0, "Level 0 (original)"), (1, "Level 1 map"), (9, "Level 2 map")]
    fig, axes = plt.subplots(2, 3, figsize=(5.4, 3.4), height_ratios=[1.6, 1])
    for col, (k, title) in enumerate(picks):
        show(axes[0, col], maps[k])
        axes[0, col].set_title(title, fontsize=9)
        hist = axes[1, col]
        hist.bar(range(256), histogram(maps[k]), width=1.0, color=OURS)
        hist.set_yticks([])
        hist.set_xticks([0, 255])
        hist.spines["left"].set_visible(False)
    axes[1, 0].set_ylabel("histogram")
    fig.subplots_adjust(wspace=0.12, hspace=0.25)
    save(fig, "levels")


def plot_feature_example() -> None:
    level1 = multilevel_maps(example_image())[1]
    p = histogram(level1)
    mean, var, contrast = histogram_stats(level1)
    fig, (ax_map, ax) = plt.subplots(1, 2, figsize=(5.4, 1.9), width_ratios=[1, 2.6])
    show(ax_map, level1)
    ax_map.set_title("level-1 map", fontsize=9)
    ax.bar(range(256), p, width=1.0, color=OURS)
    ax.axvspan(mean - var ** 0.5, mean + var ** 0.5, color=ORANGE, alpha=0.25, lw=0,
               zorder=0, label="mean ± std")
    ax.axvline(mean, color=TEXT, linestyle="--", linewidth=1, label="mean")
    ax.set_ylim(0, np.sort(p)[-3] * 1.2)  # two spikes run off the top
    stats = f"mean  {mean:.0f}\nvariance  {var:.0f}\ncontrast  {contrast:.0f}"
    ax.text(1.04, 0.5, stats, transform=ax.transAxes, va="center", fontsize=9,
            color=TEXT, linespacing=1.6)
    ax.set_title("histogram p(i) of its codes", fontsize=9)
    ax.set_xticks([0, 128, 255])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7)
    save(fig, "feature_example", ("png",))


def plot_starts() -> None:
    maps = multilevel_maps(example_image())
    fig, axes = plt.subplots(2, 4, figsize=(5.4, 2.8))
    for start, ax in enumerate(axes.ravel()):
        show(ax, maps[1 + start])
        ax.set_title(f"start {start}", fontsize=8)
    fig.subplots_adjust(wspace=0.05, hspace=0.3)
    save(fig, "starts", folder=SLIDE_FIGURES)


def save_thumbnails() -> None:
    maps = multilevel_maps(example_image())
    folder = SLIDE_FIGURES / "thumbs"
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(maps[0]).save(folder / "l0.png")  # exact gray values, read by manim
    for start in range(8):
        plt.imsave(folder / f"l1_{start}.png", maps[1 + start], cmap="gray")
        plt.imsave(folder / f"l2_0_{start}.png", maps[9 + start], cmap="gray")
    for name, images in dataset_samples().items():
        for i, image in enumerate(images):
            Image.fromarray(image).save(folder / f"{name.lower()}_{i}.png")


def plot_rotation() -> None:
    maps = multilevel_maps(example_image())
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 1.8), sharey=True)
    for start, color, style in [(0, OURS, "-"), (1, ORANGE, "--")]:
        p = histogram(maps[1 + start])
        axes[0].plot(range(256), p, color=color, linewidth=0.9, label=f"start {start}")
        axes[1].plot(np.sort(p)[::-1][:60], color=color, linewidth=1.6, linestyle=style)
    axes[0].set_title("histogram", fontsize=9)
    axes[1].set_title("same bars, sorted by height", fontsize=9)
    axes[0].legend(fontsize=7)
    for ax in axes:
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    save(fig, "rotation", ("pdf", "png"))


def bars(ax: plt.Axes, rows: list[dict], title: str) -> None:
    ids = np.array([int(r["id"]) for r in rows])
    ours = [float(r["ours_pct"]) for r in rows]
    paper = [float(r["paper_pct"]) for r in rows]
    ax.bar(ids - 0.19, paper, width=0.36, color=PAPER, label="Paper")
    ax.bar(ids + 0.19, ours, width=0.36, color=OURS, label="Ours")
    ax.set_title(title, fontsize=9, color=TEXT)
    ax.set_xticks(ids)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)


def plot_results(table: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1), sharey=True)
    for ax, (target, title) in zip(axes, TARGETS.items()):
        rows = [r for r in read_results(target) if r["table"] == table]
        bars(ax, rows, title)
        ax.set_xlabel("combination id")
    axes[0].set_ylabel("accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
               fontsize=8, bbox_to_anchor=(0.5, 1.1))
    fig.subplots_adjust(wspace=0.08)
    save(fig, f"results_{table}", ("pdf", "png"))


def plot_feature_count() -> None:
    rows = [r for r in read_results("usptex") if r["table"] == "table2"]
    rows.sort(key=lambda r: int(r["n_features"]))
    labels = [f'{r["levels"]}  ({r["n_features"]})' for r in rows]
    acc = [float(r["ours_pct"]) for r in rows]
    colors = [ORANGE if r["id"] == "6" else OURS for r in rows]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.barh(range(len(rows)), acc, height=0.6, color=colors)
    for y, a in enumerate(acc):
        ax.text(a + 1, y, f"{a:.1f}", va="center", fontsize=7, color=TEXT)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlim(0, 108)
    ax.set_xlabel("accuracy (%), USPTex")
    ax.invert_yaxis()
    save(fig, "feature_count")


def plot_subsets() -> None:
    with open(RESULTS_DIR / "subset_sensitivity.csv") as f:
        rows = list(csv.DictReader(f))
    paper = {"vistex": 99.54, "brodatz": 99.25}
    names = {"vistex": "Vistex (54 of 167)", "brodatz": "Brodatz (40 of 111)"}
    fig, ax = plt.subplots(figsize=(3.8, 1.75))
    for y, dataset in enumerate(paper):
        acc = [float(r["acc_pct"]) for r in rows if r["dataset"] == dataset]
        jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(acc))
        ax.scatter(acc, y + jitter, s=14, color=OURS, alpha=0.8, zorder=3,
                   label="Ours, 20 random subsets" if y == 0 else None)
        ax.scatter([paper[dataset]], [y], marker="D", s=34, color=PAPER, zorder=4,
                   edgecolor="white", linewidths=0.8,
                   label="Paper" if y == 0 else None)
    ax.set_yticks(range(len(paper)))
    ax.set_yticklabels([names[d] for d in paper])
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel("accuracy (%), combo 7 (mean + var + contrast)", fontsize=8)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.6)
    ax.legend(loc="upper left", fontsize=7)
    save(fig, "subsets", ("pdf", "png"))


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    SLIDE_FIGURES.mkdir(exist_ok=True)
    plot_datasets()
    plot_levels()
    plot_feature_example()
    plot_starts()
    save_thumbnails()
    plot_rotation()
    plot_results("table2")
    plot_feature_count()
    plot_subsets()


if __name__ == "__main__":
    main()
