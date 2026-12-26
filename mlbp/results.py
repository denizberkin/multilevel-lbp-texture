"""Save experiment comparison tables (CSV, Markdown) and plots to results/."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mlbp.constants import COMBINATIONS, DATASETS, FEATURE_SETS, PAPER, RESULTS_DIR
from mlbp.features import columns


def _build_rows(
    dataset: str, results: dict, paper_dataset: str | None = None
) -> list[dict]:
    paper_key = paper_dataset or dataset
    paper_idx = DATASETS.index(paper_key) if paper_key in DATASETS else None
    rows: list[dict] = []
    for table in FEATURE_SETS:
        stats = FEATURE_SETS[table]
        for combo_id, levels in COMBINATIONS.items():
            levels_str = "+".join(levels)
            n_features = int(len(columns(levels, stats)))
            ours_pct = float(results[table][combo_id]) * 100.0
            paper_pct = (
                float(PAPER[table][combo_id][paper_idx])
                if paper_idx is not None
                else None
            )
            diff_pct = (ours_pct - paper_pct) if paper_pct is not None else None
            rows.append(
                {
                    "dataset": dataset,
                    "table": table,
                    "id": combo_id,
                    "levels": levels_str,
                    "n_features": n_features,
                    "ours_pct": ours_pct,
                    "paper_pct": paper_pct,
                    "diff_pct": diff_pct,
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "dataset",
        "table",
        "id",
        "levels",
        "n_features",
        "ours_pct",
        "paper_pct",
        "diff_pct",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "ours_pct": f"{row['ours_pct']:.2f}",
                    "paper_pct": (
                        f"{row['paper_pct']:.2f}"
                        if row["paper_pct"] is not None
                        else ""
                    ),
                    "diff_pct": (
                        f"{row['diff_pct']:+.2f}"
                        if row["diff_pct"] is not None
                        else ""
                    ),
                }
            )


def _write_markdown(path: Path, dataset: str, rows: list[dict]) -> None:
    lines = [f"# {dataset} Results vs. Paper\n"]
    for table in FEATURE_SETS:
        stats = ", ".join(FEATURE_SETS[table])
        lines.append(f"## {table} ({stats})\n")
        lines.append("| Id | Levels | Features | Ours (%) | Paper (%) | Diff (%) |")
        lines.append("|---:|---|---:|---:|---:|---:|")
        for row in rows:
            if row["table"] != table:
                continue
            paper_str = (
                f"{row['paper_pct']:.2f}" if row["paper_pct"] is not None else "N/A"
            )
            diff_str = (
                f"{row['diff_pct']:+.2f}" if row["diff_pct"] is not None else "N/A"
            )
            lines.append(
                f"| {row['id']} | {row['levels']} | {row['n_features']} "
                f"| {row['ours_pct']:.2f} | {paper_str} | {diff_str} |"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_plot(path: Path, dataset: str, rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    combo_ids = list(COMBINATIONS.keys())
    x = np.arange(len(combo_ids))
    width = 0.36

    for ax, table in zip(axes, FEATURE_SETS):
        table_rows = [r for r in rows if r["table"] == table]
        ours = [r["ours_pct"] for r in table_rows]
        paper = [r["paper_pct"] for r in table_rows]
        has_paper = all(p is not None for p in paper)

        if has_paper:
            ax.bar(x - width / 2, ours, width, label="Ours")
            ax.bar(x + width / 2, paper, width, label="Paper")
        else:
            ax.bar(x, ours, width * 1.4, label="Ours")

        labels = [f"{r['id']}\n({r['levels']})" for r in table_rows]
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        stats_desc = ", ".join(FEATURE_SETS[table])
        ax.set_title(f"{table} ({stats_desc})")
        ax.set_xlabel("Combination Id (Levels)")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()

    axes[0].set_ylabel("Classification Accuracy (%)")
    fig.suptitle(f"Multi-level LBP + LDA Accuracy Comparison ({dataset})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _print_summary(dataset: str, rows: list[dict]) -> None:
    print(f"\n=== {dataset} ===")
    print(f"{'Table':<8} {'Id':>2} {'Levels':<10} {'Feat':>4} {'Ours%':>7} {'Paper%':>7} {'Diff':>7}")
    for row in rows:
        paper_str = (
            f"{row['paper_pct']:7.2f}" if row["paper_pct"] is not None else "    N/A"
        )
        diff_str = (
            f"{row['diff_pct']:+7.2f}" if row["diff_pct"] is not None else "    N/A"
        )
        print(
            f"{row['table']:<8} {row['id']:>2} {row['levels']:<10} "
            f"{row['n_features']:>4} {row['ours_pct']:7.2f} {paper_str} {diff_str}"
        )


def save(
    dataset: str,
    results: dict,
    out_dir: Path | None = None,
    paper_dataset: str | None = None,
) -> None:
    """Tables (vs. the paper's numbers) and plots into results/."""
    target_dir = out_dir or RESULTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    rows = _build_rows(dataset, results, paper_dataset=paper_dataset)
    _write_csv(target_dir / f"{dataset}_results.csv", rows)
    _write_markdown(target_dir / f"{dataset}_results.md", dataset, rows)
    _write_plot(target_dir / f"{dataset}_comparison.png", dataset, rows)
    _print_summary(dataset, rows)
