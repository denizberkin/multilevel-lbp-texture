import csv

from mlbp import results
from mlbp.constants import COMBINATIONS, FEATURE_SETS


def _fake_scores(base: float = 0.85) -> dict[str, dict[int, float]]:
    return {
        table: {combo_id: min(1.0, base + 0.01 * combo_id) for combo_id in COMBINATIONS}
        for table in FEATURE_SETS
    }


def test_save_writes_csv_md_and_png(tmp_path):
    results.save("usptex", _fake_scores(), out_dir=tmp_path)

    csv_path = tmp_path / "usptex_results.csv"
    md_path = tmp_path / "usptex_results.md"
    png_path = tmp_path / "usptex_comparison.png"

    for p in (csv_path, md_path, png_path):
        assert p.exists()
        assert p.stat().st_size > 0

    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 14
    assert rows[0]["paper_pct"] == "16.27"

    md_text = md_path.read_text(encoding="utf-8")
    assert "92.98" in md_text
    assert "Diff (%)" in md_text


def test_save_handles_unknown_dataset(tmp_path):
    results.save("synthetic", _fake_scores(0.5), out_dir=tmp_path)

    csv_path = tmp_path / "synthetic_results.csv"
    md_path = tmp_path / "synthetic_results.md"
    png_path = tmp_path / "synthetic_comparison.png"

    for p in (csv_path, md_path, png_path):
        assert p.exists()
        assert p.stat().st_size > 0

    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 14
    assert rows[0]["paper_pct"] == ""
    assert "N/A" in md_path.read_text(encoding="utf-8")


def test_save_supports_paper_dataset_override(tmp_path):
    results.save(
        "brodatz_subset40",
        _fake_scores(),
        out_dir=tmp_path,
        paper_dataset="brodatz",
    )

    csv_path = tmp_path / "brodatz_subset40_results.csv"
    md_path = tmp_path / "brodatz_subset40_results.md"
    png_path = tmp_path / "brodatz_subset40_comparison.png"

    for p in (csv_path, md_path, png_path):
        assert p.exists()
        assert p.stat().st_size > 0

    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 14
    assert rows[0]["paper_pct"] == "52.25"
    assert "99.25" in md_path.read_text(encoding="utf-8")
