from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"

DATASETS = ("vistex", "brodatz", "usptex")

VISTEX_TILE = 128
BRODATZ_CROP = 200
BRODATZ_CROPS_PER_PLATE = 10

# Paper's subsets (54 Vistex images, 40 Brodatz plates) aren't listed in paper or refs.
# None = use every downloaded file; else names without extension, e.g. "Bark.0000", "D1".
# Changing these: bump FEATURE_VERSION (or delete cache/).
VISTEX_IMAGES: tuple[str, ...] | None = None
BRODATZ_PLATES: tuple[str, ...] | None = None

FEATURE_VERSION = 1  # bump when features change, invalidates cache/

N_STARTS = 8  # LBP starting points = maps per level
N_MAPS = 73  # 1 + 8 + 64
# np.pad mode for LBP borders: "constant" = zero padding, "edge" = replicate
LBP_PADDING = "constant"
STATS = ("mean", "var", "contrast")
# map k -> columns 3k..3k+2 = [mean, var, contrast]
# L0 = original (map 0), L1 = maps 1-8, L2 = maps 9-72
LEVEL_MAPS = {"L0": range(0, 1), "L1": range(1, 9), "L2": range(9, 73)}

# ids 1-7 as in Tables I and II
COMBINATIONS = {
    1: ("L0",),
    2: ("L1",),
    3: ("L0", "L1"),
    4: ("L2",),
    5: ("L0", "L2"),
    6: ("L1", "L2"),
    7: ("L0", "L1", "L2"),
}
FEATURE_SETS = {"table1": ("mean", "var"), "table2": ("mean", "var", "contrast")}

# paper results (%), for comparison: {PAPER[table][id] = (vistex, brodatz, usptex)} 
# type: dict[str: dict[int: tuple(int, int, int)]]
PAPER = {
    "table1": {
        1: (38.43, 52.25, 16.27),
        2: (80.09, 92.75, 68.32),
        3: (90.28, 95.75, 78.05),
        4: (97.69, 99.25, 87.57),
        5: (98.84, 99.25, 91.01),
        6: (97.92, 98.75, 89.01),
        7: (99.19, 99.25, 91.93),
    },
    "table2": {
        1: (38.31, 54.50, 14.92),
        2: (80.79, 92.50, 70.64),
        3: (91.78, 97.25, 79.76),
        4: (98.26, 99.25, 88.18),
        5: (99.31, 99.50, 91.71),
        6: (98.61, 99.00, 90.05),
        7: (99.54, 99.25, 92.98),
    },
}
