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
# Fixed reproducible seed=42 (np.random.default_rng(42)) subsets matching results/subset_selection.json.
# Set to None to use every downloaded file instead. Changing these: bump FEATURE_VERSION (or delete cache/).
VISTEX_IMAGES: tuple[str, ...] | None = (
    "Bark.0009", "Bark.0010", "Bark.0011", "Brick.0000", "Brick.0003",
    "Buildings.0002", "Buildings.0003", "Buildings.0010", "Fabric.0007", "Fabric.0015",
    "Fabric.0016", "Flowers.0000", "Flowers.0001", "Flowers.0004", "Flowers.0005",
    "Food.0000", "Food.0001", "Food.0002", "Food.0003", "Food.0004",
    "Food.0008", "Grass.0000", "Grass.0002", "Leaves.0003", "Leaves.0006",
    "Leaves.0011", "Leaves.0013", "Leaves.0014", "Metal.0001", "Misc.0000",
    "Misc.0001", "Paintings.11.0000", "Paintings.11.0002", "Paintings.11.0003", "Paintings.41.0000",
    "Paintings.41.0001", "Sand.0001", "Sand.0003", "Sand.0006", "Stone.0001",
    "Stone.0003", "Terrain.0000", "Terrain.0004", "Terrain.0007", "Tile.0001",
    "Tile.0010", "Water.0001", "Water.0004", "Water.0005", "WheresWaldo.0000",
    "WheresWaldo.0001", "WheresWaldo.0002", "Wood.0000", "Wood.0002",
)
BRODATZ_PLATES: tuple[str, ...] | None = (
    "D7", "D8", "D10", "D12", "D18", "D19", "D25", "D32",
    "D34", "D36", "D41", "D42", "D45", "D46", "D47", "D48",
    "D50", "D56", "D57", "D58", "D60", "D63", "D64", "D66",
    "D68", "D70", "D72", "D77", "D79", "D82", "D83", "D87",
    "D90", "D91", "D92", "D94", "D96", "D97", "D103", "D108",
)

FEATURE_VERSION = 2  # bump when features or subsets change, invalidates cache/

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
