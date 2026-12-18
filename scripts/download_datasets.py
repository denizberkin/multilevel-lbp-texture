"""
Script to download all sets, just pipes them one after another. (~237MB)

Usage: python scripts/download_datasets.py
"""

from .download_brodatz import main as brodatz
from .download_usptex import main as usptex
from .download_vistex import main as vistex

def main():
    brodatz()
    usptex()
    vistex()


if __name__ == "__main__":
    main()
