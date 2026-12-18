"""
Full pipeline: 
    - load each dataset
    - extract features (cached)
    - run Tables I and II

Usage: python main.py [vistex brodatz usptex]
"""

import sys


def main(datasets: list[str]) -> None:
    raise NotImplementedError


if __name__ == "__main__":
    # use all sets or from args
    main(sys.argv[1:] or ["vistex", "brodatz", "usptex"])
