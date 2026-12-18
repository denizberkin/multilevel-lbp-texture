"""Download VisTex: all 167 color 512x512 .ppm images (~128 MB) into data/raw/vistex/.

Source: MIT VisTex, https://vismod.media.mit.edu/pub/VisTex/FLAT/512x512/
The paper uses 54 of them (selected in data.py).

Usage: python scripts/download_vistex.py
"""

import re

from _download import RAW, download_many, fetch

INDEX = "https://vismod.media.mit.edu/pub/VisTex/FLAT/512x512/"


def main() -> None:
    html = fetch(INDEX).decode("latin-1")
    names = sorted(set(re.findall(r'href="([^"/]+\.ppm)"', html)))
    download_many(INDEX, names, RAW / "vistex")


if __name__ == "__main__":
    main()
