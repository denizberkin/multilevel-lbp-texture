"""Download Brodatz: (~36 MB) into data/raw/brodatz/.

Source: https://www.ux.uis.no/~tranden/brodatz.html
40 classes x 10 crops from paper are built in data.py.

Use by: python scripts/download_brodatz.py
"""

import re

from _download import RAW, download_many, fetch

INDEX = "https://www.ux.uis.no/~tranden/brodatz.html"
BASE = "https://www.ux.uis.no/~tranden/"


# need to do download_many here, dataset is not available as plain zipped.
def main() -> None:
    html = fetch(INDEX).decode("latin-1")
    names = sorted(set(re.findall(r'href="(brodatz/D\d+\.gif)"', html)),
                   key=lambda n: int(re.search(r"D(\d+)", n).group(1)))
    download_many(BASE, names, RAW / "brodatz")


if __name__ == "__main__":
    main()
