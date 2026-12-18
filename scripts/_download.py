"""
Shared helper functions for the download_*.py scripts. 
Raw files go to data/raw/<dataset>/.
"""

import time
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
USER_AGENT = "Mozilla/5.0 (texture-dataset-downloader)"


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def download(url: str, dest: Path) -> None:
    """Download url to dest; skips files that already exist."""
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(fetch(url))
    tmp.rename(dest)


def download_many(base: str, names: list[str], out: Path) -> None:
    for i, name in enumerate(names, 1):
        print(f"\r  [{i}/{len(names)}] {name}" + " " * 10, end="", flush=True)
        download(base + name, out / Path(name).name)
        time.sleep(0.1)  # be gentle with old academic servers
    print(f"\r  {len(names)} files in {out}" + " " * 20)
