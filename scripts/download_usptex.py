"""Download USPTex: (~73 MB) into data/raw/usptex/.

Source: https://aics.ifsc.usp.br/dataset/USPtex.php

Usage: python scripts/download_usptex.py
"""

import tarfile

from _download import RAW, download

URL = "https://aics.ifsc.usp.br/dataset/USPtex1.0.tar.gz"


# can just pull raw .tar.gz, easy pull.
def main() -> None:
    out = RAW / "usptex"
    archive = out / "USPtex1.0.tar.gz"
    print("downloading archive (~73 MB)")
    download(URL, archive)
    with tarfile.open(archive) as tar:
        if hasattr(tarfile, "data_filter"):  # Python >= 3.11.4 / 3.12
            tar.extractall(out, filter="data")  # blocks unsafe paths
        else:
            tar.extractall(out)
    print(f"  extracted into {out}")


if __name__ == "__main__":
    main()
