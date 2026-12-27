"""Usage: python scripts/slide_images.py -> figures/slides/*.png (needs pdftoppm)"""
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from mlbp.constants import ROOT

PDF = ROOT / "presentation" / "main.pdf"
OUT = ROOT / "figures" / "slides"
SLIDES = {4: "pipeline", 5: "lbp", 6: "starts", 7: "levels", 9: "lda"}
TOP, BOTTOM = 188, 655  # px at 200 dpi: below the slide title, above the footer
PAD = 16


def render(page: int, folder: Path) -> Image.Image:
    prefix = folder / "slide"
    subprocess.run(["pdftoppm", "-png", "-r", "200", "-f", str(page), "-l", str(page),
                    "-singlefile", str(PDF), str(prefix)], check=True)
    return Image.open(f"{prefix}.png").convert("RGB")


def crop_content(slide: Image.Image) -> Image.Image:
    body = slide.crop((0, TOP, slide.width, BOTTOM))
    ys, xs = np.nonzero(np.asarray(body.convert("L")) < 235)
    content = body.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    return ImageOps.expand(content, border=PAD, fill="white")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for page, name in SLIDES.items():
            crop_content(render(page, Path(tmp))).save(OUT / f"{name}.png")


if __name__ == "__main__":
    main()
