# Multi-level LBP Texture Classification

*Replication code of the paper "Texture Classification Using Features from Multi-level Local Binary Patterns" (Backes, EUSIPCO 2024), to be implemented.*

*ITU BLG527E Machine Learning term project code, containing an implementation of multi-level LBP histogram features with LDA classification.*

Link to paper [PDF](https://eurasip.org/Proceedings/Eusipco/Eusipco2024/pdfs/0000466.pdf).


## Datasets

Values are as used in the paper; "raw" is what the source provides.

| Dataset | Num classes | Num images | Image size (tiles × h × w) | Raw size | Intensity | Source |
|---|---|---|---|---|---|---|
| Vistex | 54 | 864 | 16 × 128 × 128 per class | 1 × 512 × 512 × 3 | grayscale (raw: RGB) | [Homepage](https://vismod.media.mit.edu/vismod/imagery/VisionTexture/vistex.html); used files: [FLAT/512x512](https://vismod.media.mit.edu/pub/VisTex/FLAT/512x512/) |
| USPTex | 191 | 2292 | 12 × 128 × 128 per class | 12 × 128 × 128 | grayscale (raw: RGB) | [USPTex page](https://aics.ifsc.usp.br/dataset/USPtex.php); file: [tar.gz](https://aics.ifsc.usp.br/dataset/USPtex1.0.tar.gz) |
| Brodatz | 40 (from 111) | 400 | 10 × 200 × 200 per class | 1 × ~640 × 640 | grayscale, 8-bit | No public copy of this subset. Album scans: [Brodatz page](https://www.ux.uis.no/~tranden/brodatz.html) |

Download into `data/raw/<dataset>/` (re-run to resume; existing files are skipped):

```bash
python scripts/download_vistex.py    # ~128 MB
python scripts/download_usptex.py    # ~73 MB
python scripts/download_brodatz.py   # ~36 MB
```


## Setup

```bash
pip install -e ".[dev]"   # installs mlbp package (editable) + test tools
pytest                    # run tests
```

## Layout

- `mlbp/`: library code (data loading, LBP, features, LDA, evaluation, experiments)
- `main.py`: entry point, runs the full pipeline (`python main.py [vistex brodatz usptex]`)
- `scripts/`: dataset download scripts
- `tests/`: unit tests



## Reference

A. R. Backes, "Texture Classification Using Features from Multi-level Local Binary Patterns," in *2024 32nd European Signal Processing Conference (EUSIPCO)*, Lyon, France, 2024, pp. 466–470, doi: [10.23919/EUSIPCO63174.2024.10715084](https://doi.org/10.23919/EUSIPCO63174.2024.10715084).
