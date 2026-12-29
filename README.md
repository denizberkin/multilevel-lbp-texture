# Multi-level LBP Texture Classification

*From-scratch replication of the paper "Texture Classification Using Features from Multi-level Local Binary Patterns" (Backes, EUSIPCO 2024).*

*ITU BLG527E Machine Learning term project code, containing an implementation of multi-level LBP histogram features with LDA classification.*

Link to paper [PDF](https://eurasip.org/Proceedings/Eusipco/Eusipco2024/pdfs/0000466.pdf), [pdf in repo](paper/backes2024_multilevel_lbp.pdf). Our write-up: [method](METHOD.md), [report](report/main.tex), [slides](presentation/main.tex).


## Method

- **LBP:** 3×3 neighbourhood, neighbour ≥ centre gives 1. Starting the 8-bit code at each of the 8 neighbours gives 8 different maps.
- **Levels:** LBP of the image gives 8 level-1 maps, LBP of each of those gives 64 level-2 maps: 1 + 8 + 64 = 73 maps.
- **Features:** mean and variance of each map's histogram (146 features), plus contrast Σ i² p(i) (219 features).
- **Classifier:** LDA, evaluated with leave-one-out. Both written from scratch in NumPy.

![image -> 73 LBP maps -> 219 numbers -> LDA -> prediction](figures/slides/pipeline.png)

Step by step with figures: [METHOD.md](METHOD.md).


## Results

Accuracy (%) of the best combination (all three levels), ours vs. the paper:

| Dataset | Mean, var: ours | Paper | + contrast: ours | Paper |
|---|---:|---:|---:|---:|
| USPTex (191 classes) | 92.67 | 91.93 | **93.63** | 92.98 |
| Brodatz (40 classes) | 98.75 | 99.25 | **99.50** | 99.25 |
| Vistex (54 classes) | 93.98 | 99.19 | **95.60** | 99.54 |

![Accuracy of all 7 level combinations, mean + variance + contrast](figures/results_table2.png)

Full tables for every combination: [USPTex](results/usptex_results.md), [Brodatz](results/brodatz_subset40_results.md), [Vistex](results/vistex_subset54_results.md).

The paper does not say which 54 Vistex and 40 Brodatz classes it used, so ours are a random pick (seed 42). Over 20 other random picks, Vistex accuracy ranges from 85% to 96% and never reaches the paper's 99.54%, so the Vistex gap can come from the class choice alone:

![Accuracy over 20 random class subsets vs. the paper](figures/subsets.png)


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

## Reproduce

```bash
python main.py                          # features (cached) + LDA -> results/
python scripts/run_brodatz_vistex.py    # subset / full-set / no-overlap variants
python scripts/subset_sensitivity.py    # 20 random class subsets -> results/subset_sensitivity.csv
python scripts/plot_report_figures.py   # figures/ for the report, slides and this README
python scripts/slide_images.py         # figures/slides/ cut from presentation/main.pdf
```

Report and slides build with any LaTeX compiler, run inside `report/` or `presentation/`, e.g. `tectonic main.tex` or `pdflatex main.tex`.

## Layout

```
main.py                 pipeline: load -> LBP features -> LDA -> results
mlbp/
├── constants.py        
├── data.py             load_dataset(name)
├── datasets/           vistex.py, usptex.py, brodatz.py
├── preprocess.py       
├── lbp.py              lbp_map, multilevel_maps -> (73, H, W)
├── features.py         219 features (histogram stats)
├── cache.py            read-write-cache features
├── lda.py              
├── evaluate.py         
├── experiments.py      7 combinations x 2 feature sets
└── results.py          tables, plots -> results/
scripts/                dataset download, experiment and figure scripts
tests/                  pytest
results/                accuracy tables (.md, .csv) and plots
figures/                figures for the report, slides and README
report/                 IEEE report (LaTeX)
presentation/           slides (LaTeX beamer)
data/raw/               downloaded datasets (git-ignored)
cache/                  cached features (git-ignored)
```


## Animated slides

`presentation/manim/` has an animated version of the slides. It needs a conda env named
`manim` with `manim` and `manim-slides` installed.

First render the animations, then build the html from them:

```bash
sh presentation/manim/render.sh         # 1080p, for the recording
sh presentation/manim/render.sh l       # quick low-quality preview
sh presentation/manim/build.sh          # presentation/deck.html, all animations inside
sh presentation/manim/build.sh linked   # smaller deck.html + presentation/deck_assets/
```

Open `presentation/deck.html` in a browser: arrow keys step through the slides, `S` opens
the speaker notes. The `linked` html only works next to its `deck_assets/` folder.

## Reference

A. R. Backes, "Texture Classification Using Features from Multi-level Local Binary Patterns," in *2024 32nd European Signal Processing Conference (EUSIPCO)*, Lyon, France, 2024, pp. 466–470, doi: [10.23919/EUSIPCO63174.2024.10715084](https://doi.org/10.23919/EUSIPCO63174.2024.10715084).
