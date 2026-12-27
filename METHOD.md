# Method

How one image becomes a class label, step by step.

![image -> 73 LBP maps -> 219 numbers -> LDA -> prediction](figures/slides/pipeline.png)

| Step | Code |
|---|---|
| 1–3. LBP maps | [mlbp/lbp.py](mlbp/lbp.py) |
| 4. Histogram features | [mlbp/features.py](mlbp/features.py) |
| 5. LDA and leave-one-out | [mlbp/lda.py](mlbp/lda.py), [mlbp/evaluate.py](mlbp/evaluate.py) |


## 1. Local binary pattern

Each pixel is compared with its 8 neighbours. A neighbour at least as bright as the
centre gives a 1, otherwise a 0. Reading the bits clockwise from the top-left gives an
8-bit code between 0 and 255. Doing this for every pixel gives a new image of the same
size, the **LBP map**. Pixels outside the image count as 0.

![one pixel: compare with the centre, read the bits, get the code 90](figures/slides/lbp.png)


## 2. Eight starting neighbours

The code does not have to start at the top-left. Starting one neighbour later rotates
the bits, so the same pixel gets a different number. The 8 possible starts give 8
different maps of the same image.

![the 8 maps of one image, one per start](figures/slides/starts.png)


## 3. Levels

An LBP map is again an image with values 0–255, so LBP can be applied to it again.

| Level | Maps | Made from |
|---|---:|---|
| 0 | 1 | the image itself |
| 1 | 8 | 8 starts on the image |
| 2 | 64 | 8 starts on each level-1 map |

![1 image, 8 level-1 maps, 64 level-2 maps](figures/slides/levels.png)


## 4. Histogram features

Each map is reduced to its histogram $p(i)$, the share of pixels with code $i$.
Three numbers describe it:

$$\mu = \sum_i i\,p(i) \qquad \sigma^2 = \sum_i (i-\mu)^2\,p(i) \qquad c = \sum_i i^2\,p(i)$$

![a level-1 map, its histogram with the mean and spread, and its three numbers](figures/feature_example.png)

The paper's Table I uses mean and variance (2 numbers per map), and its Table II
adds contrast (3 per map). Its 7 level combinations choose which maps are used:

| id | Levels | $\mu, \sigma^2$ | $\mu, \sigma^2, c$ |
|---:|---|---:|---:|
| 1 | 0 | 2 | 3 |
| 2 | 1 | 16 | 24 |
| 3 | 0+1 | 18 | 27 |
| 4 | 2 | 128 | 192 |
| 5 | 0+2 | 130 | 195 |
| 6 | 1+2 | 144 | 216 |
| 7 | 0+1+2 | 146 | 219 |

**Why not energy or entropy?** A new start only renames the codes, so the 8
histograms of one image have the same bars in a different order. Statistics that
ignore the order, such as energy $\sum_i p(i)^2$ or entropy, are equal for all 8 maps.
Mean and variance depend on where the bars are, so they differ.

![two starts: same bars in a different order](figures/rotation.png)


## 5. LDA classifier and leave-one-out

![left: classes with one shared covariance; right: leave-one-out](figures/slides/lda.png)

Linear discriminant analysis models each class $k$ as a Gaussian with its own mean
$\boldsymbol\mu_k$ and one covariance $\Sigma$ shared by all classes. With equal class
priors, a feature vector $\mathbf{x}$ goes to the class with the largest score

$$g_k(\mathbf{x}) = \mathbf{x}^\top \Sigma^{+} \boldsymbol\mu_k - \tfrac{1}{2}\, \boldsymbol\mu_k^\top \Sigma^{+} \boldsymbol\mu_k$$

The level-2 features are linearly dependent, so $\Sigma$ has no inverse. We use the
pseudo-inverse $\Sigma^{+}$: an SVD of the centred and scaled training features,
keeping only directions with singular value above $10^{-4}$.

**Leave-one-out:** each image is classified by an LDA trained on all the other
images. Accuracy is the share of images classified correctly.


## Choices the paper leaves open

| Question | Our choice |
|---|---|
| Which 54 Vistex / 40 Brodatz classes? | random, seed 42 |
| Contrast formula? | $\sum_i i^2 p(i)$, which matches the paper's level-0 result exactly on USPTex |
| First neighbour, direction? | top-left, clockwise |
| Image borders? | zero padding |
| Train/test split? | leave-one-out, as in the author's earlier work |
