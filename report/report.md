# Seam Carving for Content-Aware Image Resizing: A NumPy Implementation

**Course:** INF605 Fundamentals of Image Processing\
**Lecturer:** Dr. Batuhan Hangün\
**Institution:** Turkish-German University, Fall 2026\
**Team:**

- Leman Ahsen Ayvaz, 220503080
- Ahmet Emre Filiz, 220503022
- Berkay Aysel, 210503021
- Alpar Mirza Özkan, 230503069
- Furkan Nas, 220503075

**Repository:** <https://github.com/aemref/Seam-carving-Avidan-Shamir-2007->

## 1. Introduction

Images are often displayed at a different aspect ratio from the one they were taken in. The two standard ways to change the size of an image both ignore what the image shows. **Scaling** resamples every pixel by the same factor, so when the aspect ratio changes, people get thinner, circles become ellipses and buildings lean. **Cropping** keeps the content undistorted but throws away whatever lies outside the window, which is a poor trade when the important content is spread across the frame.

Avidan and Shamir [1] proposed a third option, *seam carving*. A vertical seam is a connected path of pixels from the top row to the bottom row with exactly one pixel per row, where the column changes by at most one between consecutive rows. Removing a vertical seam makes the image one pixel narrower; because the removed pixel can sit in a different column in every row, the seam can bend around important objects and pass through uniform areas such as sky, water or grass. Each pixel is given an *energy* that measures how much it differs from its neighbours, and the seam with the lowest total energy is found with dynamic programming. Repeating "compute energy, find seam, remove seam" k times shrinks the width by k pixels; horizontal seams do the same for the height.

The same mechanism gives several other operations. Duplicating the k lowest-energy seams enlarges an image. Lowering the energy under a user-drawn mask forces seams through an object until it disappears, and raising it under a second mask protects regions such as faces.

In this project we implemented the method from scratch in NumPy, for the course INF605 *Fundamentals of Image Processing*. Our implementation covers:

- the energy map, computed with our own correlation function and five derivative operators;
- the minimum seam with dynamic programming, vertical and horizontal;
- shrinking by seam removal and enlarging by seam insertion;
- object removal and protection with masks;
- comparisons with scaling (`cv2.resize`) and cropping on our own photographs.

OpenCV is used only for general tools: file input and output, colour conversion, resizing (the scaling baseline, content amplification and preparing the photos), dilating masks, and as a reference in our tests. The walkthrough notebook `seam_carving.ipynb` runs every step of the method and the main experiments (Section 4.3), and Appendix B discloses our use of AI tools.

## 2. Method

### 2.1 Energy map

The energy map decides which pixels are cheap to remove. The paper's basic energy is the sum of the absolute partial derivatives of the image I [1, Eq. 1]:

$$e_1(I) = \left|\frac{\partial I}{\partial x}\right| + \left|\frac{\partial I}{\partial y}\right|$$

A pixel in a uniform region has near-zero derivatives and low energy, so removing it changes little. Edges and texture have high energy and are avoided by the seams. Following our row/column indexing we write the derivatives as `d_rows` and `d_cols`, so e = |d_rows| + |d_cols|; the `l2` option uses sqrt(d_rows² + d_cols²) instead.

**Derivative operators.** `compute_energy` supports five operators:

- *forward difference*: d_cols[r, c] = f[r, c+1] − f[r, c], and the same along rows (zero in the last column and row);
- *Roberts*: the two diagonal differences of a 2 × 2 neighbourhood;
- *Sobel* (the default): 3 × 3 kernels that differentiate in one direction and smooth in the other;
- *Scharr*: the same layout as Sobel with weights 3, 10, 3, giving a more isotropic response;
- *Laplacian*: |∇²f|, a second derivative, as a counter-example; it is zero on linear ramps and responds to both sides of an edge.

Every first-derivative kernel sums to zero, which is why a flat region has exactly zero energy.

**Our own filtering.** The derivatives are computed with our `correlate2d` function, not with `cv2.Sobel` or `cv2.filter2D`. The image is padded with `np.pad`; for each kernel element, the padded image shifted by that element's offset is multiplied by its weight and added to the output. The loop runs over the 9 kernel elements, never over pixels. In our tests the result equals `cv2.filter2D` to within 1e-9 for all three border types, and our Sobel and Scharr energies match `cv2.Sobel` and `cv2.Scharr`.

**Implementation choices.**

- *Data type*: the image is converted to `float64` first; with `uint8`, 200 − 250 wraps to 206.
- *Borders*: reflect padding (`BORDER_REFLECT_101`). Zero padding creates an artificial edge around the frame, and seams would avoid the outer columns for no reason.
- *Colour*: `gray` converts BGR to grey (0.114 B + 0.587 G + 0.299 R); `sum` adds the energies of the three channels, which also catches edges between regions of equal brightness but different colour.
- *Pre-smoothing*: with `blur_sigma > 0` the image is first smoothed with a normalised Gaussian kernel of side ⌈6σ⌉ (made odd) to suppress noise.

The choice of default operator is made experimentally in Section 6.1.

### 2.2 Minimum Seam and Dynamic Programming

**Seams.** The paper indexes a vertical seam pixel as $(x(i), i)$ with $x$ the column. We index an $H \times W$ image as $(r, c)$, row first, and write $s(r)$ for the column a vertical seam takes in row $r$ (`seam[r]` in the code). A vertical seam has one pixel per row and moves at most one column between rows (paper, Eq. 2); a horizontal seam exchanges rows and columns (Eq. 3); the optimal seam minimises the summed energy (Eq. 4):

$$s = \{(r, s(r))\}_{r=0}^{H-1}, \qquad |s(r) - s(r-1)| \le 1,$$

$$t = \{(t(c), c)\}_{c=0}^{W-1}, \qquad |t(c) - t(c-1)| \le 1,$$

$$E(s) = \sum_{r=0}^{H-1} e\big(r, s(r)\big), \qquad s^* = \arg\min_s E(s).$$

**Seams as 8-connected paths.** In Week 3 (slides 38–40), $N_8(p)$ is the set of all eight neighbours of $p$, and $q$ is 8-adjacent to $p$ if $q \in N_8(p)$. Consecutive seam pixels differ by one row and at most one column, so each is 8-adjacent to the next: a seam is an 8-connected path from top to bottom, as the paper states, using only the three lower neighbours. With 4-adjacency instead, a seam could only be a straight column.

**Dynamic programming.** Let $M(r, c)$ be the cost of the cheapest seam from row 0 to pixel $(r, c)$:

$$M(0, c) = e(0, c), \qquad M(r, c) = e(r, c) + \min\big(M(r-1, c-1),\ M(r-1, c),\ M(r-1, c+1)\big),$$

where neighbours outside the image count as $+\infty$. Every seam reaching $(r, c)$ passes through one of the three pixels above, and its upper part must itself be cheapest; hence the recurrence is exact. It also holds for negative energies (mask weights, Section 2.5). We store the offset $b(r, c) \in \{-1, 0, +1\}$ of the chosen predecessor (`back` in the code) and backtrack from the bottom row (paper, Section 3):

$$s(H-1) = \arg\min_c M(H-1, c), \qquad s(r-1) = s(r) + b\big(r, s(r)\big).$$

Both $\arg\min$ steps break ties towards the leftmost column.

**Complexity.** Each entry of $M$ needs one addition and a three-way minimum, so one seam costs $O(H \cdot W)$ time and memory; the paper likewise calls seam carving linear in the number of pixels (Section 5). Exhaustive search would test up to $W \cdot 3^{H-1}$ seams.

**Why a greedy choice fails.** A greedy rule starts at the cheapest pixel of row 0 and, in each later row, steps to the cheapest 8-adjacent pixel in the next row. On the map below it picks columns $(0, 0, 1)$ with cost 13; run upwards from the bottom row, it picks $(2, 3, 2)$ with cost 8. Dynamic programming finds $(1, 2, 2)$ with cost 7. Enumerating all 26 valid seams shows that 7 is the unique minimum, and no choice made by either greedy rule or by dynamic programming involves a tie. Greedy commits to a cheap start without looking ahead; dynamic programming keeps the best partial seam for every column until the last row.

**Table 1.** Energy $e$ of the counterexample. Italic: top-down greedy seam, $1+4+8=13$. Bold: optimal seam, $4+2+1=7$.

|         | $c=0$ | $c=1$ | $c=2$ | $c=3$ |
|---------|-------|-------|-------|-------|
| $r=0$   | *1*   | **4** | 6     | 8     |
| $r=1$   | *4*   | 9     | **2** | 1     |
| $r=2$   | 9     | *8*   | **1** | 6     |

**Table 2.** Cumulative cost $M$ of the same map.

|         | $c=0$ | $c=1$ | $c=2$ | $c=3$ |
|---------|-------|-------|-------|-------|
| $r=0$   | 1     | 4     | 6     | 8     |
| $r=1$   | 5     | 10    | 6     | 7     |
| $r=2$   | 14    | 13    | 7     | 12    |

### 2.3 Shrinking

To reduce the width of an image by k pixels, we remove k vertical seams one after another
(paper Section 4.1). Each step computes the energy map of the current image, finds the
minimum-cost vertical seam with dynamic programming and removes it. Removal builds a boolean
(H, W) mask that is False exactly at (r, seam[r]) in every row r, selects the remaining
pixels and reshapes them to (H, W-1). The same function cuts
side arrays, such as a protection mask, that must stay aligned with the image.

The energy is recomputed after every removal. Removing a seam makes pixels that were two
columns apart into neighbours, so the gradients along the seam change.

Removed pixels lose their original positions, so we cut an index map together with the
image. At the start, idx[r, c] = c. Just before step t, idx[r, seam[r]] is the original
column of the pixel removed in row r. We write t at that position in an order map of the
original size and then cut idx with the same seam. After k steps the order map gives, for
every original pixel, the step that removed it or -1 if it was kept; removed = order >= 0
has exactly k True values per row. This map is used to draw all seams on the original
photo and to choose the seams duplicated when enlarging.

Height needs no separate code. The image and the side arrays are transposed (rows and
columns swapped, channels kept last), the width is shrunk, and the image, side arrays and
both maps are transposed back. The maps then have exactly k True values per column.

We compare seam carving with baselines that give the same output size:

- **Scaling** resizes the whole image with OpenCV: area interpolation when no side grows,
  bicubic otherwise.
- **Centre crop** keeps the central window of the target size.
- **Best crop** keeps the window with the highest total energy (paper Fig. 2b). Window sums
  come from an integral image, four look-ups per window.
- **Column removal** deletes the k columns with the lowest total energy and keeps the others
  in order (Fig. 2c).

For the energy-preservation measure we also delete the k lowest-energy pixels of each row
independently (Fig. 2e). By construction this keeps the highest mean energy, but the removed
pixels of neighbouring rows are not connected, so image structure breaks.

### 2.4 Enlarging by seam insertion

Avidan and Shamir enlarge an image by reversing seam removal: instead of deleting low-energy seams, new pixels are inserted along them [1, §4.3]. The obvious way to add one column is to find the optimal vertical seam and duplicate it. Repeating this step does not work: the duplicated pixels are averages of their neighbours, so they form a smooth, low-energy region and the next search picks the same seam (or its neighbour) again. The paper shows that this "repeat the best seam" approach stretches a single strip of the image (Fig. 8b). We implement this naive version only in the D4 script, to reproduce that failure.

The method of the paper finds the first k seams that would be removed when shrinking the image by k columns and duplicates all of them at once. This can be read as going back in time: the inserted pixels are those a larger image would have lost during seam removal. Our implementation reuses shrinking: `carve.shrink_width(img, k)` returns a `ShrinkResult` whose `removed` field is a boolean (H, W) map in original coordinates with exactly k `True` values per row, i.e. the k seams already mapped back through the index map. `insert_vertical_seams(img, removed)` then builds the (H, W + k) output with `np.repeat`, writing every chosen pixel twice, and replaces each copy by the mean of the chosen pixel and its right neighbour (the left neighbour in the last column). Original pixels keep their values and order; `inserted_mask` gives the positions of the new pixels, so removing them restores the input exactly. The paper describes the new pixels as averages with the left and right neighbours; we use the one-sided mean fixed in our interface, which never modifies an original pixel.

Inserting many seams in one pass approaches plain scaling, since duplicating every seam is equivalent to scaling. To stay content-aware for large enlargements (above 50%), the paper splits the process into several steps [1, §4.3]. `enlarge_width` inserts at most `floor(max_step × current width)` seams per step (default `max_step = 0.5`), never more than the current width minus one, and recomputes the seams on the enlarged image before the next step.

Content amplification [1, §4.4] keeps the image size but enlarges its content: the image is first scaled up by a factor (`cv2.resize`, bicubic), then seam carving removes columns and rows until the original size is reached (`amplify_content`).

### 2.5 Object Removal with Masks

**Mechanism.** The user paints a removal mask and, optionally, a protection mask (`tools/mask_painter.py`). The seam search is unchanged (paper, Section 4.6): before every seam, the energy is computed as usual and masked pixels are overwritten, removal pixels with $-R$ and protected pixels with $+P$; protection wins where the masks overlap. The masks are carved together with the image, so they stay aligned with it.

**Choosing the weights.** Fixed constants such as $\pm 10^6$ need not dwarf every energy map, so we derive the weights from the current one. Let $m = \max |e|$ (at least 1, so that a flat map still gets nonzero weights). A vertical seam has $H$ pixels, so the base energies along any two seams differ by at most $2Hm$. Choosing

$$R > 2Hm$$

makes a seam that crosses one more removal pixel always cheaper, even when the base energy is negative. A seam through a single protected pixel can gain at most $(H-1)(R+m)$ elsewhere, so

$$P > H(R + m)$$

makes it more expensive than any seam that avoids protection. The code uses $R = (2H+1)\,m$ and $P = H(R+m) + m$. Both are finite, as the dynamic programming of Section 2.2 requires. For horizontal seams the image is transposed, so $H$ becomes the width.

**Direction.** Vertical seams need as many seams as the mask has pixels in its most crowded row, horizontal seams as many as in its most crowded column. `direction="auto"` takes the smaller count (the paper's "smaller vertical or horizontal diameter"), vertical on a tie. Seams are then removed one by one until no removal pixel is left.

**Stopping.** Removal pixels directly above a wide protected region cannot be reached without crossing it. By the choice of $P$, the optimal seam then removes no removal pixel at all; we discard it, keep those pixels (protection wins) and report their number. As a safeguard, the loop never removes more than $W-1$ (or $H-1$) seams.

**Shadows and halos.** A painted mask often misses the shadow or the blurred edge. With `dilate` $= k$, the removal mask is first grown by $k$ pixels with `cv2.dilate` over a $(2k+1) \times (2k+1)$ square, the max filter of Week 6, slide 46.

**Restoring the size.** After $n$ seams have been removed, $n$ seams are inserted with the method of Section 2.4 to return to the original size (paper, Fig. 12). The insertion does not use the protection mask.

**What changes.** Every seam crosses the whole image, so distant pixels shift too: the result is a rearranged image, not a local inpainting (paper, Section 4.6).

## 3. Connection to the course

The project is tied to the week 5 topic *sharpening spatial filters*, through the image gradient. The paper's energy function, e1 = |∂I/∂x| + |∂I/∂y| [1, Eq. 1], is exactly the approximation of the gradient magnitude, approximated as |g_x| + |g_y| given in the lecture (week 5, slide 56). The rest of the pipeline also relies on material from weeks 2, 3 and 6. Table 3 lists each topic and where it is used in our code and experiments.

**Table 3.** Course topics and where they are used in the project (slide numbers refer to the INF605 lecture notes [2]).

| Course topic | Week, slides | Where it is used in the project |
|---|---|---|
| Gradient and its magnitude, sum-of-absolute-values approximation | W5, 56 | Definition of the energy e1 (`energy.compute_energy`, `norm="l1"`); the `l2` option is the exact magnitude |
| Roberts and Sobel operators | W5, 57–59 | `method="roberts"` and `"sobel"`; `cv2.Sobel` is the reference in our tests |
| First and second derivatives | W5, 43–46 | `method="forward"` (forward difference); the derivative is 0 in flat regions, so seams pass there |
| Laplacian | W5, 47–51 | `method="laplacian"`, used in D1 as a counter-example of a second-derivative energy |
| Mechanics of linear filtering, correlation and convolution | W5, 5–14 | Our own `filters.correlate2d`; tested with the 180° rotated impulse response (slide 14) |
| Padding types | W5, 33 | `border="reflect"` by default, so the frame does not appear as an edge |
| Gaussian smoothing | W5, 26–31 | `filters.gaussian_kernel` and `blur_sigma` (side ⌈6σ⌉, 7 × 7 for σ = 1); noise suppression in D1 and D8 |
| Derivative kernels sum to zero | W5, 57 and 62 | Why a flat region has exactly zero energy; checked in `test_filters.py` |
| Coordinate convention, `img[r, c]` | W3, 13–14 | Row-then-column indexing everywhere; `d_rows` / `d_cols` instead of x / y |
| Interpolation: nearest neighbour, bilinear, bicubic | W3, 30–36 | The scaling baseline (`cv2.resize` with `INTER_AREA` / `INTER_CUBIC`); masks are resized with nearest neighbour |
| Neighbourhood, adjacency, paths | W3, 38–40 | A seam is an 8-connected path: \|seam[r] − seam[r−1]\| ≤ 1 |
| Contrast stretching, log transform | W6, 8 and 13–14 | Displaying energy and cumulative cost maps (`viz.energy_to_image`, min-max and optional log) |
| Noise models and adding noise | W6, 33–37 | D8: Gaussian (σ = 15) and salt-and-pepper (5 %) noise on a photo |
| Mean, median, max / min filters | W6, 41–46 | D8: Gaussian and median pre-filters before the energy, both our own NumPy code; `cv2.dilate` (max filter) to widen removal masks |
| Perception is misleading, a numerical measure is needed | W2, 15 | Evaluation pairs side-by-side figures with numbers: mean energy of the kept pixels, seam overlap, run time |

Three of these links are central to our part of the work.

**The energy is a gradient.** Our default energy correlates the grey image with the two Sobel kernels of slide 57 and adds the absolute responses, as in the approximation of slide 56. We implemented the correlation ourselves as the "sum of products" of slides 5–12, and verified it against `cv2.filter2D`.

**Flat means cheap.** Because every first-derivative kernel sums to zero (slides 57 and 62), a region of constant intensity has zero energy, and the dynamic programming step sends the seams through it. This is the reason seam carving works well on sky, water and grass, and badly on dense texture where no flat region exists.

**Noise and smoothing.** A derivative amplifies noise. Experiment D8 adds the noise models of week 6 to a photo and compares the seams with and without a Gaussian or median pre-filter, which connects the smoothing filters of weeks 5 and 6 to the quality of the result.

## 4. Implementation and Runtime

### 4.1 Architecture

**Modules.** The package `seamcarving` has one module per step of the method and one owner per module. The dependency chain follows the algorithm: `filters` → `energy` (map $e$) → `seam` (map $M$, minimum seam) → `carve` (seam removal) → `enlarge` (seam insertion) and `object_removal` → `resize` → `cli`. `baselines` and `viz` sit beside the chain; each experiment is a script in `experiments/`. All signatures were fixed before any module was written, so the five members worked in parallel.

**Energy as a parameter.** The shrinking loop in `carve` repeats `energy_fn(img, carry)` → `seam_fn(energy)` → remove the seam. Both functions are parameters (defaults: `compute_energy`, `find_vertical_seam`), so `carve` knows nothing about operators or masks. Experiment D1 swaps the operator; object removal wraps the base energy so that masked pixels receive large negative or positive weights; `resize` does the same with a protection mask when shrinking. `carry` is a tuple of side arrays, such as these masks, cut with the same seam as the image; `energy_fn` receives them in their current state, so a mask stays aligned with the image.

**Horizontal seams.** `shrink_height` swaps the first two axes of the image and of every carried array, calls `shrink_width`, and swaps the results back. A horizontal seam is thus a vertical seam of the transpose, and `seam` implements vertical seams only.

**Vectorisation.** `cumulative_map` loops in Python over rows only. For row $r$, row $r-1$ of $M$ is copied into a buffer of length $W + 2$ with $+\infty$ at both ends. Three shifted views of it (left, middle and right parent) are stacked into a $3 \times W$ array, and one `argmin` along the first axis gives every column's best parent at once; since `argmin` returns the first minimum, ties go left. $M(r, \cdot)$ is the energy plus the chosen values, and the offset `best - 1` is stored as `int8` in `back`. Backtracking loops over the $H$ rows.

**NumPy-only core.** Filtering, energy (including the colour-to-grey conversion), dynamic programming, seam removal and seam insertion use only NumPy, and so does the 3 × 3 median pre-filter of experiment D8. OpenCV appears around this core: image file encoding and decoding, `cv2.resize` for the scaling baseline, for the upscaling step of content amplification and for preparing the photos, `cv2.dilate` to widen removal masks, and `cv2.Sobel`, `cv2.Scharr`, `cv2.Laplacian`, `cv2.filter2D` and `cv2.medianBlur` as references in the unit tests.

### 4.2 Runtime (D6)

We timed our implementation on one dataset photo (`insan_01_emre.jpg`, 600 rows by 800 columns; sizes below are height $\times$ width), resized with `cv2.resize` to a long side of 300, 600, 800 and 1200 pixels, on an Apple M4 with Python 3.14.7 and NumPy 2.5.5. All times are medians; the energy is Sobel on the grey image.

One seam takes 3.1 ms at $225 \times 300$, 11.7 ms at $450 \times 600$, 20.9 ms at $600 \times 800$ and 46.6 ms at $900 \times 1200$. At the 800-pixel working size the DP takes 40 % of this, seam removal 39 % and the energy 21 %. A least-squares line through the four sizes has a slope of 43.0 ns per pixel and $R^2 = 1.000$ after rounding, in line with the paper's statement that seam carving is linear in the number of pixels (Section 5).

Reducing the width by 25 % takes 0.21 s, 1.58 s, 3.69 s and 12.27 s for 75, 150, 200 and 300 seams. This total is not linear in $H \times W$, because the number of seams also grows with the width; against the pixels actually processed it is linear again: 43.2 ns per pixel, $R^2 = 1.000$.

The same DP written as two nested Python loops takes 23.8 ms at $225 \times 300$ and 179.1 ms at $600 \times 800$; the vectorised version takes 1.55 ms and 8.42 ms, a factor of 15 and 21. Both give identical $M$ and `back`.

The paper reports about 2.2 s for retargeting a $400 \times 500$ image to $100 \times 100$. Our code needs 2.76 s for 400 rows by 500 columns and 2.53 s for 500 by 400; the paper does not say which side is the height. The times are not directly comparable: the implementations differ and the paper does not state its hardware.

![Figure 1. Runtime of our implementation (D6). (a) Time per seam by step against $H \times W$, with a linear fit. (b) Total time to reduce the width by 25 %, against the pixels processed, with a linear fit. (c) DP alone: nested Python loops against the vectorised cumulative map.](../results/figures/d6_runtime.png)

### 4.3 Notebook and reproduction

The notebook `seam_carving.ipynb` in the repository root walks through the method in the order of this report: the energy map (our correlation and its check against `cv2.Sobel`), the minimum seam with dynamic programming, shrinking, enlarging, object removal and protection, the reproduction of the paper's Figs. 2, 3 and 8, the experiments D1, D8, D6 and D7 on our own photos, and the comparison with `cv2.resize`. Each step has a short Markdown explanation, and the notebook runs from top to bottom without errors. To keep it to about two minutes it works on the photos at a width of 400 pixels, so its numbers differ slightly from the 800-pixel results in this report (for D1: Sobel and Scharr +16.5 %, Laplacian +9.9 %; for D8 with salt-and-pepper noise: overlap 0.23 without and 0.51 with the median filter); the order of the methods is the same.

To reproduce everything: `pip install -r requirements.txt && pip install -e .`, then `pytest -q` for the unit tests, `jupyter notebook seam_carving.ipynb` for the walkthrough, and `python -m experiments.run_all` to regenerate every figure and table in `results/`. The 20 test photos and their masks are in `data/images/` and `data/masks/`.

## 5. Dataset

All 20 images are photographs taken by the five team members. No image was downloaded from the internet or generated; unit tests use small synthetic arrays and do not depend on these photos.

### 5.1 Categories

The categories cover both cases where seam carving should work well and cases where the paper reports failures [1, §6].

**Table 4.** Image categories.

| Category (file prefix) | Content | Why it is in the dataset | Used in |
|---|---|---|---|
| `manzara` (landscape) | Large empty area: sky, sea, grass | Best case: many low-energy seams | D1, D2, D3, D4, D8 |
| `nesne` (object) | One object, at most 15% of the frame width | Object removal with a remove mask | D5 |
| `insan` (people) | At least one person | Faces distort; protect-mask demonstration | D1, D2, D7 |
| `mimari` (architecture) | Straight lines: buildings, fences | Straight lines break when seams cross them | D1, D2, D3, D4, D7 |
| `yogun` (dense) | No empty area | Known failure case | D7 |

D6 (run time) uses one photo of any category.

### 5.2 Counts

**Table 5.** Number of photos per person and category.

| Person | manzara | nesne | insan | mimari | yogun | Total |
|---|---|---|---|---|---|---|
| Emre | 1 | 1 | 1 | – | 1 | 4 |
| Ahsen | 1 | 1 | 1 | 1 | – | 4 |
| Mirza | 1 | 1 | 1 | 1 | – | 4 |
| Furkan | 1 | 1 | – | 1 | 1 | 4 |
| Berkay | 1 | 1 | 1 | 1 | – | 4 |
| **Total** | 5 | 5 | 4 | 4 | 2 | 20 |

![Figure 2. All 20 photos with their file names](../results/figures/dataset_overview.png)

Fifteen photos are 800×600 landscape frames; four are portrait (600×800 three times, 450×800 once) and one is 800×557.

### 5.3 Preparation and naming

Raw files are never committed (`data/raw/<person>/<category>/` is git-ignored). `tools/prepare_dataset.py --person <name>` reduces each file with `cv2.INTER_AREA` so that its long side is 800 pixels and writes it as JPEG (quality 92) to `data/images/<category>_<nn>_<person>.jpg`, for example `manzara_01_furkan.jpg`. It records the original and working size in `data/metadata/<person>.csv` and skips files it has already processed. The originals ranged from 900×1600 to 5120×3840. An 800-pixel long side keeps the NumPy implementation fast enough for the experiments (Section 4) while leaving enough detail to judge distortions.

### 5.4 Masks

Masks are stored as `data/masks/<image-stem>_remove.png` and `_protect.png`: white marks a pixel, and the mask has the size of the image. All five `nesne` photos have a remove mask (one also has a protect mask), and all four `insan` photos have a protect mask covering face and body: ten masks in total. Masks are painted with `tools/mask_painter.py` (left button: remove, right button: protect); the remove mask of `nesne_01_furkan` was instead derived from the object's colour and checked by eye on an overlay.

### 5.5 Privacy

The repository is public, so recognisable people may appear only with their consent (team rule). Re-encoding with OpenCV drops all EXIF metadata, including GPS location; a check of all 20 stored images found no EXIF data. Full-resolution originals are never committed.

## 6. Results

### 6.1 Energy operators and noise (D1, D8)

#### D1: which derivative operator?

We reduced the width of three photos (`manzara`, `mimari`, `insan`) by 25 % with each operator and with three Sobel variants: per-channel sum, Gaussian pre-blur (σ = 1.5) and L2 norm. The measure is the mean original Sobel energy of the kept pixels [1, §3.1]; the higher it is above the image mean, the more content survived (`results/tables/d1_energy.csv`).

Sobel and Scharr keep the most energy on all three photos (+15.8 % to +17.7 % over the image mean), forward difference and Roberts follow (+11.2 % to +15.0 %), and the Laplacian keeps the least (+5.8 % to +10.7 %). The per-channel sum and the L2 norm change Sobel's result by at most 0.3 percentage points; the pre-blur lowers it to +10.4 % to +13.7 %. The measure uses Sobel energy and so favours Sobel and Scharr, but the gap to the Laplacian is too large to depend on that.

Visually the five results are close (Figure 3), including their failures. Every operator bends the facade's straight right edge in `mimari`. In `insan` every operator makes the person narrower: her plain white shirt has less energy than the textured stone wall, so seams cut through her arms and body. Energy alone cannot tell that a person matters; this is what the protection mask is for (Sections 2.5 and 7). On an AMD Ryzen 5 5600H (Windows, NumPy 2.5.5) one Sobel energy map of a 600 × 800 photo took 24–43 ms, the per-channel sum 65–84 ms and the pre-blur 77–119 ms; Section 4.2 used an Apple M4, so only the ratios compare.

We keep **Sobel, grey, L1, no blur** as the default: it is tied for the best score with Scharr, it is the operator from the lecture, and the variants cost two to four times more time without a better result.

![Figure 3. Width −25 % on `mimari_01_ahsen` with each operator](../results/figures/d1_carved_mimari_01_ahsen.png)

#### D8: noise and pre-filters

We added Gaussian noise (σ = 15) and salt-and-pepper noise (5 % of the pixels) to `manzara_01_ahsen`, removed 160 seams (−20 %) from the noisy image and compared the removed pixels with those of the clean image (intersection over union, `results/tables/d8_noise.csv`). The pre-filters are applied only to the energy; the carved image stays noisy.

Noise changes the seams a lot: the overlap with the clean seams drops to 0.25 (Gaussian) and 0.23 (salt-and-pepper). With salt-and-pepper noise every noise pixel becomes a high-energy dot, and the seams spread evenly over the sky instead of using the smooth regions (Figure 4). A 3 × 3 median filter (our own NumPy code, pixel for pixel equal to `cv2.medianBlur` in our tests) removes the dots almost completely and doubles the overlap to 0.50; Gaussian pre-blur does not help here (0.20). For Gaussian noise the order is reversed but the effect is small: pre-blur gives 0.29 and the median filter 0.26. This matches the lecture: the median filter suits impulse noise and averaging suits Gaussian noise. Even the best case stays far from 1, because in a flat sky many different seams are almost equally cheap and the noise decides between them.

![Figure 4. Salt-and-pepper noise: energy maps (top) and removed seams (bottom) for clean, noisy, noisy + Gaussian pre-blur and noisy + median](../results/figures/d8_noise_saltpepper.png)

### 6.2 Results: Shrinking

#### D2: Seam carving against scaling and cropping

We reduced the width of all 13 `manzara`, `insan` and `mimari` photos by 10, 25 and 50 % with seam carving, scaling, centre crop and best crop, and the height of one landscape (`manzara_01_ahsen`) by 25 %. We judged the results by eye; this comparison has no numerical quality measure.

At −10 % all four methods look acceptable; the differences grow with the reduction. Seam carving is clearly best on the landscapes. In `manzara_01_mirza` at −50 % it keeps every windmill and house at its original proportions and removes sky, clouds and water; scaling halves the windmills, and both crops cut off part of the row. The harbour (`manzara_01_emre`), the mooring posts (`manzara_01_furkan`) and the height reduction behave the same way: the seams run through sky, water and lawn.

Seam carving fails on people. In `insan_01_emre` the smooth skin of the face has less energy than the textured city behind it, so many seams cross the face. It is already narrowed at −25 % and badly distorted at −50 %. All four `insan` photos show this to some degree, and here the crops are better because they keep the person intact. This is the case the paper handles with a protection mask (Section 2.5).

Architecture lies in between. Up to −25 % the buildings stay recognisable, but at −50 % straight lines break: the library facade in `mimari_01_ahsen` bends and the edge of the monument in `mimari_01_furkan` becomes jagged. Scaling keeps the lines straight but makes every shape thinner.

On an Intel Core Ultra 7 256V laptop the median time per seam was 86–111 ms, depending on the reduction, so −50 % took 25–46 s per photo. This is four to five times the D6 time, which was measured on a different machine.

![Figure 5. Width −50 % on a landscape: original, seam carving, scaling, centre crop, best crop (D2)](../results/figures/d2_shrink_manzara_01_mirza_50.png)

![Figure 6. Width −50 % on a portrait: the face is distorted by seam carving (D2)](../results/figures/d2_shrink_insan_01_emre_50.png)

![Figure 7. The 200 seams removed at −25 %, drawn on the original: many cross the low-energy face (D2)](../results/figures/d2_seams_insan_01_emre.png)

#### D3: Energy preservation

Following paper Section 3.1, we measure the mean of the original energy map over the pixels that remain. We use the first `manzara` and the first `mimari` photo (`manzara_01_ahsen`, `mimari_01_ahsen`) and remove 0–50 % of the width in 5 % steps. The energy is not recomputed after removal, so random removal leaves the mean unchanged on average. A higher value means that more high-energy content survived.

On both photos and at every step the order matches paper Fig. 3: per-row pixel removal > seam carving > column removal > best crop. At −50 % the mean rises by 71 / 68 % for pixel removal, 42 / 41 % for seam carving, 16 / 15 % for column removal and 12 / 6 % for best crop (`manzara` / `mimari`). Pixel removal is highest by construction, because each row loses its own lowest-energy pixels. The −30 % images show the price: neighbouring rows lose different pixels and the facade dissolves into horizontal smears. Seam carving keeps the second-highest energy while each seam removes one connected path, so the image stays coherent. On `mimari_01_ahsen` the best crop first falls below the original mean (−2.2 % at 15 %): the energy is spread over the whole width, so every window loses high-energy edges at its sides.

The measure counts kept energy, not visual quality. The faces in D2 show that seam carving can keep much energy and still distort a shape.

![Figure 8. Mean original energy of the kept pixels against the removed width, four strategies (D3)](../results/figures/d3_energy_preservation_mimari_01_ahsen.png)

![Figure 9. Width −30 %: best crop, column removal, seam carving and per-row pixel removal (D3, cf. paper Fig. 2)](../results/figures/d3_strategies_mimari_01_ahsen.png)

### 6.3 Enlarging (D4)

**Question.** Why does enlarging need the k-seam method, and how does it compare to scaling? The experiment reproduces Fig. 8 of the paper on `manzara_01_furkan` and `mimari_01_furkan` (both 800×600). Each photo is widened by 50% with the naive method (find the best seam, duplicate it, repeat), with `enlarge_width` (k-seam, one step) and with bicubic scaling.

![Figure 10. Original, naive repeated best seam +50%, k-seam +50%, scaling +50%](../results/figures/d4_enlarge_manzara_01_furkan.png)

**Naive vs. k-seam.** The naive method fails exactly as the paper predicts: it inserts the same low-energy path again and again, so all 400 new columns form one wide band of smeared pixels across the buildings and the water. The k-seam result has no such band; the 400 seams are spread over the whole frame. The wooden poles are widened too, the left group somewhat less than by scaling (89 → 111 px with k-seam, 133 px with scaling, measured on one row).

![Figure 11. Chosen seams (red), inserted pixels of the k-seam and naive runs (green)](../results/figures/d4_seams_manzara_01_furkan.png)

**Where it fails.** On `mimari_01_furkan` the k-seam result bends the monument's straight diagonal edge into a curve, because many seams cross the monument; scaling keeps the line straight. Widening by 75% in one step (`max_step = 1.0`) and in two steps (`max_step = 0.5`) gave visually similar results on both photos; in both cases the diagonal edge was bent. `amplify_content` (scale 1.3) enlarged the monument, but cut its top wedge and left the diagonal edge jagged (`d4_amplify_mimari_01_furkan.png`).

![Figure 12. +75%: one step, two steps, scaling](../results/figures/d4_staged_mimari_01_furkan.png)

**Run time** (`results/tables/d4_enlarge.csv`; cloud VM, Intel Xeon 2.1 GHz, NumPy 2.5.3):

**Table 6.** Run times of the D4 enlarging methods.

| Method | manzara (s) | mimari (s) |
|---|---|---|
| Naive +50% | 18.6 | 18.3 |
| k-seam +50% | 10.4 | 10.3 |
| k-seam +75%, one step | 13.9 | 13.4 |
| k-seam +75%, two steps | 19.6 | 19.4 |
| `amplify_content` 1.3 | 19.3 | 19.7 |
| Scaling | < 0.01 | < 0.01 |

### 6.4 Object Removal (D5)

We removed the painted object from all five `nesne` scenes, one per team member, with the default Sobel energy (`python -m experiments.d5_object_removal`). Only `nesne_01_berkay` has a protection mask, painted on the fountain next to the obelisk.

**Table 7.** D5 removal runs (`results/tables/d5_object_removal.csv`); one measurement each, on 800-pixel photos.

| Scene | Mask area | Direction | Seams | Removal time | With size restored |
|---|---|---|---|---|---|
| ahsen | 5.53 % | vertical | 95 | 1.40 s | 2.50 s |
| berkay | 0.45 % | vertical | 61 | 1.24 s | 2.26 s |
| emre | 1.29 % | vertical | 94 | 1.88 s | 3.46 s |
| furkan | 0.63 % | horizontal | 36 | 0.87 s | 1.57 s |
| mirza | 0.16 % | horizontal | 23 | 0.55 s | 1.01 s |

**Clean results.** The statue head on gravel (emre) and the small object on the stone sarcophagus (mirza) disappear without a visible trace: the textured background absorbs the removed seams.

![Figure 13. Statue head removed from a gravel courtyard: input, mask, 94 vertical seams removed, size restored](../results/figures/d5_object_removal_nesne_01_emre.png)

**Traces.** The painted mask on the earring (ahsen) misses its dark outline, which remains as a crease on the leather; growing the mask by 5 pixels removes most of it at the cost of 114 instead of 95 seams. On the obelisk (berkay), a one- to two-pixel line of its edge outside the mask also stays. When a structure crosses the path of the seams, it is bent: the horizontal seams that remove the lighter (furkan) leave a kink in the curved table edge. Restoring the size stretches low-energy regions such as lawn and bushes.

![Figure 14. Removal mask as painted and grown by 5 pixels (ahsen)](../results/figures/d5_dilate_nesne_01_ahsen.png)

**Protection.** The fountain survives with and without its mask (61 and 63 seams). The mask did matter for termination: 13 base pixels next to the pool rim cannot be reached without crossing it. Before the stopping rule of Section 2.5, the loop carved 708 seams there and finally cut 278 protected pixels.

![Figure 15. Removal without and with the protection mask on the fountain](../results/figures/d5_protect_nesne_01_berkay.png)

## 7. Limitations (D7)

**Question.** Where does seam carving fail, and what does a protect mask fix? Avidan and Shamir name two limits [1, §6]: content too dense to leave low-energy paths, and a layout that does not let seams go around important parts. All ten `insan`, `mimari` and `yogun` photos were narrowed by 30% with seam carving and with scaling; the four `insan` photos were also carved with their protect mask (`apply_mask_weights`). Numbers come from `results/tables/d7_limits.csv`.

### 7.1 Layout: people and straight lines

![Figure 16. Original, seam carving, scaling and seam carving with protect mask, −30%](../results/figures/d7_limits_insan_01_emre.png)

Without a mask, the seams of every `insan` photo run through the person: they removed 30.4% (ahsen), 42.1% (berkay), 51.6% (emre) and 35.3% (mirza) of the pixels inside the protect mask, and in three of the four photos the face became visibly narrow (clearly for emre and berkay); in `insan_01_mirza` the seams went mostly through the body. In `mimari_01_furkan` many seams cross the monument, and its straight diagonal edge became stepped; in `mimari_01_ahsen` the library facade became noticeably narrower.

![Figure 17. Removed seams without and with the protect mask](../results/figures/d7_seams_insan_01_emre.png)

### 7.2 What the protect mask fixes, and what it does not

With the mask, no protected pixel was removed in any of the four photos, and people keep their proportions. The cost moves elsewhere: all seams must pass through the background, so in `insan_01_emre` the city behind the person is squeezed and the tall building at the right edge becomes thin and bent. A mask protects only what was painted; nothing protects straight lines in the `mimari` photos.

### 7.3 Dense content (`yogun`)

![Figure 18. Original, seam carving −30%, scaling −30%](../results/figures/d7_limits_yogun_01_furkan.png)

At −30%, our two `yogun` photos did not fail as clearly as expected: seams passed through the side windows and decorated side panels, and the results look close to scaling. With only two dense photos and a single reduction, this does not show where the method starts to break on dense content.

## 8. Conclusion

We implemented seam carving [1] from scratch in NumPy: an energy map built on our own correlation, the minimum seam with dynamic programming, shrinking, enlarging by seam insertion, and object removal and protection with masks. One convention, `energy_fn(img, carry)`, lets the energy operator and the masks change without touching the carving loop.

**What worked.** Vectorised dynamic programming makes the method practical: one seam takes 20.9 ms at 600 × 800, and the time grows linearly with the number of pixels, as the paper states (Section 4.2 of this report). Sobel, the lecture's gradient, kept as much content as any operator; a median pre-filter doubled the agreement with the clean seams under salt-and-pepper noise (Section 6.1). Shrinking clearly beat scaling and cropping on landscapes, and k-seam enlarging avoided the smeared band of the repeated seam (Sections 6.2, 6.3). Object removal cleared four of five objects in under two seconds each, invisibly on gravel and stone; the fifth kept 13 pixels that no seam could reach without crossing the protected fountain (Section 6.4).

**What did not work.** Seam carving has no notion of structure or meaning. Smooth faces have less energy than textured backgrounds, so people need a protection mask, which then moves the distortion into the background (Section 7). A seam that crosses a straight or curved edge bends it. A mask must cover the whole object, outline included; dilating it helps but costs more seams. Restoring the size after removal stretches the lowest-energy regions.

**Future work.** Forward energy [4], which measures the energy a seam inserts, targets these bent edges. The paper's optimal order of horizontal and vertical seams (its Section 4.2) and multi-size images for real-time resizing (its Section 5) remain open. The mask painter could show which removal pixels the protection mask blocks before carving.

## References

[1] S. Avidan and A. Shamir, "Seam carving for content-aware image resizing," *ACM Trans. Graph.*, vol. 26, no. 3, Art. no. 10, 2007, doi: 10.1145/1276377.1276390.

[2] B. Hangün, "INF605 Fundamentals of Image Processing," lecture slides, weeks 2, 3, 5 and 6, Turkish-German University, Fall 2026.

[3] R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. New York, NY, USA: Pearson, 2018.

[4] M. Rubinstein, A. Shamir and S. Avidan, "Improved seam carving for video retargeting," *ACM Trans. Graph.*, vol. 27, no. 3, Art. no. 16, 2008, doi: 10.1145/1360612.1360615.

## Appendix A. Contributions

**Table 8.** Contribution of each team member.

| Member | Contribution |
|---|---|
| Emre | Emre set up the repository: the package skeleton with the agreed function signatures, the shared type aliases in `types.py`, the dependency files and the CI workflow that runs `ruff` and `pytest`. He implemented `seam.py`, the dynamic-programming search for the minimum vertical seam, together with unit tests that compare its result with an exhaustive search over all seams on small random maps. He wrote the shared experiment helpers in `experiments/common.py`, the single entry point `resize.py` with its tests, and `experiments/run_all.py`, which runs all experiments in order. He wrote the runtime experiment D6 (`experiments/d6_runtime.py`), which also draws the greedy-versus-DP example figure, and the Week 14 walkthrough notebook `seam_carving.ipynb`. He wrote report sections 2.2 (minimum seam and dynamic programming) and 4 (implementation and runtime) and the slides on dynamic programming and runtime. |
| Ahsen | Ahsen implemented the filtering and energy modules (`seamcarving/filters.py`, `seamcarving/energy.py`): our own NumPy correlation with three border types, the Gaussian kernel, and the energy map with five derivative operators, grey or per-channel colour, optional pre-smoothing and L1 or L2 norm, all checked against OpenCV to 1e-9 in the unit tests. She ran experiment D1, which compares the energy operators and set Sobel as the default, and experiment D8, which measures how noise and pre-filtering change the seams. She contributed four photos with their masks, and wrote the introduction, the energy-map method section, the connection to the course and the energy results. |
| Mirza | Mirza implemented seam removal in `seamcarving/carve.py`: the shrinking loop that recomputes the energy after every seam, removes it with a boolean mask, carries side arrays such as protection masks along with the image, and keeps an index map so that every removed pixel is recorded with the step that removed it; `shrink_height` reuses the same code on the transposed image. Mirza also wrote the baselines in `seamcarving/baselines.py` (scaling, centre crop, best crop with an integral image, column removal and per-row pixel removal) and the end-to-end tests in `tests/test_integration.py`, which run the real energy, seam, shrinking and enlarging code together. Mirza contributed four photos with their masks, ran experiments D2 (seam carving against scaling and cropping) and D3 (energy preservation, paper Fig. 3), and wrote report sections 2.3 (shrinking) and 6.2 (shrinking results). |
| Furkan | Furkan implemented seam insertion and enlarging (`seamcarving/enlarge.py`): inserting a set of seams given as a boolean map, k-seam enlarging in width and height with staged steps, and content amplification, together with their unit tests. He wrote `tools/prepare_dataset.py`, which brings every photo to the 800-pixel working size, strips EXIF data, keeps the per-person metadata and draws the dataset overview, and he documented the dataset (Section 5). In experiment D4 he reproduced the paper's Fig. 8: duplicating the best seam again and again creates one smeared band, while duplicating the first k removal seams spreads the new columns over the whole frame, though it still widens objects and bends straight lines that scaling keeps straight. In D7 he showed that seams cut through people and straight lines, and that a protect mask saves the person but moves the distortion into the background. He contributed four photos (manzara, nesne, mimari, yogun) and wrote report Sections 2.4, 5, 6.3 and 7. |
| Berkay | Berkay implemented object removal with masks in `seamcarving/object_removal.py`: removal and protection weights derived from the energy map so that they always dominate it, the choice of seam direction, and the removal loop with optional mask dilation and size restoration. Berkay also wrote the shared visualisation helpers in `seamcarving/viz.py` (energy maps, seam overlays, labelled comparison grids and GIFs) used by every experiment, and the mask painter `tools/mask_painter.py` with which the team painted its removal and protection masks. Berkay contributed four photos with their masks, wrote experiment D5 on object removal and report section 2.5, replaced `cv2.medianBlur` in D8 with our own NumPy median filter and its tests, and aligned the notebook with the report. |

## Appendix B. Use of AI tools

The brief allows AI tools if their use is disclosed. All five members used **Claude Code** (Anthropic), an AI coding assistant, each in their own session on their own computer and GitHub account. No other AI tool is recorded in the repository.

**How the work was organised.** The project plan `PROJE_HARITASI.md` and one task file per member in `gorevler/` (both in the repository, in Turkish) were written as instructions for these Claude Code sessions. They fix the function signatures, the tests each module must pass, the experiments, the report sections and a list of "done" criteria, and they split the work into waves: Wave 0 the package skeleton, Wave 1 each member's modules with unit tests, Wave 2a the photos and masks, Wave 2b the experiments, figures and report sections, and Wave 3 merging. Each member opened Claude Code in their own clone and gave it the task file as the prompt. The full task files are the detailed prompts; the start prompt was the same for everyone:

> "`gorevler/<name>.md` dosyasını oku, Dalga 1'i yap" ("Read `gorevler/<name>.md` and do Wave 1"), and then the same for the next waves.

**What the AI did and what we did.** Following its task file, Claude Code wrote code, unit tests, experiment and figure scripts and first drafts of report sections, and opened a pull request after each step. The members took all photos and painted all masks themselves (the task files forbid generated or downloaded images), checked the results and figures, and committed and opened every pull request from their own GitHub account; the pull requests were reviewed and merged on GitHub. Each member remains responsible for their part and must be able to explain it.

**Table 9.** Use of AI tools by member.

| Member | Tool | Parts of the work it helped with | Prompts |
|------|-------|----------------------------------|--------------------------|
| Ahsen | Claude Code | Wave 1: `filters.py` and `energy.py` with their tests; Wave 2b: experiments D1 and D8, the energy figures and report sections 1, 2.1, 3 and 6.1; Wave 3: merging the report. Week 14: explanations of `correlate2d` and `compute_energy` for the live demo, timing the notebook cells, the speaking notes, checking the report against the project brief, and these final edits of the report (title block, library statements, Section 4.3, this appendix). | The start prompt above for `gorevler/ahsen.md`; for the demo, for example "Explain why the loop in `correlate2d` runs over the nine kernel weights and not over the pixels", "Write a three-minute speaking text for my parts of the notebook" and "Which parts of the report are missing according to the brief?" (asked in Turkish). |
| Emre | Claude Code | Wave 0: package skeleton, shared types and CI; Wave 1: `seam.py` and `experiments/common.py` with tests; Wave 2b: `resize.py`, experiment D6, report sections 2.2 and 4; Wave 3: `run_all.py`, README and release. The Week 14 notebook `seam_carving.ipynb` (its commit is co-authored by Claude). | The start prompt above for `gorevler/emre.md` ("… Dalga 0'ı yap", "do Wave 0", then the next waves). |
| Mirza | Claude Code | Wave 1: `carve.py` and `baselines.py` with tests; Wave 2b: integration tests, experiments D2 and D3, report sections 2.3 and 6.2; Wave 3: the command-line interface and quality checks. | The start prompt above for `gorevler/mirza.md`. |
| Furkan | Claude Code | Wave 1: `enlarge.py` and `tools/prepare_dataset.py` with tests; Wave 2b: experiments D4 and D7, report sections 2.4, 5, 6.3 and 7; Wave 3: checking and documenting the dataset. | The start prompt above for `gorevler/furkan.md`. |
| Berkay | Claude Code | Wave 1: mask weights, `viz.py` and `tools/mask_painter.py` with tests; Wave 2b: `remove_object`, experiment D5, report section 2.5; Wave 3: slides and demo. | The start prompt above for `gorevler/berkay.md`. |
