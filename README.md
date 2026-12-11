# Seam Carving (Avidan & Shamir, 2007)

[![CI](https://github.com/aemref/Seam-carving-Avidan-Shamir-2007-/actions/workflows/ci.yml/badge.svg)](https://github.com/aemref/Seam-carving-Avidan-Shamir-2007-/actions/workflows/ci.yml)

A from-scratch NumPy implementation of *Seam Carving for Content-Aware Image Resizing*
(S. Avidan and A. Shamir, ACM Trans. Graph. 26(3), 2007): energy map, minimum seams with dynamic programming,
shrinking, enlarging and mask-based object removal.
Final project for INF605 Fundamentals of Image Processing (Turkish-German University, Fall 2026).

![Seams removed one after another, then the narrowed image](results/figures/demo_shrink.gif)

## Setup

```
git clone https://github.com/aemref/Seam-carving-Avidan-Shamir-2007-.git
cd Seam-carving-Avidan-Shamir-2007-
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
pytest -q
```

Python 3.10 or newer. Dependencies: NumPy, OpenCV, Matplotlib, Pillow (Jupyter Notebook for the
notebook; pytest and ruff for development).

## Notebook

[`seam_carving.ipynb`](seam_carving.ipynb) is the walkthrough for the Week 14 demo: the method
step by step with our own code, the paper's Fig. 2, 3 and 8 reproduced on our photos, parameter
experiments and the comparison with `cv2.resize`. It is stored with its outputs, so it can be read
on GitHub without running it.

```
jupyter notebook seam_carving.ipynb     # then Run > Run All Cells; takes about one minute
```

## Quick start: Python

Images are NumPy arrays, `(H, W, 3)` BGR or `(H, W)` gray, `uint8`, as `cv2.imread` returns them.

```python
import cv2

from seamcarving.carve import shrink_height, shrink_width
from seamcarving.energy import compute_energy, make_energy_fn
from seamcarving.enlarge import enlarge_width
from seamcarving.seam import find_vertical_seam

img = cv2.imread("photo.jpg")                  # BGR uint8, (H, W, 3)
h, w = img.shape[:2]

energy = compute_energy(img, method="sobel")   # (H, W) float64, gradient magnitude (L1)
seam = find_vertical_seam(energy)              # (H,) int64: the seam's column in each row

res = shrink_width(img, w // 4)                # remove w // 4 vertical seams
narrow = res.image                             # (H, W - w // 4, 3)
removed = res.removed                          # bool (H, W): removed pixels, original coordinates

wider = enlarge_width(img, w // 4)             # insert w // 4 seams: (H, W + w // 4, 3)
lower = shrink_height(img, h // 5).image       # horizontal seams: (H - h // 5, W, 3)

scharr = make_energy_fn(method="scharr", blur_sigma=1.0)
narrow_scharr = shrink_width(img, w // 4, energy_fn=scharr).image

cv2.imwrite("narrow.png", narrow)
```

Any target size, and object removal with a mask (white = remove):

```python
from seamcarving.object_removal import remove_object
from seamcarving.resize import resize

out = resize(img, h - 50, w + 100)             # seams removed and/or inserted per direction

mask = cv2.imread("photo_remove.png", cv2.IMREAD_GRAYSCALE) > 127
result = remove_object(img, mask)              # removes the object, then restores the size
result.image, result.n_seams, result.direction
```

Every step takes optional `energy_fn` and `seam_fn` arguments, so other energy operators or
seam searches can be plugged in. Signatures and array shapes: [`gorevler/emre.md`](gorevler/emre.md),
section 2.5 (Turkish).

## Quick start: command line

```
python -m seamcarving resize photo.jpg out.png --width 600                 # or --dw -200; --height / --dh
python -m seamcarving resize photo.jpg out.png --dw -200 --protect photo_protect.png
python -m seamcarving remove photo.jpg photo_remove.png out.png            # --protect MASK, --no-restore
python -m seamcarving energy photo.jpg energy.png --method sobel
python -m seamcarving seams  photo.jpg seams.png --dw 100
```

- `resize` writes the resized image; an axis that is not given keeps its size. `--dw` and `--dh`
  are signed: negative shrinks, positive enlarges. `--protect` is used when shrinking only.
- `remove` writes the image without the object marked white in the mask, at the original size
  (`--no-restore` keeps it smaller) and prints how many seams it removed.
- `energy` writes the energy map as a grey image (min-max stretched).
- `seams` writes the original with the |N| vertical seams that shrinking by |N| removes drawn in
  red; the sign of `--dw` is ignored here.

Errors (missing file, mask of the wrong size, conflicting options) print one line and exit with
a non-zero code. `python -m seamcarving <command> --help` lists all options. For a live demo, see
[`slides/demo.md`](slides/demo.md).

## Results

Six figures from `results/figures/`; the numbers come from `results/tables/`.

**Shrinking (D2).** Width −50 %: original, seam carving, scaling, centre crop, best crop. Seam
carving keeps every windmill and house at its original proportions and removes sky and water;
scaling halves the windmills and both crops cut off part of the row.

![Width −50 % on a landscape: original, seam carving, scaling, centre crop, best crop](results/figures/d2_shrink_manzara_01_mirza_50.png)

**Energy operators (D1).** The same photo under forward difference, Roberts, Sobel, Scharr and
Laplacian. After a −25 % width reduction, Sobel and Scharr keep the most energy (+15.8 % to
+17.7 % over the image mean on three photos) and the Laplacian the least (+5.8 % to +10.7 %);
Sobel on the grey image is our default.

![Energy maps of five derivative operators](results/figures/d1_energy_maps_manzara_01_ahsen.png)

**Energy preservation (D3, paper Fig. 3).** Mean original energy of the kept pixels against the
removed width. The order matches the paper at every step: per-row pixel removal > seam carving >
column removal > best crop; at −50 % seam carving raises the mean by 41 % on this photo.

![Mean energy of the kept pixels against the removed width, four strategies](results/figures/d3_energy_preservation_mimari_01_ahsen.png)

**Enlarging (D4, paper Fig. 8).** Width +50 %: duplicating the best seam again and again puts all
400 new columns into one smeared band; inserting the first 400 removal seams at once spreads them
over the whole frame.

![Original, naive repeated best seam, k-seam and scaling at +50 %](results/figures/d4_enlarge_manzara_01_furkan.png)

**Object removal (D5).** Input, mask, 94 vertical seams removed, size restored. The textured
gravel absorbs the removed seams and leaves no visible trace.

![Statue head removed from a gravel courtyard](results/figures/d5_object_removal_nesne_01_emre.png)

**Limits (D7).** Width −30 %. Without a mask the seams remove 51.6 % of the pixels inside the
person and the face becomes narrow; with a protection mask no protected pixel is lost, but the city
behind the person is squeezed instead.

![Original, seam carving, scaling and seam carving with protection mask at −30 %](results/figures/d7_limits_insan_01_emre.png)

The full discussion of every experiment (D1–D8) is in the report:
[`report/report.md`](report/report.md).

## Reproducing the results

The experiments need the photos in `data/images/` and the masks in `data/masks/` (see
[Dataset](#dataset)). Every experiment is one script with an argument-free `main()`; figures go
to `results/figures/dN_*.png`, numbers to `results/tables/dN_*.csv`.

```
python -m experiments.run_all                  # D1-D8 in order, then a summary table
python -m experiments.run_all --only d2 d5     # a subset
python -m experiments.run_all --strict         # exit code 1 if any experiment is missing or writes nothing
python -m experiments.d2_shrink                # one experiment directly
```

`run_all` reports each experiment as `passed` (wrote at least one `dN_*` file), `no-output`
(ran but wrote nothing, e.g. its photos are missing), `failed` (raised an exception) or
`missing` (script not found), with its run time. It exits with 1 if any experiment failed.
Experiments that need a photo or mask that is not there print what they skip and go on.
Randomness is fixed with `np.random.default_rng(0)`.
The full run takes about 8 minutes on an Apple M4 laptop (D4 and D1 are the slowest, about
1.5 minutes each).

Re-running the experiments on a different machine reproduces the results closely but not bit for
bit. In a fresh clone on an Apple M4, the D5 seam counts were identical. The D7 share of protected
pixels removed changed by at most 0.4 percentage points (51.6 % → 52.0 % on `insan_01_emre`), and the
D8 seam overlaps by less than 0.004. The likely cause is floating-point differences between machines
and NumPy builds, which change which of several almost equally cheap seams is chosen. The committed
`results/` are the ones the report's numbers come from, so re-running them does not mean they should
be replaced.

| | Question | Script |
|---|---|---|
| D1 | Which derivative operator gives the best energy map? | `d1_energy_operators` |
| D2 | Seam carving vs scaling and cropping when shrinking | `d2_shrink` |
| D3 | How much energy is preserved (paper Fig. 3)? | `d3_energy_preservation` |
| D4 | Enlarging: why insert k seams at once? | `d4_enlarge` |
| D5 | Object removal with masks | `d5_object_removal` |
| D6 | Runtime vs image size; vectorised vs loop DP | `d6_runtime` |
| D7 | Where does the method fail? | `d7_limits` |
| D8 | Effect of noise and pre-filtering on seams | `d8_noise` |

## Dataset

Details, naming rules and how to add a photo: [`data/README.md`](data/README.md).
`python tools/check_dataset.py` checks names, sizes, EXIF, metadata, counts and masks.

Photos taken by the team, no images from the internet and no generated images: 20 photos, four
per person, in five categories.

| Category | Photos | Why |
|---|---|---|
| `manzara` | 5 | landscape with empty areas, the method's best case |
| `nesne` | 5 | a single object, for object removal (each has a removal mask) |
| `insan` | 4 | people; faces break, shown with a protection mask (each has one) |
| `mimari` | 4 | straight lines that break |
| `yogun` | 2 | dense content, a known failure case |

Four photos are in portrait orientation (`nesne_01_ahsen`, `mimari_01_berkay`, `insan_01_mirza`,
`nesne_01_mirza`), and the earring in `nesne_01_ahsen` spans 30 % of the image width; the masks
are tight and the results are not affected.

- File names: `data/images/<category>_<nn>_<person>.jpg`, long side 800 px, written by
  `tools/prepare_dataset.py`. Re-encoding with OpenCV drops EXIF and location data.
- Masks: `data/masks/<image name>_remove.png` and `_protect.png` (white = marked, same size as the
  image), painted with `tools/mask_painter.py`.
- Raw photos (`data/raw/`) are not in the repository. People who can be recognised gave their
  permission.

## Where OpenCV is used

The core algorithm (filtering, energy, dynamic programming, seam removal and insertion) is
written with NumPy only. No seam carving package or code is used. OpenCV is used only for:

- reading and writing image files, and colour conversion;
- scaling: the `cv2.resize` baseline, the scaling step of content amplification
  (`amplify_content`, paper Sec. 4.4) and shrinking the raw photos to 800 px;
- figure layout in `viz.py` (resizing panels, drawing labels);
- `cv2.dilate` for the removal mask and `cv2.medianBlur` as a pre-filter in D8;
- windows and mouse input in `tools/mask_painter.py`;
- reference results in tests.

Every OpenCV call in the code (`git grep -o "cv2\.[a-z][A-Za-z]*" -- "*.py"`; comments that only
name `cv2.imread` are not counted):

| File | OpenCV calls | Purpose |
|---|---|---|
| `seamcarving/enlarge.py` | `resize` | scaling step of `amplify_content` |
| `seamcarving/baselines.py` | `resize` | the scaling baseline |
| `seamcarving/object_removal.py` | `dilate` | optional growing of the removal mask |
| `seamcarving/viz.py` | `resize`, `cvtColor`, `putText`, `getTextSize` | figure panels and labels; BGR to RGB for GIFs |
| `tools/prepare_dataset.py` | `imdecode`, `imencode`, `resize` | read raw photos, scale to 800 px, write JPEG |
| `tools/mask_painter.py` | `imread`, `imwrite`, `imshow`, `namedWindow`, `setMouseCallback`, `waitKey`, `circle`, `putText`, `resize`, … | window, mouse brushes, reading and writing masks |
| `experiments/common.py` | `imdecode`, `imencode` | read and write images (also on non-ASCII paths on Windows) |
| `experiments/d1_energy_operators.py`, `d8_noise.py` | `cvtColor` (grey to BGR); D8 also `medianBlur` | show energy maps in colour figures; median pre-filter |
| `experiments/d6_runtime.py` | `resize`, `cvtColor` | make the four test sizes; convert the rendered plot to BGR |
| `tests/test_filters.py`, `tests/test_energy.py` | `filter2D`, `Sobel`, `Scharr`, `Laplacian` | reference results for the NumPy filters |
| `tests/test_baselines.py` | `resize` | reference result for the scaling baseline |
| other tests | `imread`, `imwrite`, `imencode`, `imdecode` | write and read small test images and masks |

## Tests and code quality

```
pytest -q          # unit tests on small synthetic images; independent of data/
ruff check .
```

CI runs both on every push to `main` and on every pull request (Python 3.12).

## Team

| Name | GitHub | Modules | Experiments | Report sections | Contribution |
|---|---|---|---|---|---|
| Emre | [@aemref](https://github.com/aemref) | `seam.py`, `resize.py`, `types.py`; `experiments/common.py`, `run_all.py`; skeleton and CI | D6 | 2.2, 4 | [emre.md](report/contributions/emre.md) |
| Ahsen | [@ahsenayvaz](https://github.com/ahsenayvaz) | `filters.py`, `energy.py`; report assembly | D1, D8 | 1, 2.1, 3, 6.1 | [ahsen.md](report/contributions/ahsen.md) |
| Mirza | [@Marzi77](https://github.com/Marzi77) | `carve.py`, `baselines.py`, `cli.py`; integration tests | D2, D3 | 2.3, 6.2 | [mirza.md](report/contributions/mirza.md) |
| Furkan | [@Freigeist3](https://github.com/Freigeist3) | `enlarge.py`; `tools/prepare_dataset.py`, `tools/check_dataset.py` | D4, D7 | 2.4, 5, 6.3, 7 | [furkan.md](report/contributions/furkan.md) |
| Berkay | [@berkayaysel](https://github.com/berkayaysel) | `object_removal.py`, `viz.py`; `tools/mask_painter.py`, `tools/make_demo_gif.py` | D5 | 2.5, 6.4, 8 | [berkay.md](report/contributions/berkay.md) |

Project documents (Turkish): [`PROJE_HARITASI.md`](PROJE_HARITASI.md) (project map) and
[`gorevler/`](gorevler/) (one task file per person, with the interface contract in section 2.5).
Report: [`report/report.md`](report/report.md), as PDF [`report/report.pdf`](report/report.pdf)
(rebuild with `python report/build_pdf.py`; needs pandoc and typst). Slides (Marp):
[`slides/slides.md`](slides/slides.md), as PDF [`slides/slides.pdf`](slides/slides.pdf)
(`npx @marp-team/marp-cli slides/slides.md --pdf --allow-local-files`); live demo script:
[`slides/demo.md`](slides/demo.md).

## References

1. S. Avidan and A. Shamir, "Seam carving for content-aware image resizing," *ACM Transactions on
   Graphics*, vol. 26, no. 3, Art. no. 10, 2007. [doi:10.1145/1276377.1276390](https://doi.org/10.1145/1276377.1276390)
2. B. Hangün, INF605 Fundamentals of Image Processing, lecture slides, weeks 2 (Digital Image
   Fundamentals and Image Sensing), 3 (Image Sampling and Quantization), 5 (Spatial Filtering) and
   6 (Image Enhancement and Restoration), Turkish-German University, Fall 2026.
3. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. New York, NY, USA: Pearson,
   2018 (the course textbook).
