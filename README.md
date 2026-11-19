# Seam Carving (Avidan & Shamir, 2007)

[![CI](https://github.com/aemref/Seam-carving-Avidan-Shamir-2007-/actions/workflows/ci.yml/badge.svg)](https://github.com/aemref/Seam-carving-Avidan-Shamir-2007-/actions/workflows/ci.yml)

A from-scratch NumPy implementation of *Seam Carving for Content-Aware Image Resizing*
(S. Avidan and A. Shamir, ACM Trans. Graph. 26(3), 2007): energy map, minimum seams with dynamic programming,
shrinking, enlarging and mask-based object removal.
Final project for INF605 Fundamentals of Image Processing (Turkish-German University, Fall 2026).

<!-- TODO(Gate 2): optional hero image under this line, e.g. results/figures/demo_shrink.gif
     (written by tools/make_demo_gif.py, Berkay). Add it only if the file is in the repository. -->

## Setup

```
git clone https://github.com/aemref/Seam-carving-Avidan-Shamir-2007-.git
cd Seam-carving-Avidan-Shamir-2007-
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
pytest -q
```

Python 3.10 or newer. Dependencies: NumPy, OpenCV, Matplotlib, Pillow (pytest and ruff for development).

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

<!-- TODO(Gate 2): run the remove_object lines on main once object_removal.py (Berkay) is
     merged; remove_object was still a stub when this was written and has not been run. The
     resize line was run with the real carve, enlarge and energy modules. -->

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

<!-- TODO(Gate 2): run every command below on main with a real photo and mask; fix the
     syntax here if the merged seamcarving/cli.py (Mirza) differs. Then add one line per
     command describing the output file. Not verified when the draft was written (cli.py was a stub). -->

```
python -m seamcarving resize photo.jpg out.png --width 600                 # or --dw -200; --height / --dh
python -m seamcarving resize photo.jpg out.png --dw -200 --protect photo_protect.png
python -m seamcarving remove photo.jpg photo_remove.png out.png            # --protect MASK, --no-restore
python -m seamcarving energy photo.jpg energy.png --method sobel
python -m seamcarving seams  photo.jpg seams.png --dw 100
```

`--dw` and `--dh` are signed: negative shrinks, positive enlarges. `python -m seamcarving --help`
lists all options.

## Results

<!-- TODO(Gate 2): six figures from results/figures/, one per row or in a 2 x 3 table, each with
     a one-line caption that states what the figure shows (take numbers only from
     results/tables/). Use files that exist in the repository; do not invent names.
     Suggested picks (name patterns from gorevler/*.md):
       1. D2 shrinking comparison   d2_shrink_<photo>_<percent>.png   (seam carving vs scale vs crops)
       2. D1 energy operators       d1_energy_maps_<photo>.png
       3. D4 enlarging              d4_enlarge_<photo>.png            (naive vs k-seam vs scale)
       4. D5 object removal         d5_object_removal_<photo>.png
       5. D3 energy preservation    d3_energy_preservation_<photo>.png (line plot, paper Fig. 3)
       6. D7 failure case           d7_limits_<photo>.png             (a face or straight lines)
     Alternatives: d6_runtime.png (runtime plots), d8_noise_<type>.png, d4_amplify_<photo>.png.
     Markdown: ![Caption](results/figures/<file>.png)
-->

The full discussion of every experiment (D1–D8) is in the report:
<!-- TODO(Gate 2): link report/report.md (Ahsen) once it is merged. -->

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

<!-- TODO(Gate 2): replace the planned counts below with the output of tools/check_dataset.py
     (Furkan) and link data/README.md once it is merged. Keep the sentence about permission
     only after the team has confirmed it for every recognisable person. -->

Photos taken by the team, no images from the internet and no generated images. Planned: 20
photos, four per person, in five categories: `manzara` (landscape with empty areas), `nesne` (a
single object, for object removal), `insan` (people), `mimari` (straight lines), `yogun` (dense
content, a known failure case).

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

<!-- TODO(Gate 2): regenerate this table on main with
         git grep -n -o "cv2\.[A-Za-z_]*" -- "*.py"
     and list every file that calls OpenCV (comments that only name a cv2 constant do not count;
     filters.py and energy.py had only such comments). Expected new rows: baselines.py (resize),
     object_removal.py (dilate), viz.py, tools/mask_painter.py, d6_runtime.py (resize, cvtColor),
     d8_noise.py (medianBlur) and the other experiment scripts. Rows below were checked on
     emre/dalga-3 (main at 25378df plus Emre's wave 2 and 3 files). Still to come:
     object_removal.py, viz.py, tools/mask_painter.py, d8_noise.py, other experiments. -->

| File | OpenCV calls | Purpose |
|---|---|---|
| `seamcarving/enlarge.py` | `resize` (`INTER_CUBIC`) | scaling step of `amplify_content` |
| `seamcarving/baselines.py` | `resize` (`INTER_AREA`, `INTER_CUBIC`) | the scaling baseline |
| `tools/prepare_dataset.py` | `imdecode`, `imencode`, `resize` (`INTER_AREA`) | read raw photos, scale to 800 px, write JPEG |
| `experiments/common.py` | `imdecode`, `imencode` | read and write images (also on non-ASCII paths on Windows) |
| `experiments/d6_runtime.py` | `resize`, `cvtColor` | make the four test sizes; convert the rendered plot to BGR |
| `tests/test_filters.py`, `tests/test_energy.py` | `filter2D`, `Sobel`, `Scharr`, `Laplacian` | reference results for the NumPy filters |
| `tests/test_baselines.py` | `resize` | reference result for the scaling baseline |
| `tests/test_common.py`, `tests/test_prepare_dataset.py` | `imencode`, `imwrite`, `imread`, `imdecode` | write and read small test images |

## Tests and code quality

```
pytest -q          # unit tests on small synthetic images; independent of data/
ruff check .
```

CI runs both on every push to `main` and on every pull request (Python 3.12).

## Team

<!-- TODO(Gate 2): check the rows against the merged pull requests, and fill the last column
     with a link to each person's report/contributions/<name>.md once it is merged
     (only emre.md existed when this was written). -->

| Name | GitHub | Modules | Experiments | Report sections | Contribution |
|---|---|---|---|---|---|
| Emre | [@aemref](https://github.com/aemref) | `seam.py`, `resize.py`, `types.py`; `experiments/common.py`, `run_all.py`; skeleton and CI | D6 | 2.2, 4 | [emre.md](report/contributions/emre.md) |
| Ahsen | [@ahsenayvaz](https://github.com/ahsenayvaz) | `filters.py`, `energy.py`; report assembly | D1, D8 | 1, 2.1, 3, 6.1 | <!-- ahsen.md --> |
| Mirza | [@Marzi77](https://github.com/Marzi77) | `carve.py`, `baselines.py`, `cli.py`; integration tests | D2, D3 | 2.3, 6.2 | <!-- mirza.md --> |
| Furkan | [@Freigeist3](https://github.com/Freigeist3) | `enlarge.py`; `tools/prepare_dataset.py`, `tools/check_dataset.py` | D4, D7 | 2.4, 5, 6.3, 7 | <!-- furkan.md --> |
| Berkay | [@berkayaysel](https://github.com/berkayaysel) | `object_removal.py`, `viz.py`; `tools/mask_painter.py`, `tools/make_demo_gif.py` | D5 | 2.5, 6.4, 8 | <!-- berkay.md --> |

Project documents (Turkish): [`PROJE_HARITASI.md`](PROJE_HARITASI.md) (project map) and
[`gorevler/`](gorevler/) (one task file per person, with the interface contract in section 2.5).
<!-- TODO(Gate 2): link report/report.md and slides/slides.md once merged. -->

## References

1. S. Avidan and A. Shamir, "Seam carving for content-aware image resizing," *ACM Transactions on
   Graphics*, vol. 26, no. 3, Art. no. 10, 2007. [doi:10.1145/1276377.1276390](https://doi.org/10.1145/1276377.1276390)
2. B. Hangün, INF605 Fundamentals of Image Processing, lecture slides, weeks 2 (Digital Image
   Fundamentals and Image Sensing), 3 (Image Sampling and Quantization), 5 (Spatial Filtering) and
   6 (Image Enhancement and Restoration), Turkish-German University, Fall 2026.
3. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*. <!-- TODO: edition, publisher and
   year as given by the course; not verified when the draft was written. -->
