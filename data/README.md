# Dataset

All 20 images are photographs taken by the five team members. No image was downloaded from
the internet or generated. Unit tests use small synthetic arrays and do not depend on these
photos. The dataset is described for the report in
[`report/sections/05_dataset.md`](../report/sections/05_dataset.md).

## Contents

| Folder | Contents |
|---|---|
| `images/` | Working photos, `<category>_<nn>_<person>.jpg`, long side 800 px, no EXIF |
| `masks/` | Remove and protect masks, `<image-stem>_remove.png` / `_protect.png` |
| `metadata/` | One csv per person: `file, category, person, source_name, orig_width, orig_height, width, height` |
| `raw/` | Original photos, `raw/<person>/<category>/`; git-ignored, never committed |

## Counts

Per person and category, as reported by `tools/check_dataset.py`. They match the team table.

| Person | manzara | nesne | insan | mimari | yogun | Total |
|---|---|---|---|---|---|---|
| Emre | 1 | 1 | 1 | – | 1 | 4 |
| Ahsen | 1 | 1 | 1 | 1 | – | 4 |
| Mirza | 1 | 1 | 1 | 1 | – | 4 |
| Furkan | 1 | 1 | – | 1 | 1 | 4 |
| Berkay | 1 | 1 | 1 | 1 | – | 4 |
| Total | 5 | 5 | 4 | 4 | 2 | 20 |

Categories: `manzara` (landscape with a large empty area), `nesne` (one object, at most 15 % of
the frame width), `insan` (at least one person), `mimari` (straight lines), `yogun` (dense, no
empty area). See the report section for why each is in the dataset.

## Naming

- Images: `images/<category>_<nn>_<person>.jpg`, e.g. `manzara_01_furkan.jpg`. `<category>` is
  one of `manzara`, `nesne`, `insan`, `mimari`, `yogun`; `<nn>` is a two-digit number counted
  per person and category from `01`; `<person>` is the lowercase ASCII first name.
- Masks: `masks/<image-stem>_remove.png` (pixels to delete) and `masks/<image-stem>_protect.png`
  (pixels to keep), e.g. `nesne_01_emre_remove.png`. White (255) marks a pixel, black (0) does
  not; the mask has exactly the image's width and height.
- Every `nesne` photo needs a `_remove` mask and every `insan` photo a `_protect` mask (face and
  body). Other masks are optional; `nesne_01_berkay` also has a protect mask.

## Adding a photo

1. Take the photo yourself. Landscape framing is preferred. Convert HEIC to JPEG first (macOS:
   `sips -s format jpeg in.heic --out out.jpg`).
2. Put it in `data/raw/<person>/<category>/`.
3. Run `python tools/prepare_dataset.py --person <person>`. It shrinks the long side to 800 px,
   writes `data/images/<category>_<nn>_<person>.jpg` without EXIF and adds a row to
   `data/metadata/<person>.csv`. Re-running skips files that are already registered.
4. For `nesne` and `insan` photos paint the mask:
   `python tools/mask_painter.py data/images/<file>.jpg` (left button: remove, right button:
   protect, `s` saves).
5. Run `python tools/check_dataset.py`. It must end with `Dataset OK.` (exit code 0). If the
   counts change on purpose, update the team table and `EXPECTED_COUNTS` in the tool.
6. Regenerate the contact sheet: `python tools/prepare_dataset.py --overview`
   (`results/figures/dataset_overview.png`).

## Notes on framing

`tools/check_dataset.py` reports these as warnings and infos; they are not errors.

- Four photos are portrait (taller than wide), although landscape framing was asked for:
  `nesne_01_ahsen` (450×800), `mimari_01_berkay`, `insan_01_mirza` and `nesne_01_mirza`
  (600×800). The other sixteen are landscape (fifteen 800×600, one 800×557).
- In `nesne_01_ahsen` the object (an earring) spans 30 % of the frame width, measured on the
  bounding box of its remove mask; the rule is at most 15 %. The mask itself is tight, so this
  is a framing issue: the object was photographed too close.

## Privacy

The photos were re-encoded with OpenCV, which drops all EXIF metadata including GPS location;
`tools/check_dataset.py` checks that no stored image contains an EXIF block. Full-resolution
originals are never committed.

<!-- TODO(team): confirm that every recognisable person in the photos (insan_* and any other
image showing a face) agreed to appear in this public repository. Only after that, add a
sentence here stating that permission was given. -->
