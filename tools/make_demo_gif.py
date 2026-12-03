"""Build the two demo GIFs for the presentation.

Usage::

    python tools/make_demo_gif.py [--only shrink|removal]

Writes ``results/figures/demo_shrink.gif`` (seams accumulating on the original in the
order they were removed, then the narrowed image) and
``results/figures/demo_object_removal.gif`` (input, removal mask, the image after every
removed seam, then the size-restored result). Every frame is a real output of the
package; nothing is interpolated. Frames are downscaled to ``GIF_WIDTH`` pixels so each
GIF stays a few megabytes.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Run from any checkout: import the package that sits next to this tool.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import common
from seamcarving import carve, energy, object_removal, viz

SHRINK_IMAGE = "manzara_01_mirza.jpg"
SHRINK_FRACTION = 0.4  # remove 40 % of the width
REMOVAL_IMAGE = "nesne_01_emre.jpg"

GIF_WIDTH = 480
FPS = 10
SHRINK_SEAM_FRAMES = 75  # frames showing the seams accumulate
REMOVAL_SEAM_FRAMES = 40  # frames showing the object disappear (every frame moves all pixels)
HOLD_FRAMES = 25  # 2.5 s on a still frame

SEAM_COLOR_BGR = (0, 0, 255)
REMOVE_COLOR_BGR = (0, 255, 0)
OVERLAY_ALPHA = 0.6
PAD_VALUE = 255  # white canvas around a narrowed image

# One shared palette per GIF, so unchanged pixels stay identical between frames. The removal
# GIF gets fewer colours: its frames shift every pixel, so each one is stored in full.
SHRINK_COLORS = 192
REMOVAL_COLORS = 96

CAPTION_HEIGHT = 28
CAPTION_FONT = cv2.FONT_HERSHEY_SIMPLEX
CAPTION_SCALE = 0.55
CAPTION_COLOR = (255, 255, 255)


def sample_steps(n_steps: int, n_frames: int) -> list[int]:
    """Return up to n_frames increasing step indices in [0, n_steps), always ending at n_steps - 1."""
    if n_steps <= 0:
        return []
    count = min(n_steps, n_frames)
    return sorted({int(s) for s in np.linspace(0, n_steps - 1, count).round()})


def pad_to_width(img: np.ndarray, width: int) -> np.ndarray:
    """Centre an (H, w, 3) image on a white (H, width, 3) canvas; width >= w."""
    height, own_width = img.shape[:2]
    if own_width > width:
        raise ValueError(f"image width {own_width} exceeds canvas width {width}")
    canvas = np.full((height, width, 3), PAD_VALUE, dtype=np.uint8)
    left = (width - own_width) // 2
    canvas[:, left : left + own_width] = img
    return canvas


def finish_frame(img: np.ndarray, caption: str, width: int = GIF_WIDTH) -> np.ndarray:
    """Downscale a BGR frame to `width` (never up) and add a black caption strip below it."""
    height, own_width = img.shape[:2]
    if own_width > width:
        new_height = max(1, round(height * width / own_width))
        img = cv2.resize(img, (width, new_height), interpolation=cv2.INTER_AREA)
    strip = np.zeros((CAPTION_HEIGHT, img.shape[1], 3), dtype=np.uint8)
    (_, text_height), _ = cv2.getTextSize(caption, CAPTION_FONT, CAPTION_SCALE, 1)
    baseline = (CAPTION_HEIGHT + text_height) // 2
    cv2.putText(
        strip, caption, (6, baseline), CAPTION_FONT, CAPTION_SCALE, CAPTION_COLOR, 1, cv2.LINE_AA
    )
    return np.vstack([img, strip])


def quantize_frames(frames: list[np.ndarray], colors: int) -> list[np.ndarray]:
    """Map BGR uint8 frames of equal shape onto one shared palette without dithering.

    The palette is fitted on the held stills (frames repeated as the same array object)
    and the middle frame. With one palette, pixels that do not change between frames keep
    the same value, so the GIF encoder only stores what changed; per-frame palettes would
    make every frame differ everywhere.
    """
    held = {id(a): a for a, b in pairwise(frames) if a is b}
    held.setdefault(id(frames[len(frames) // 2]), frames[len(frames) // 2])
    sample = np.vstack(list(held.values()))
    palette = _rgb_image(sample).quantize(colors, method=Image.Quantize.MEDIANCUT)
    cache: dict[int, np.ndarray] = {}
    out = []
    for frame in frames:
        if id(frame) not in cache:  # held frames repeat the same array object
            mapped = _rgb_image(frame).quantize(palette=palette, dither=Image.Dither.NONE)
            cache[id(frame)] = cv2.cvtColor(np.asarray(mapped.convert("RGB")), cv2.COLOR_RGB2BGR)
        out.append(cache[id(frame)])
    return out


def _rgb_image(frame: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def overlay_mask(img: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    """Blend `color` onto the pixels of a bool (H, W) mask; return a BGR uint8 copy."""
    blended = img.astype(np.float64)
    blended[mask] = (1 - OVERLAY_ALPHA) * blended[mask] + OVERLAY_ALPHA * np.array(color)
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def shrink_frames(
    img: np.ndarray,
    k: int,
    n_frames: int = SHRINK_SEAM_FRAMES,
    hold: int = HOLD_FRAMES,
    width: int = GIF_WIDTH,
) -> list[np.ndarray]:
    """Return GIF frames for removing k vertical seams from a BGR (H, W, 3) image.

    Frame for step t paints every pixel whose `ShrinkResult.order` is 0..t on the original;
    the last `hold` frames show the narrowed (H, W - k) result centred on the original width.
    """
    result = carve.shrink_width(img, k)
    original_width = img.shape[1]
    frames = [finish_frame(img, f"original {original_width} px", width)] * (hold // 2)
    for t in sample_steps(k, n_frames):
        painted = viz.draw_seams(img, (result.order >= 0) & (result.order <= t), SEAM_COLOR_BGR)
        frames.append(finish_frame(painted, f"seam {t + 1} / {k}", width))
    narrowed = pad_to_width(result.image, original_width)
    caption = f"seam carved: {original_width} -> {result.image.shape[1]} px"
    frames += [finish_frame(narrowed, caption, width)] * hold
    return frames


def removal_steps(img: np.ndarray, remove_mask: np.ndarray) -> list[np.ndarray]:
    """Return the image after each removed seam, as object_removal.remove_object carves it.

    Same loop as remove_object without a protection mask: mask-weighted Sobel energy,
    one vertical or horizontal seam per step, masks carried along, until the removal mask
    is empty. Element 0 is the input.
    """
    n_vertical, n_horizontal = object_removal.seams_needed(remove_mask)
    shrink = carve.shrink_height if n_horizontal < n_vertical else carve.shrink_width
    protect = np.zeros_like(remove_mask)

    def weighted(im: np.ndarray, carry: tuple) -> np.ndarray:
        return object_removal.apply_mask_weights(energy.compute_energy(im), carry[0], carry[1])

    steps = [img]
    carry: tuple = (remove_mask, protect)
    while carry[0].any():
        result = shrink(steps[-1], 1, energy_fn=weighted, carry=carry)
        if np.count_nonzero(result.carry[0]) == np.count_nonzero(carry[0]):
            raise RuntimeError("a seam removed no removal pixel; cannot clear the mask")
        steps.append(result.image)
        carry = result.carry
    return steps


def removal_frames(
    img: np.ndarray,
    remove_mask: np.ndarray,
    n_frames: int = REMOVAL_SEAM_FRAMES,
    hold: int = HOLD_FRAMES,
    width: int = GIF_WIDTH,
) -> list[np.ndarray]:
    """Return GIF frames for removing the object under a bool (H, W) mask from a BGR image.

    Input, input with the mask in green, the image after sampled seam steps (centred on the
    input size), the image with the object gone, then `object_removal.remove_object`'s
    size-restored result. Raises RuntimeError if the step-by-step run does not end in
    exactly remove_object's output.
    """
    steps = removal_steps(img, remove_mask)
    n_seams = len(steps) - 1
    removed = object_removal.remove_object(img, remove_mask, restore_size=False)
    if not np.array_equal(removed.image, steps[-1]):
        raise RuntimeError("step-by-step removal differs from remove_object")
    restored = object_removal.remove_object(img, remove_mask, restore_size=True)
    height, original_width = img.shape[:2]

    def boxed(im: np.ndarray) -> np.ndarray:
        if im.shape[0] == height:
            return pad_to_width(im, original_width)
        return pad_to_width(im.transpose(1, 0, 2), height).transpose(1, 0, 2)

    short = max(1, hold // 2)
    frames = [finish_frame(img, "input", width)] * short
    masked = overlay_mask(img, remove_mask, REMOVE_COLOR_BGR)
    frames += [finish_frame(masked, "removal mask", width)] * hold
    for t in sample_steps(n_seams, n_frames)[:-1]:
        frames.append(finish_frame(boxed(steps[t + 1]), f"seam {t + 1} / {n_seams}", width))
    caption = f"object removed: {n_seams} {removed.direction} seams"
    frames += [finish_frame(boxed(steps[-1]), caption, width)] * hold
    frames += [finish_frame(restored.image, f"size restored: +{n_seams} seams", width)] * hold
    return frames


def make_shrink_gif(out_dir: Path) -> Path | None:
    """Write demo_shrink.gif; return its path, or None if the photo is missing."""
    path = Path(common.IMAGES_DIR) / SHRINK_IMAGE
    if not path.is_file():
        print(f"skip shrink demo: {path} not found")
        return None
    img = common.load_image(path)
    k = round(img.shape[1] * SHRINK_FRACTION)
    out = out_dir / "demo_shrink.gif"
    viz.save_gif(quantize_frames(shrink_frames(img, k), SHRINK_COLORS), out, fps=FPS)
    return out


def make_removal_gif(out_dir: Path) -> Path | None:
    """Write demo_object_removal.gif; return its path, or None if photo or mask is missing."""
    path = Path(common.IMAGES_DIR) / REMOVAL_IMAGE
    mask = common.load_mask(path, "remove") if path.is_file() else None
    if mask is None:
        print(f"skip removal demo: {path} or its removal mask not found")
        return None
    img = common.load_image(path)
    out = out_dir / "demo_object_removal.gif"
    viz.save_gif(quantize_frames(removal_frames(img, mask), REMOVAL_COLORS), out, fps=FPS)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, write the requested GIFs and print their paths and sizes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=("shrink", "removal"), help="build only one GIF")
    args = parser.parse_args(argv)
    out_dir = Path(common.FIG_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    makers = {"shrink": make_shrink_gif, "removal": make_removal_gif}
    for name, make in makers.items():
        if args.only in (None, name):
            out = make(out_dir)
            if out is not None:
                print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
