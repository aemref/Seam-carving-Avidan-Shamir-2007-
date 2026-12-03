"""Command line interface. Owner: Mirza.

    python -m seamcarving resize INPUT OUTPUT [--width W | --dw N] [--height H | --dh N]
                                              [--energy sobel] [--protect MASK]
    python -m seamcarving remove INPUT MASK OUTPUT [--protect MASK] [--no-restore]
    python -m seamcarving energy INPUT OUTPUT [--method sobel]
    python -m seamcarving seams  INPUT OUTPUT --dw N

Images are read as BGR uint8 (grey files get three equal channels); masks are read as grey
and a pixel > 127 (white) counts as marked. The output format follows the OUTPUT extension.
Errors (unreadable file, mask size mismatch, bad size) print one line on stderr and give a
non-zero exit code instead of a traceback.
"""

import argparse
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from seamcarving import energy
from seamcarving.carve import shrink_width
from seamcarving.object_removal import UnreachablePixelsWarning, remove_object
from seamcarving.resize import resize
from seamcarving.viz import draw_seams, energy_to_image

MASK_THRESHOLD = 127
EXIT_ERROR = 1


class CliError(Exception):
    """An error caused by the user's input; reported as one line on stderr."""


def _decode(path: str, flags: int) -> np.ndarray:
    """Read and decode an image file; raise CliError if it is missing or undecodable.

    The bytes are read by NumPy and decoded in memory, so non-ASCII paths work on every
    platform (``cv2.imread`` fails on them on Windows).
    """
    file = Path(path)
    if not file.is_file():
        raise CliError(f"file not found: {path}")
    data = np.fromfile(file, dtype=np.uint8)
    img = cv2.imdecode(data, flags) if data.size else None
    if img is None:
        raise CliError(f"cannot read image file: {path}")
    return img


def read_image(path: str) -> np.ndarray:
    """Read an image file as BGR uint8 (H, W, 3)."""
    return _decode(path, cv2.IMREAD_COLOR)


def read_mask(path: str, shape: tuple[int, int]) -> np.ndarray:
    """Read a mask file as bool (H, W): pixel > 127 is marked. ``shape`` is the image's (H, W).

    Raises CliError if the file cannot be read or its size differs from ``shape``.
    """
    mask = _decode(path, cv2.IMREAD_GRAYSCALE) > MASK_THRESHOLD
    if mask.shape != tuple(shape):
        raise CliError(
            f"mask {path} is {mask.shape[1]}x{mask.shape[0]} (WxH) but the image is "
            f"{shape[1]}x{shape[0]}"
        )
    return mask


def write_image(path: str, img: np.ndarray) -> None:
    """Encode ``img`` (uint8, (H, W) or (H, W, 3)) by the extension of ``path`` and write it."""
    file = Path(path)
    try:
        ok, data = cv2.imencode(file.suffix or ".png", img)
    except cv2.error:
        ok = False
    if not ok:
        raise CliError(f"cannot encode an image with extension {file.suffix!r}: {path}")
    try:
        data.tofile(file)
    except OSError as exc:
        raise CliError(f"cannot write {path}: {exc.strerror or exc}") from exc


def _target(size: int, absolute: int | None, delta: int | None, name: str) -> int:
    """Return the new length of an axis of length ``size``; raise CliError if it is < 1."""
    if absolute is not None:
        new = absolute
    elif delta is not None:
        new = size + delta
    else:
        new = size
    if new < 1:
        raise CliError(f"new {name} must be >= 1, got {new}")
    return new


def _cmd_resize(args: argparse.Namespace) -> None:
    """Resize INPUT to the requested width/height by removing or inserting seams."""
    if all(v is None for v in (args.width, args.dw, args.height, args.dh)):
        raise CliError("give at least one of --width, --dw, --height, --dh")
    img = read_image(args.input)
    h, w = img.shape[:2]
    new_h = _target(h, args.height, args.dh, "height")
    new_w = _target(w, args.width, args.dw, "width")
    protect = None if args.protect is None else read_mask(args.protect, (h, w))
    energy_fn = energy.make_energy_fn(method=args.energy)
    out = resize(img, new_h, new_w, energy_fn=energy_fn, protect_mask=protect)
    write_image(args.output, out)
    print(f"{w}x{h} -> {out.shape[1]}x{out.shape[0]}: {args.output}")


def _cmd_remove(args: argparse.Namespace) -> None:
    """Remove the object under MASK, then (unless --no-restore) insert seams back to the size."""
    img = read_image(args.input)
    shape = img.shape[:2]
    remove = read_mask(args.mask, shape)
    protect = None if args.protect is None else read_mask(args.protect, shape)
    if not remove.any():
        raise CliError(f"mask {args.mask} marks no pixel (white = remove)")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UnreachablePixelsWarning)
        res = remove_object(img, remove, protect, restore_size=not args.no_restore)
    write_image(args.output, res.image)
    for w in caught:
        print(f"warning: {w.message}", file=sys.stderr)
    out_h, out_w = res.image.shape[:2]
    print(f"removed {res.n_seams} {res.direction} seams, {out_w}x{out_h}: {args.output}")


def _cmd_energy(args: argparse.Namespace) -> None:
    """Write the energy map of INPUT as a grey image, min-max stretched to 0..255."""
    img = read_image(args.input)
    write_image(args.output, energy_to_image(energy.compute_energy(img, method=args.method)))
    print(f"{args.method} energy: {args.output}")


def _cmd_seams(args: argparse.Namespace) -> None:
    """Draw in red, on INPUT, the |N| vertical seams that shrinking the width by |N| removes."""
    img = read_image(args.input)
    k = abs(args.dw)
    w = img.shape[1]
    if not 1 <= k < w:
        raise CliError(f"--dw must satisfy 1 <= |N| < width ({w}), got {args.dw}")
    out = draw_seams(img, shrink_width(img, k).removed)
    write_image(args.output, out)
    print(f"{k} seams drawn on {w}x{img.shape[0]}: {args.output}")


def _build_parser() -> argparse.ArgumentParser:
    """Return the argument parser with one sub-command per action."""
    parser = argparse.ArgumentParser(
        prog="python -m seamcarving",
        description="Content-aware image resizing by seam carving (Avidan & Shamir 2007).",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser(
        "resize",
        help="resize an image by removing or inserting seams",
        description="Resize INPUT by removing (shrink) or inserting (enlarge) seams. Sizes "
        "are in pixels; --dw/--dh are signed (negative shrinks). An axis that is not given "
        "keeps its size.",
    )
    p.add_argument("input", metavar="INPUT", help="input image")
    p.add_argument("output", metavar="OUTPUT", help="output image (format from extension)")
    width = p.add_mutually_exclusive_group()
    width.add_argument("--width", type=int, metavar="W", help="new width")
    width.add_argument("--dw", type=int, metavar="N", help="width change, e.g. -100 or 50")
    height = p.add_mutually_exclusive_group()
    height.add_argument("--height", type=int, metavar="H", help="new height")
    height.add_argument("--dh", type=int, metavar="N", help="height change, e.g. -100 or 50")
    p.add_argument(
        "--energy", choices=energy.METHODS, default="sobel", help="energy operator (default: sobel)"
    )
    p.add_argument(
        "--protect",
        metavar="MASK",
        help="mask image, white = keep (used when shrinking only)",
    )
    p.set_defaults(func=_cmd_resize)

    p = sub.add_parser(
        "remove",
        help="remove a masked object",
        description="Remove the object marked white in MASK by carving seams through it "
        "(in the direction needing fewer seams), then insert as many seams to restore the "
        "original size.",
    )
    p.add_argument("input", metavar="INPUT", help="input image")
    p.add_argument("mask", metavar="MASK", help="mask image, white = remove; same size as INPUT")
    p.add_argument("output", metavar="OUTPUT", help="output image (format from extension)")
    p.add_argument("--protect", metavar="MASK", help="mask image, white = keep")
    p.add_argument(
        "--no-restore",
        action="store_true",
        help="keep the smaller image instead of restoring the original size",
    )
    p.set_defaults(func=_cmd_remove)

    p = sub.add_parser(
        "energy",
        help="save the energy map",
        description="Save the energy map of INPUT as a grey image (min-max stretched).",
    )
    p.add_argument("input", metavar="INPUT", help="input image")
    p.add_argument("output", metavar="OUTPUT", help="output image (format from extension)")
    p.add_argument(
        "--method", choices=energy.METHODS, default="sobel", help="energy operator (default: sobel)"
    )
    p.set_defaults(func=_cmd_energy)

    p = sub.add_parser(
        "seams",
        help="draw the seams a width change would use",
        description="Draw in red, on the original INPUT, the |N| vertical seams that "
        "shrinking the width by |N| removes. The sign of N is ignored: for N > 0 these are "
        "the same seams that enlarging duplicates when N <= width / 2.",
    )
    p.add_argument("input", metavar="INPUT", help="input image")
    p.add_argument("output", metavar="OUTPUT", help="output image (format from extension)")
    p.add_argument(
        "--dw", type=int, required=True, metavar="N", help="number of seams, 1 <= |N| < width"
    )
    p.set_defaults(func=_cmd_seams)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line interface and return the process exit code.

    0 on success, 2 for a usage error (argparse), 1 for any other error. ``--help`` gives 0.
    """
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # usage error or --help: argparse already printed the message
        return exc.code if isinstance(exc.code, int) else EXIT_ERROR
    try:
        args.func(args)
    except (CliError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    return 0
