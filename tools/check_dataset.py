"""Check the shared dataset against the team rules (gorevler, section 2.6).

Usage::

    python tools/check_dataset.py [--root DIR]

Reads ``data/images``, ``data/masks`` and ``data/metadata`` under the repository root
and never changes them. Checks:

- every image is named ``<category>_<nn>_<person>.jpg`` with a known category and person;
- long side <= 800 px and no EXIF block (APP1 ``Exif`` segment) in the JPEG bytes;
- every image has exactly one row in ``data/metadata/<person>.csv`` (with matching
  category, person and size) and every row has an image;
- per-person, per-category counts equal ``EXPECTED_COUNTS``;
- every ``nesne`` photo has a ``_remove`` mask and every ``insan`` photo a ``_protect`` mask;
- every mask belongs to an image, has the image's size, is binary (0/255) and not empty.

Problems are errors (exit code 1) or warnings. Warnings and infos never change the exit
code: a ``nesne`` remove mask wider than 15 % of the frame (the object is probably framed
too large) and portrait-orientation photos (the team asked for landscape framing).
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

CATEGORIES: tuple[str, ...] = ("manzara", "nesne", "insan", "mimari", "yogun")
PEOPLE: tuple[str, ...] = ("emre", "ahsen", "mirza", "furkan", "berkay")
MASK_KINDS: tuple[str, ...] = ("remove", "protect")
COLUMNS: tuple[str, ...] = (
    "file",
    "category",
    "person",
    "source_name",
    "orig_width",
    "orig_height",
    "width",
    "height",
)
# Team table in gorevler section 2.6: person -> category -> number of photos.
EXPECTED_COUNTS: dict[str, dict[str, int]] = {
    "emre": {"manzara": 1, "nesne": 1, "insan": 1, "mimari": 0, "yogun": 1},
    "ahsen": {"manzara": 1, "nesne": 1, "insan": 1, "mimari": 1, "yogun": 0},
    "mirza": {"manzara": 1, "nesne": 1, "insan": 1, "mimari": 1, "yogun": 0},
    "furkan": {"manzara": 1, "nesne": 1, "insan": 0, "mimari": 1, "yogun": 1},
    "berkay": {"manzara": 1, "nesne": 1, "insan": 1, "mimari": 1, "yogun": 0},
}
# Category -> mask kind every photo of that category must have.
REQUIRED_MASKS: dict[str, str] = {"nesne": "remove", "insan": "protect"}
MAX_SIDE = 800
MAX_OBJECT_WIDTH = 0.15  # nesne: object at most 15 % of the frame width
# A mask pixel counts as "grey" if it is neither near black nor near white.
GREY_LOW, GREY_HIGH = 16, 239
MAX_GREY_FRACTION = 0.01

IMAGE_RE = re.compile(r"^(?P<category>[a-z]+)_(?P<nn>\d{2})_(?P<person>[a-z]+)\.jpg$")
MASK_RE = re.compile(r"^(?P<stem>.+)_(?P<kind>remove|protect)\.png$")
IGNORED_FILE_NAMES = frozenset({".ds_store", "thumbs.db", "desktop.ini", ".gitkeep"})


@dataclass(frozen=True)
class Problem:
    """One finding: ``level`` is "error", "warning" or "info"; ``where`` a file path."""

    level: str
    where: str
    message: str


@dataclass
class Report:
    """All findings plus the per-person, per-category image counts."""

    problems: list[Problem] = field(default_factory=list)
    counts: dict[str, Counter] = field(default_factory=dict)
    n_images: int = 0
    n_masks: int = 0

    def add(self, level: str, where: str, message: str) -> None:
        """Record one finding."""
        self.problems.append(Problem(level, where, message))

    def of_level(self, level: str) -> list[Problem]:
        """Findings with the given level, in the order they were found."""
        return [p for p in self.problems if p.level == level]

    @property
    def ok(self) -> bool:
        """True when there is no error."""
        return not self.of_level("error")


def default_root() -> Path:
    """Repository root: the parent of the ``tools/`` folder holding this file."""
    return Path(__file__).resolve().parents[1]


def is_ignored(path: Path) -> bool:
    """True for OS clutter and placeholder files that the checks skip."""
    return path.name.lower() in IGNORED_FILE_NAMES or path.name.startswith("._")


def jpeg_has_exif(data: bytes) -> bool:
    """True if the JPEG ``data`` has an APP1 segment starting with ``Exif\\0``.

    Walks the marker segments from SOI up to the first SOS (start of scan), so bytes
    inside the compressed image data are never mistaken for a marker.
    """
    if data[:2] != b"\xff\xd8":
        return False
    pos = 2
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            return False  # corrupt stream; decoding will report it
        marker = data[pos + 1]
        if marker == 0xFF:  # fill byte
            pos += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:  # standalone markers
            pos += 2
            continue
        if marker in (0xDA, 0xD9):  # SOS / EOI: no more metadata segments
            return False
        length = int.from_bytes(data[pos + 2 : pos + 4], "big")
        if marker == 0xE1 and data[pos + 4 : pos + 9] == b"Exif\x00":
            return True
        pos += 2 + length
    return False


def image_size(path: Path) -> tuple[int, int]:
    """(width, height) of an image file; raises OSError if Pillow cannot read it."""
    with Image.open(path) as img:
        img.load()
        return img.size


def read_mask(path: Path) -> np.ndarray:
    """Mask file as uint8 (H, W) grayscale; raises OSError if Pillow cannot read it."""
    with Image.open(path) as img:
        return np.asarray(img.convert("L"))


def check_images(images_dir: Path, report: Report) -> dict[str, tuple[str, str, int, int]]:
    """Check names, size and EXIF; return {file name: (category, person, width, height)}."""
    images: dict[str, tuple[str, str, int, int]] = {}
    if not images_dir.is_dir():
        report.add("error", str(images_dir), "image folder does not exist")
        return images
    for path in sorted(images_dir.iterdir()):
        if is_ignored(path):
            continue
        where = f"images/{path.name}"
        match = IMAGE_RE.fullmatch(path.name)
        if not path.is_file() or match is None:
            report.add("error", where, "name is not <category>_<nn>_<person>.jpg")
            continue
        category, person = match["category"], match["person"]
        if category not in CATEGORIES:
            report.add("error", where, f"unknown category {category!r}")
            continue
        if person not in PEOPLE:
            report.add("error", where, f"unknown person {person!r}")
            continue
        try:
            width, height = image_size(path)
        except OSError as exc:
            report.add("error", where, f"cannot read image ({exc})")
            continue
        if max(width, height) > MAX_SIDE:
            report.add("error", where, f"long side is {max(width, height)} px (max {MAX_SIDE})")
        if jpeg_has_exif(path.read_bytes()):
            report.add("error", where, "contains EXIF metadata; re-run prepare_dataset.py")
        if height > width:
            report.add("info", where, f"portrait orientation ({width}x{height})")
        images[path.name] = (category, person, width, height)
    report.n_images = len(images)
    return images


def check_metadata(
    metadata_dir: Path, images: dict[str, tuple[str, str, int, int]], report: Report
) -> None:
    """Every image has one matching csv row in its person's file, every row an image."""
    rows_seen: Counter = Counter()
    if not metadata_dir.is_dir():
        report.add("error", str(metadata_dir), "metadata folder does not exist")
    else:
        for csv_path in sorted(metadata_dir.glob("*.csv")):
            where = f"metadata/{csv_path.name}"
            person = csv_path.stem
            if person not in PEOPLE:
                report.add("error", where, f"unknown person {person!r}")
                continue
            with csv_path.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if tuple(reader.fieldnames or ()) != COLUMNS:
                    report.add("error", where, f"header is not {','.join(COLUMNS)}")
                    continue
                for line, row in enumerate(reader, start=2):
                    name = row["file"]
                    loc = f"{where}:{line}"
                    rows_seen[name] += 1
                    if name not in images:
                        report.add("error", loc, f"row for {name} but no such image")
                        continue
                    category, img_person, width, height = images[name]
                    if img_person != person:
                        report.add("error", loc, f"{name} belongs in metadata/{img_person}.csv")
                    if row["category"] != category or row["person"] != img_person:
                        report.add(
                            "error",
                            loc,
                            f"category/person {row['category']}/{row['person']} "
                            f"do not match the name {name}",
                        )
                    if (row["width"], row["height"]) != (str(width), str(height)):
                        report.add(
                            "error",
                            loc,
                            f"size {row['width']}x{row['height']} but the image is "
                            f"{width}x{height}",
                        )
    for name, (_, person, _, _) in images.items():
        if rows_seen[name] == 0:
            report.add("error", f"images/{name}", f"no row in metadata/{person}.csv")
        elif rows_seen[name] > 1:
            report.add("error", f"images/{name}", f"{rows_seen[name]} metadata rows (expected 1)")


def check_counts(images: dict[str, tuple[str, str, int, int]], report: Report) -> None:
    """Compare per-person, per-category counts with ``EXPECTED_COUNTS``."""
    counts = {person: Counter() for person in PEOPLE}
    for category, person, _, _ in images.values():
        counts[person][category] += 1
    report.counts = counts
    for person in PEOPLE:
        for category in CATEGORIES:
            have, want = counts[person][category], EXPECTED_COUNTS[person][category]
            if have != want:
                report.add(
                    "error", f"{person}/{category}", f"{have} photo(s), the team table says {want}"
                )


def check_masks(
    masks_dir: Path, images: dict[str, tuple[str, str, int, int]], report: Report
) -> None:
    """Required masks exist; every mask matches an image, its size, and is binary."""
    present: set[tuple[str, str]] = set()
    if masks_dir.is_dir():
        for path in sorted(masks_dir.iterdir()):
            if is_ignored(path):
                continue
            where = f"masks/{path.name}"
            match = MASK_RE.fullmatch(path.name)
            if not path.is_file() or match is None:
                report.add("error", where, "name is not <image-stem>_remove.png or _protect.png")
                continue
            stem, kind = match["stem"], match["kind"]
            image_name = f"{stem}.jpg"
            if image_name not in images:
                report.add("error", where, f"no image {image_name}")
                continue
            present.add((stem, kind))
            report.n_masks += 1
            try:
                mask = read_mask(path)
            except OSError as exc:
                report.add("error", where, f"cannot read mask ({exc})")
                continue
            category, _, width, height = images[image_name]
            if mask.shape != (height, width):
                report.add(
                    "error",
                    where,
                    f"size {mask.shape[1]}x{mask.shape[0]} but the image is {width}x{height}",
                )
                continue
            grey = float(((mask >= GREY_LOW) & (mask <= GREY_HIGH)).mean())
            if grey > MAX_GREY_FRACTION:
                report.add("error", where, f"not binary: {grey:.1%} grey pixels (use 0 and 255)")
            marked = mask > 127
            if not marked.any():
                report.add("error", where, "mask is empty (no white pixel)")
                continue
            if category == "nesne" and kind == "remove":
                cols = np.flatnonzero(marked.any(axis=0))
                share = (cols[-1] - cols[0] + 1) / width
                if share > MAX_OBJECT_WIDTH:
                    report.add(
                        "warning",
                        where,
                        f"object spans {share:.0%} of the width (rule: at most "
                        f"{MAX_OBJECT_WIDTH:.0%}); framing issue, not a mask error",
                    )
    elif images:
        report.add("error", str(masks_dir), "mask folder does not exist")
    for name, (category, _, _, _) in images.items():
        kind = REQUIRED_MASKS.get(category)
        stem = name[: -len(".jpg")]
        if kind is not None and (stem, kind) not in present:
            report.add("error", f"images/{name}", f"{category} photo needs masks/{stem}_{kind}.png")


def check_dataset(root: Path) -> Report:
    """Run every check on ``root/data`` and return the report; never writes anything."""
    data = root / "data"
    report = Report()
    images = check_images(data / "images", report)
    check_metadata(data / "metadata", images, report)
    check_counts(images, report)
    check_masks(data / "masks", images, report)
    return report


def format_counts(report: Report) -> list[str]:
    """Markdown table of per-person, per-category counts with totals."""
    lines = [
        "| Person | " + " | ".join(CATEGORIES) + " | Total |",
        "|---|" + "---|" * (len(CATEGORIES) + 1),
    ]
    totals: Counter = Counter()
    for person in PEOPLE:
        counts = report.counts.get(person, Counter())
        totals.update(counts)
        cells = [str(counts[c]) if counts[c] else "–" for c in CATEGORIES]
        lines.append(
            f"| {person.capitalize()} | " + " | ".join(cells) + f" | {sum(counts.values())} |"
        )
    cells = [str(totals[c]) for c in CATEGORIES]
    lines.append("| Total | " + " | ".join(cells) + f" | {sum(totals.values())} |")
    return lines


def format_report(report: Report) -> str:
    """One line per finding, then a summary with the counts table."""
    lines = [
        f"{p.level.upper():7} {p.where}: {p.message}"
        for level in ("error", "warning", "info")
        for p in report.of_level(level)
    ]
    if lines:
        lines.append("")
    n_err, n_warn = len(report.of_level("error")), len(report.of_level("warning"))
    n_info = len(report.of_level("info"))
    lines.append(
        f"{report.n_images} image(s), {report.n_masks} mask(s): "
        f"{n_err} error(s), {n_warn} warning(s), {n_info} info."
    )
    lines.append("")
    lines.extend(format_counts(report))
    lines.append("")
    lines.append("Dataset OK." if report.ok else "Dataset has errors; see the lines above.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns 0 if there is no error, 1 otherwise."""
    parser = argparse.ArgumentParser(description="Check data/ against the dataset rules.")
    parser.add_argument(
        "--root", type=Path, default=None, help="repository root (default: parent of tools/)"
    )
    args = parser.parse_args(argv)
    report = check_dataset((args.root or default_root()).resolve())
    print(format_report(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
