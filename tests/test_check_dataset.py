"""Tests for tools/check_dataset.py on a tiny synthetic dataset in a temporary root."""

from __future__ import annotations

import csv
import importlib.util
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

_PATH = Path(__file__).resolve().parents[1] / "tools" / "check_dataset.py"
_SPEC = importlib.util.spec_from_file_location("check_dataset", _PATH)
chk = importlib.util.module_from_spec(_SPEC)
sys.modules["check_dataset"] = chk
_SPEC.loader.exec_module(chk)

H, W = 30, 40
COLUMNS = list(chk.COLUMNS)


def write_image(root: Path, name: str, h: int = H, w: int = W) -> Path:
    """Write a random JPEG (no EXIF, as prepare_dataset does) to data/images/<name>."""
    path = root / "data" / "images" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)
    assert cv2.imwrite(str(path), img)
    return path


def write_mask(root: Path, name: str, mask: np.ndarray) -> Path:
    """Write a uint8 (H, W) mask to data/masks/<name>."""
    path = root / "data" / "masks" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), mask)
    return path


def small_mask(h: int = H, w: int = W) -> np.ndarray:
    """0/255 mask with a 4-pixel-wide white block (10 % of W)."""
    mask = np.zeros((h, w), np.uint8)
    mask[10:20, 18:22] = 255
    return mask


def write_rows(root: Path, person: str, rows: list[tuple[str, int, int]]) -> None:
    """Write data/metadata/<person>.csv with one row per (file, width, height)."""
    path = root / "data" / "metadata" / f"{person}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for name, w, h in rows:
            category = name.split("_")[0]
            writer.writerow([name, category, person, f"{category}/x.jpg", w * 4, h * 4, w, h])


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A valid dataset: emre has manzara, nesne (+remove) and insan (+protect)."""
    expected = {p: dict.fromkeys(chk.CATEGORIES, 0) for p in chk.PEOPLE}
    expected["emre"].update(manzara=1, nesne=1, insan=1)
    monkeypatch.setattr(chk, "EXPECTED_COUNTS", expected)
    names = ["manzara_01_emre.jpg", "nesne_01_emre.jpg", "insan_01_emre.jpg"]
    for name in names:
        write_image(tmp_path, name)
    write_rows(tmp_path, "emre", [(n, W, H) for n in names])
    write_mask(tmp_path, "nesne_01_emre_remove.png", small_mask())
    write_mask(tmp_path, "insan_01_emre_protect.png", small_mask())
    return tmp_path


def messages(report, level: str = "error") -> list[str]:
    """``where: message`` strings of the findings with ``level``."""
    return [f"{p.where}: {p.message}" for p in report.of_level(level)]


def test_valid_dataset_passes(root: Path, capsys: pytest.CaptureFixture) -> None:
    report = chk.check_dataset(root)
    assert report.problems == []
    assert (report.n_images, report.n_masks) == (3, 2)
    assert chk.main(["--root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "Dataset OK." in out
    assert "| Emre | 1 | 1 | 1 | – | – | 3 |" in out


def test_bad_name_and_unknown_person(root: Path) -> None:
    write_image(root, "manzara_1_emre.jpg")
    write_image(root, "manzara_01_ali.jpg")
    errors = messages(chk.check_dataset(root))
    assert any("manzara_1_emre.jpg: name is not" in e for e in errors)
    assert any("unknown person 'ali'" in e for e in errors)


def test_long_side_over_limit(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(chk, "MAX_SIDE", 35)
    errors = messages(chk.check_dataset(root))
    assert len(errors) == 3 and all("long side is 40 px" in e for e in errors)


def test_exif_detected(root: Path) -> None:
    path = root / "data" / "images" / "manzara_01_emre.jpg"
    exif = Image.Exif()
    exif[0x010F] = "PhoneMaker"  # Make tag
    Image.new("RGB", (W, H)).save(path, exif=exif.tobytes())
    errors = messages(chk.check_dataset(root))
    assert errors == [
        "images/manzara_01_emre.jpg: contains EXIF metadata; re-run prepare_dataset.py"
    ]


def test_jpeg_has_exif_ignores_comment_and_scan_data() -> None:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "JPEG", comment=b"Exif\x00 in a comment")
    data = buf.getvalue()
    assert not chk.jpeg_has_exif(data)
    assert not chk.jpeg_has_exif(data[:-2] + b"\xff\xe1\x00\x08Exif\x00\x00" + data[-2:])
    assert not chk.jpeg_has_exif(b"\x89PNG")
    assert chk.jpeg_has_exif(data[:2] + b"\xff\xe1\x00\x08Exif\x00\x00" + data[2:])


def test_metadata_missing_extra_and_wrong_rows(root: Path) -> None:
    write_image(root, "mimari_01_emre.jpg")
    write_rows(
        root,
        "emre",
        [
            ("manzara_01_emre.jpg", W, H),
            ("nesne_01_emre.jpg", W + 1, H),
            ("insan_01_emre.jpg", W, H),
            ("yogun_01_emre.jpg", W, H),
        ],
    )
    write_rows(root, "ahsen", [("manzara_01_emre.jpg", W, H)])
    errors = messages(chk.check_dataset(root))
    assert "images/mimari_01_emre.jpg: no row in metadata/emre.csv" in errors
    assert any("yogun_01_emre.jpg but no such image" in e for e in errors)
    assert any("size 41x30 but the image is 40x30" in e for e in errors)
    assert any("belongs in metadata/emre.csv" in e for e in errors)
    assert "images/manzara_01_emre.jpg: 2 metadata rows (expected 1)" in errors


def test_counts_must_match_table(root: Path) -> None:
    (root / "data" / "images" / "manzara_01_emre.jpg").unlink()
    write_rows(root, "emre", [(n, W, H) for n in ("nesne_01_emre.jpg", "insan_01_emre.jpg")])
    report = chk.check_dataset(root)
    assert messages(report) == ["emre/manzara: 0 photo(s), the team table says 1"]
    assert not report.ok


def test_required_masks(root: Path) -> None:
    (root / "data" / "masks" / "nesne_01_emre_remove.png").unlink()
    (root / "data" / "masks" / "insan_01_emre_protect.png").unlink()
    errors = messages(chk.check_dataset(root))
    assert errors == [
        "images/insan_01_emre.jpg: insan photo needs masks/insan_01_emre_protect.png",
        "images/nesne_01_emre.jpg: nesne photo needs masks/nesne_01_emre_remove.png",
    ]


def test_bad_masks(root: Path) -> None:
    write_mask(root, "insan_01_emre_protect.png", small_mask(H, W + 2))
    grey = small_mask()
    grey[:, :10] = 128
    write_mask(root, "nesne_01_emre_remove.png", grey)
    write_mask(root, "manzara_01_emre_protect.png", np.zeros((H, W), np.uint8))
    write_mask(root, "yogun_01_emre_remove.png", small_mask())
    write_mask(root, "manzara_01_emre_mask.png", small_mask())
    errors = messages(chk.check_dataset(root))
    assert "masks/insan_01_emre_protect.png: size 42x30 but the image is 40x30" in errors
    assert any("nesne_01_emre_remove.png: not binary: 25.0% grey" in e for e in errors)
    assert "masks/manzara_01_emre_protect.png: mask is empty (no white pixel)" in errors
    assert "masks/yogun_01_emre_remove.png: no image yogun_01_emre.jpg" in errors
    assert any("manzara_01_emre_mask.png: name is not" in e for e in errors)


def test_wide_object_is_only_a_warning(root: Path) -> None:
    mask = np.zeros((H, W), np.uint8)
    mask[10:12, 5:20] = 255  # 15 of 40 columns = 38 %
    write_mask(root, "nesne_01_emre_remove.png", mask)
    report = chk.check_dataset(root)
    assert report.ok
    assert messages(report, "warning") == [
        (
            "masks/nesne_01_emre_remove.png: object spans 38% of the width (rule: at most 15%); "
            "framing issue, not a mask error"
        )
    ]


def test_portrait_is_info(root: Path, capsys: pytest.CaptureFixture) -> None:
    write_image(root, "manzara_01_emre.jpg", h=W, w=H)
    write_rows(
        root,
        "emre",
        [("manzara_01_emre.jpg", H, W), ("nesne_01_emre.jpg", W, H), ("insan_01_emre.jpg", W, H)],
    )
    report = chk.check_dataset(root)
    assert report.ok
    assert messages(report, "info") == ["images/manzara_01_emre.jpg: portrait orientation (30x40)"]


def test_main_exit_code_and_report(root: Path, capsys: pytest.CaptureFixture) -> None:
    (root / "data" / "masks" / "insan_01_emre_protect.png").unlink()
    assert chk.main(["--root", str(root)]) == 1
    out = capsys.readouterr().out
    assert out.startswith("ERROR   images/insan_01_emre.jpg: insan photo needs")
    assert "1 error(s), 0 warning(s), 0 info." in out
    assert "Dataset has errors" in out
