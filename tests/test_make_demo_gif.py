"""Tests for tools/make_demo_gif.py (small synthetic images only)."""

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from experiments import common
from seamcarving import object_removal

TOOL_PATH = Path(__file__).resolve().parent.parent / "tools" / "make_demo_gif.py"


def _import_tool():
    spec = importlib.util.spec_from_file_location("make_demo_gif", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mdg = _import_tool()

HEIGHT, WIDTH = 12, 16
BIG_WIDTH = 1000  # frame width limit above the image width: no downscaling
RED = np.array(mdg.SEAM_COLOR_BGR, dtype=np.uint8)


def make_image(height=HEIGHT, width=WIDTH, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 200, size=(height, width, 3), dtype=np.uint8)


def make_mask(height=HEIGHT, width=WIDTH):
    mask = np.zeros((height, width), dtype=bool)
    mask[4:7, 6:8] = True
    return mask


def image_part(frame):
    """Strip the caption strip from a finished frame."""
    return frame[: -mdg.CAPTION_HEIGHT]


def red_count(frame):
    return int(np.all(image_part(frame) == RED, axis=2).sum())


@pytest.mark.parametrize(
    ("n_steps", "n_frames", "expected"),
    [(5, 10, [0, 1, 2, 3, 4]), (10, 3, [0, 4, 9]), (1, 5, [0]), (0, 5, [])],
)
def test_sample_steps(n_steps, n_frames, expected):
    assert mdg.sample_steps(n_steps, n_frames) == expected


def test_pad_to_width_centres_on_white():
    img = np.zeros((3, 2, 3), dtype=np.uint8)
    padded = mdg.pad_to_width(img, 6)
    assert padded.shape == (3, 6, 3)
    assert np.all(padded[:, 2:4] == 0)
    assert np.all(padded[:, :2] == mdg.PAD_VALUE) and np.all(padded[:, 4:] == mdg.PAD_VALUE)


def test_pad_to_width_rejects_wider_image():
    with pytest.raises(ValueError):
        mdg.pad_to_width(np.zeros((3, 5, 3), dtype=np.uint8), 4)


def test_finish_frame_downscales_and_adds_caption():
    frame = mdg.finish_frame(make_image(40, 80), "x", width=40)
    assert frame.shape == (20 + mdg.CAPTION_HEIGHT, 40, 3)
    small = mdg.finish_frame(make_image(), "x", width=BIG_WIDTH)
    assert small.shape == (HEIGHT + mdg.CAPTION_HEIGHT, WIDTH, 3)


def test_shrink_frames_accumulate_seams_then_show_result():
    img = make_image()
    k, hold = 4, 2
    frames = mdg.shrink_frames(img, k, n_frames=10, hold=hold, width=BIG_WIDTH)
    assert len({f.shape for f in frames}) == 1
    seam_frames = frames[hold // 2 : hold // 2 + k]
    assert [red_count(f) for f in seam_frames] == [HEIGHT * (t + 1) for t in range(k)]
    assert all(f is frames[-1] for f in frames[-hold:])
    narrowed = image_part(frames[-1])
    assert np.all(narrowed[:, :2] == mdg.PAD_VALUE)  # (16 - 12) / 2 white columns each side


def test_removal_steps_match_remove_object():
    img, mask = make_image(), make_mask()
    steps = mdg.removal_steps(img, mask)
    expected = object_removal.remove_object(img, mask, restore_size=False)
    assert len(steps) - 1 == expected.n_seams
    assert np.array_equal(steps[0], img)
    assert np.array_equal(steps[-1], expected.image)


def test_removal_frames_end_with_restored_image():
    img, mask = make_image(), make_mask()
    hold = 2
    frames = mdg.removal_frames(img, mask, n_frames=5, hold=hold, width=BIG_WIDTH)
    assert len({f.shape for f in frames}) == 1
    restored = object_removal.remove_object(img, mask, restore_size=True).image
    assert np.array_equal(image_part(frames[-1]), restored)
    assert np.array_equal(image_part(frames[0]), img)
    assert not np.array_equal(image_part(frames[hold // 2]), img)  # mask overlay frame


def test_quantize_frames_keeps_unchanged_pixels_identical():
    base = make_image(seed=1)
    changed = base.copy()
    changed[0, 0] = (0, 0, 255)
    frames = mdg.quantize_frames([base, base, changed], colors=16)
    assert len(np.unique(np.vstack(frames).reshape(-1, 3), axis=0)) <= 16
    assert np.array_equal(frames[0][1:], frames[2][1:])


def _write_dataset(root: Path) -> None:
    images, masks = root / "images", root / "masks"
    images.mkdir()
    masks.mkdir()
    cv2.imwrite(str(images / mdg.SHRINK_IMAGE), make_image(20, 30))
    cv2.imwrite(str(images / mdg.REMOVAL_IMAGE), make_image(20, 30, seed=2))
    stem = Path(mdg.REMOVAL_IMAGE).stem
    cv2.imwrite(str(masks / f"{stem}_remove.png"), make_mask(20, 30).astype(np.uint8) * 255)


@pytest.fixture
def tiny_dataset(tmp_path, monkeypatch):
    _write_dataset(tmp_path)
    monkeypatch.setattr(common, "IMAGES_DIR", tmp_path / "images")
    monkeypatch.setattr(common, "MASKS_DIR", tmp_path / "masks")
    monkeypatch.setattr(common, "FIG_DIR", tmp_path / "figures")
    return tmp_path


def test_main_writes_both_gifs(tiny_dataset):
    assert mdg.main([]) == 0
    for name in ("demo_shrink.gif", "demo_object_removal.gif"):
        with Image.open(tiny_dataset / "figures" / name) as gif:
            assert gif.n_frames > 2


def test_main_only_and_missing_photo(tiny_dataset, capsys):
    (tiny_dataset / "images" / mdg.REMOVAL_IMAGE).unlink()
    assert mdg.main(["--only", "removal"]) == 0
    assert "skip removal demo" in capsys.readouterr().out
    assert not (tiny_dataset / "figures" / "demo_shrink.gif").exists()
