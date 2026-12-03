"""Command line interface: each command on small synthetic images in a temporary folder."""

import cv2
import numpy as np
import pytest

from seamcarving.cli import main

H, W = 12, 16


def write(path, img):
    """Write ``img`` with OpenCV and return the path as a string."""
    assert cv2.imwrite(str(path), img)
    return str(path)


def read(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert img is not None, f"{path} was not written"
    return img


@pytest.fixture
def image(tmp_path):
    rng = np.random.default_rng(0)
    return write(tmp_path / "in.png", rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8))


def mask_file(tmp_path, name, block, shape=(H, W)):
    """Write a black mask with a white ``block`` (tuple of slices); return its path."""
    mask = np.zeros(shape, dtype=np.uint8)
    mask[block] = 255
    return write(tmp_path / name, mask)


@pytest.mark.parametrize(
    ("opts", "size"),
    [
        (["--dw", "-4"], (H, W - 4)),
        (["--dw", "3"], (H, W + 3)),
        (["--dh", "-2", "--dw", "2"], (H - 2, W + 2)),
        (["--width", "10", "--height", "14"], (14, 10)),
        (["--dh", "-3", "--energy", "forward"], (H - 3, W)),
    ],
)
def test_resize_output_size(tmp_path, image, opts, size):
    out = tmp_path / "out.png"
    assert main(["resize", image, str(out), *opts]) == 0
    assert read(out).shape == (*size, 3)


def test_resize_with_protect_mask(tmp_path, image):
    protect = mask_file(tmp_path, "protect.png", (slice(None), slice(4, 8)))
    out = tmp_path / "out.png"
    assert main(["resize", image, str(out), "--dw", "-5", "--protect", protect]) == 0
    assert read(out).shape == (H, W - 5, 3)


def test_resize_missing_input(tmp_path, capsys):
    assert main(["resize", str(tmp_path / "nope.png"), str(tmp_path / "o.png"), "--dw", "-2"]) != 0
    err = capsys.readouterr().err
    assert "not found" in err
    assert "Traceback" not in err


def test_resize_undecodable_input(tmp_path, capsys):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    assert main(["resize", str(bad), str(tmp_path / "o.png"), "--dw", "-2"]) != 0
    assert "cannot read" in capsys.readouterr().err


def test_resize_protect_mask_size_mismatch(tmp_path, image, capsys):
    protect = mask_file(tmp_path, "p.png", (slice(None), slice(0, 2)), shape=(H, W + 1))
    out = tmp_path / "o.png"
    assert main(["resize", image, str(out), "--dw", "-2", "--protect", protect]) != 0
    assert "mask" in capsys.readouterr().err
    assert not out.exists()


def test_resize_width_and_dw_are_exclusive(tmp_path, image, capsys):
    assert main(["resize", image, str(tmp_path / "o.png"), "--width", "10", "--dw", "-2"]) != 0
    assert "not allowed with" in capsys.readouterr().err


def test_resize_height_and_dh_are_exclusive(tmp_path, image):
    assert main(["resize", image, str(tmp_path / "o.png"), "--height", "10", "--dh", "-2"]) != 0


@pytest.mark.parametrize("opts", [[], ["--dw", f"-{W}"], ["--width", "0"]])
def test_resize_bad_size(tmp_path, image, opts):
    assert main(["resize", image, str(tmp_path / "o.png"), *opts]) != 0


def test_resize_unknown_extension(tmp_path, image, capsys):
    assert main(["resize", image, str(tmp_path / "o.xyz"), "--dw", "-2"]) != 0
    assert "extension" in capsys.readouterr().err


def test_help_exits_zero(capsys):
    assert main(["resize", "--help"]) == 0
    assert "--dw" in capsys.readouterr().out
