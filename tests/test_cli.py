"""Command line interface: each command on small synthetic images in a temporary folder."""

import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import seamcarving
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


def object_scene(tmp_path):
    """Flat background, a textured object and a protected block; returns (image, mask, protect)."""
    rng = np.random.default_rng(1)
    img = np.full((H, W, 3), 128, dtype=np.uint8)
    img[3:9, 6:9] = rng.integers(0, 256, size=(6, 3, 3), dtype=np.uint8)
    img[2:10, 12:14] = 255
    image = write(tmp_path / "scene.png", img)
    mask = mask_file(tmp_path, "remove.png", (slice(3, 9), slice(6, 9)))
    protect = mask_file(tmp_path, "protect.png", (slice(2, 10), slice(12, 14)))
    return image, mask, protect


@pytest.mark.parametrize(("opts", "size"), [([], (H, W)), (["--no-restore"], (H, W - 3))])
def test_remove_output_size(tmp_path, opts, size):
    image, mask, protect = object_scene(tmp_path)
    out = tmp_path / "out.png"
    assert main(["remove", image, mask, str(out), "--protect", protect, *opts]) == 0
    assert read(out).shape == (*size, 3)


def test_remove_mask_size_mismatch(tmp_path, image, capsys):
    mask = mask_file(tmp_path, "m.png", (slice(0, 2), slice(0, 2)), shape=(H + 1, W))
    out = tmp_path / "o.png"
    assert main(["remove", image, mask, str(out)]) != 0
    err = capsys.readouterr().err
    assert "mask" in err and "Traceback" not in err
    assert not out.exists()


def test_remove_missing_mask(tmp_path, image):
    assert main(["remove", image, str(tmp_path / "none.png"), str(tmp_path / "o.png")]) != 0


def test_remove_empty_mask(tmp_path, image, capsys):
    mask = mask_file(tmp_path, "m.png", (slice(0, 0), slice(0, 0)))
    assert main(["remove", image, mask, str(tmp_path / "o.png")]) != 0
    assert "no pixel" in capsys.readouterr().err


@pytest.mark.parametrize("method", ["sobel", "laplacian"])
def test_energy_writes_grey_map(tmp_path, image, method):
    out = tmp_path / "energy.png"
    assert main(["energy", image, str(out), "--method", method]) == 0
    energy = read(out)
    assert energy.shape == (H, W)
    assert energy.dtype == np.uint8
    assert energy.max() == 255


def test_energy_unknown_method(tmp_path, image):
    assert main(["energy", image, str(tmp_path / "e.png"), "--method", "magic"]) != 0


@pytest.mark.parametrize("dw", ["-3", "3"])
def test_seams_draws_k_red_pixels_per_row(tmp_path, dw):
    # A grey ramp has no pure red pixel, so the red ones are exactly the drawn seams.
    img = np.repeat(np.linspace(0, 200, W, dtype=np.uint8)[None, :, None], H, axis=0)
    image = write(tmp_path / "ramp.png", np.repeat(img, 3, axis=2))
    out = tmp_path / "seams.png"
    assert main(["seams", image, str(out), "--dw", dw]) == 0
    drawn = read(out)
    assert drawn.shape == (H, W, 3)
    red = np.all(drawn == (0, 0, 255), axis=2)
    np.testing.assert_array_equal(red.sum(axis=1), np.full(H, 3))


@pytest.mark.parametrize("dw", ["0", str(W), str(-W)])
def test_seams_bad_count(tmp_path, image, dw, capsys):
    assert main(["seams", image, str(tmp_path / "s.png"), "--dw", dw]) != 0
    assert "--dw" in capsys.readouterr().err


def test_seams_requires_dw(tmp_path, image):
    assert main(["seams", image, str(tmp_path / "s.png")]) != 0


def test_python_dash_m_entry_point(tmp_path, image):
    """``python -m seamcarving`` runs main() and passes its exit code to the shell."""
    root = str(Path(seamcarving.__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": root}
    run = [sys.executable, "-m", "seamcarving", "energy", image]
    opts = {"env": env, "capture_output": True, "text": True}
    ok = subprocess.run([*run, str(tmp_path / "e.png")], check=False, **opts)
    assert ok.returncode == 0, ok.stderr
    assert read(tmp_path / "e.png").shape == (H, W)
    bad = subprocess.run([*run, str(tmp_path / "e.xyz")], check=False, **opts)
    assert bad.returncode == 1
    assert bad.stderr.startswith("error:")
