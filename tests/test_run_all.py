"""Tests for experiments.run_all with fake experiment modules in a temporary package."""

import importlib
import os
import textwrap
import warnings
from types import SimpleNamespace

import matplotlib
import pytest

from experiments import common, run_all

PASS = """
    import numpy as np
    from experiments import common

    def main():
        log("{key}")
        common.save_figure("{key}_fig", np.zeros((2, 2), np.uint8))
"""
PASS_TABLE = """
    from experiments import common

    def main():
        log("{key}")
        common.save_table("{key}_table", [(1,)], ("a",))
"""
SILENT = """
    def main():
        log("{key}")
        print("no photos for {key}, skipping")
"""
RAISE = """
    def main():
        log("{key}")
        raise RuntimeError("boom in {key}")
"""
BAD_IMPORT = """
    import module_that_does_not_exist_xyz

    def main():
        log("{key}")
"""
EXIT_OK = """
    import sys
    import numpy as np
    from experiments import common

    def main():
        log("{key}")
        common.save_figure("{key}_fig", np.zeros((2, 2), np.uint8))
        sys.exit(0)
"""
EXIT_ERR = """
    import sys

    def main():
        log("{key}")
        sys.exit(3)
"""
OTHER_PREFIX = """
    import numpy as np
    from experiments import common

    def main():
        log("{key}")
        common.save_figure("dataset_overview", np.zeros((2, 2), np.uint8))
        common.save_figure("d9_not_{key}", np.zeros((2, 2), np.uint8))
"""
PLOT = """
    import matplotlib.pyplot as plt
    import numpy as np
    from experiments import common

    def main():
        log("{key}")
        fig, ax = plt.subplots()
        ax.plot([0, 1], [1, 0])
        fig.canvas.draw()
        plt.show()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        common.save_figure("{key}_plot", rgba[..., [2, 1, 0, 3]])
"""


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """A fresh fake experiments package; results go to temporary folders."""
    name = f"fake_experiments_{tmp_path.name.replace('-', '_')}"
    root = tmp_path / "pkgs"
    package = root / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    log_path = tmp_path / "log.txt"
    log_path.write_text("")
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setattr(run_all, "PACKAGE", name)
    monkeypatch.setattr(common, "FIG_DIR", tmp_path / "figures")
    monkeypatch.setattr(common, "TABLE_DIR", tmp_path / "tables")
    monkeypatch.setenv("MPLBACKEND", "Agg")

    def write(key, template):
        module = dict(run_all.EXPERIMENTS)[key]
        header = (
            "def log(key):\n"
            f"    with open({str(log_path)!r}, 'a') as f:\n"
            "        f.write(key + '\\n')\n"
        )
        body = textwrap.dedent(template.format(key=key))
        (package / f"{module}.py").write_text(header + body)
        importlib.invalidate_caches()

    def calls():
        return log_path.read_text().split()

    return SimpleNamespace(write=write, calls=calls, figures=tmp_path / "figures")


def statuses(results):
    return {r.key: r.status for r in results}


def test_experiment_list_matches_ownership_table():
    assert run_all.PACKAGE == "experiments"
    assert run_all.EXPERIMENTS == (
        ("d1", "d1_energy_operators"),
        ("d2", "d2_shrink"),
        ("d3", "d3_energy_preservation"),
        ("d4", "d4_enlarge"),
        ("d5", "d5_object_removal"),
        ("d6", "d6_runtime"),
        ("d7", "d7_limits"),
        ("d8", "d8_noise"),
    )


def test_runs_in_order_and_isolates_failures(fake, capsys):
    for key, template in [
        ("d1", PASS),
        ("d2", SILENT),
        ("d3", RAISE),
        ("d4", BAD_IMPORT),
        ("d6", PASS_TABLE),
        ("d7", EXIT_OK),
        ("d8", EXIT_ERR),
    ]:
        fake.write(key, template)  # d5 is not written: missing
    results = run_all.run()
    assert [r.key for r in results] == [f"d{i}" for i in range(1, 9)]
    assert fake.calls() == ["d1", "d2", "d3", "d6", "d7", "d8"]
    assert statuses(results) == {
        "d1": "passed",
        "d2": "no-output",
        "d3": "failed",
        "d4": "failed",
        "d5": "missing",
        "d6": "passed",
        "d7": "passed",
        "d8": "failed",
    }
    by_key = {r.key: r for r in results}
    assert by_key["d3"].note == "RuntimeError: boom in d3"
    assert "module_that_does_not_exist_xyz" in by_key["d4"].note
    assert by_key["d5"].seconds == 0.0 and by_key["d5"].outputs == 0
    assert by_key["d1"].outputs == 1 and by_key["d6"].outputs == 1
    err = capsys.readouterr().err
    assert "Traceback" in err and "boom in d3" in err


def test_only_runs_selection_in_d_order(fake, capsys):
    for key in ("d2", "d5", "d6"):
        fake.write(key, PASS)
    assert run_all.main(["--only", "d6", "D2"]) == 0
    assert fake.calls() == ["d2", "d6"]
    out = capsys.readouterr().out
    assert "=== d2 (d2_shrink) ===" in out and "d5" not in out


def test_invalid_only_is_a_usage_error(fake, capsys):
    with pytest.raises(SystemExit) as info:
        run_all.main(["--only", "d9"])
    assert info.value.code == 2
    assert "invalid choice: 'd9'" in capsys.readouterr().err
    assert fake.calls() == []


@pytest.mark.parametrize(
    ("templates", "strict", "code"),
    [
        ({"d1": PASS}, False, 0),
        ({"d1": PASS}, True, 0),
        ({"d1": PASS, "d2": RAISE}, False, 1),
        ({"d1": PASS, "d2": EXIT_ERR}, False, 1),
        ({}, False, 0),  # d1 missing
        ({}, True, 1),
        ({"d1": SILENT}, False, 0),
        ({"d1": SILENT}, True, 1),
    ],
)
def test_exit_code(fake, capsys, templates, strict, code):
    for key, template in templates.items():
        fake.write(key, template)
    argv = ["--only", *(templates or ["d1"])] + (["--strict"] if strict else [])
    assert run_all.main(argv) == code


def test_outputs_counted_by_prefix_and_change(fake):
    fake.write("d1", OTHER_PREFIX)
    assert statuses(run_all.run(["d1"])) == {"d1": "no-output"}

    fake.figures.mkdir(parents=True, exist_ok=True)
    untouched = fake.figures / "d2_old.png"
    untouched.write_bytes(b"old")
    fake.write("d2", SILENT)
    assert statuses(run_all.run(["d2"])) == {"d2": "no-output"}

    existing = fake.figures / "d3_fig.png"
    existing.write_bytes(b"stale")
    os.utime(existing, ns=(0, 0))
    fake.write("d3", PASS)
    [result] = run_all.run(["d3"])
    assert (result.status, result.outputs) == ("passed", 1)


def test_summary_table_and_headless_backend(fake, capsys):
    fake.write("d1", PLOT)
    fake.write("d2", RAISE)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # plt.show() under Agg must not even warn
        assert run_all.main(["--only", "d1", "d2", "d3"]) == 1
    assert matplotlib.get_backend().lower() == "agg"
    assert os.environ["MPLBACKEND"] == "Agg"
    assert (fake.figures / "d1_plot.png").is_file()
    lines = capsys.readouterr().out.splitlines()
    start = lines.index(next(line for line in lines if line.startswith("exp ")))
    header, d1, d2, d3, totals = lines[start : start + 5]
    assert header.split()[:5] == ["exp", "module", "status", "seconds", "outputs"]
    assert d1.split()[:3] == ["d1", "d1_energy_operators", "passed"]
    assert d2.split()[:3] == ["d2", "d2_shrink", "failed"]
    assert d3.split()[:5] == ["d3", "d3_energy_preservation", "missing", "-", "-"]
    assert totals.startswith("1 passed, 0 no-output, 1 failed, 1 missing; total ")
