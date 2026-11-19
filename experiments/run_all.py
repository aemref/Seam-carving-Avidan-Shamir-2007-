"""Run the experiment scripts D1-D8 in order and report status and time for each. Owner: Emre.

    python -m experiments.run_all                 # all eight experiments
    python -m experiments.run_all --only d2 d5    # a subset, still run in D order
    python -m experiments.run_all --strict        # also fail on missing or no-output experiments

Each experiment module has an argument-free ``main()``. One experiment's error never stops the
others. Status of an experiment:

- ``passed``: ``main()`` returned and wrote or updated at least one ``dN_*`` file in
  ``results/figures/`` or ``results/tables/``.
- ``no-output``: ``main()`` returned but wrote nothing, e.g. all its photos or masks are missing
  and it skipped every part (the scripts print what they skipped).
- ``failed``: ``main()`` (or the module's import) raised an exception.
- ``missing``: the module file does not exist yet.

Exit code: 1 if any experiment failed, 0 otherwise. With ``--strict``, missing and no-output
experiments also give 1. Invalid arguments give 2 (argparse).
"""

import argparse
import importlib
import os
import sys
import time
import traceback
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from experiments import common

PACKAGE = "experiments"
EXPERIMENTS = (
    ("d1", "d1_energy_operators"),
    ("d2", "d2_shrink"),
    ("d3", "d3_energy_preservation"),
    ("d4", "d4_enlarge"),
    ("d5", "d5_object_removal"),
    ("d6", "d6_runtime"),
    ("d7", "d7_limits"),
    ("d8", "d8_noise"),
)

PASSED, NO_OUTPUT, FAILED, MISSING = "passed", "no-output", "failed", "missing"


@dataclass(frozen=True)
class Result:
    """Outcome of one experiment run."""

    key: str  # "d1" .. "d8"
    module: str  # module name inside PACKAGE, e.g. "d2_shrink"
    status: str  # PASSED | NO_OUTPUT | FAILED | MISSING
    seconds: float  # wall time of import + main(); 0.0 when missing
    outputs: int  # dN_* files written or updated under FIG_DIR and TABLE_DIR
    note: str  # one-line detail for the summary table


def use_headless_backend() -> None:
    """Make Matplotlib render off-screen so no experiment opens a window."""
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib

    matplotlib.use("Agg", force=True)
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")


def _output_state(key: str) -> dict[Path, tuple[int, int]]:
    """Map each ``<key>_*`` file in FIG_DIR and TABLE_DIR to its (mtime_ns, size)."""
    state = {}
    for folder in (Path(common.FIG_DIR), Path(common.TABLE_DIR)):
        if not folder.is_dir():
            continue
        for path in folder.iterdir():
            if path.name.startswith(f"{key}_") and path.is_file():
                stat = path.stat()
                state[path] = (stat.st_mtime_ns, stat.st_size)
    return state


def _close_figures() -> None:
    pyplot = sys.modules.get("matplotlib.pyplot")
    if pyplot is not None:
        pyplot.close("all")


def _one_line(exc: BaseException, limit: int = 70) -> str:
    text = f"{type(exc).__name__}: {exc}".splitlines()[0]
    return text if len(text) <= limit else text[: limit - 3] + "..."


def run_experiment(key: str, module: str) -> Result:
    """Import ``PACKAGE.<module>`` and call its ``main()``; never raises except on Ctrl+C."""
    full_name = f"{PACKAGE}.{module}"
    before = _output_state(key)
    start = time.perf_counter()
    try:
        mod = importlib.import_module(full_name)
        mod.main()
    except ModuleNotFoundError as exc:
        if exc.name != full_name:  # the module exists but one of its imports is missing
            return _failure(key, module, start, before, exc)
        return Result(key, module, MISSING, 0.0, 0, f"{full_name} not found")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            return _failure(key, module, start, before, exc)
    except Exception as exc:  # noqa: BLE001 - isolate experiments; traceback is printed
        return _failure(key, module, start, before, exc)
    finally:
        _close_figures()
    seconds = time.perf_counter() - start
    outputs = _count_changed(key, before)
    if outputs == 0:
        note = f"main() wrote no {key}_* file"
        return Result(key, module, NO_OUTPUT, seconds, 0, note)
    return Result(key, module, PASSED, seconds, outputs, f"{outputs} file(s) written")


def _count_changed(key: str, before: dict[Path, tuple[int, int]]) -> int:
    after = _output_state(key)
    return sum(1 for path, state in after.items() if before.get(path) != state)


def _failure(
    key: str, module: str, start: float, before: dict[Path, tuple[int, int]], exc: BaseException
) -> Result:
    seconds = time.perf_counter() - start
    sys.stdout.flush()
    traceback.print_exception(exc)
    sys.stderr.flush()
    return Result(key, module, FAILED, seconds, _count_changed(key, before), _one_line(exc))


def run(keys: Sequence[str] | None = None) -> list[Result]:
    """Run the selected experiments (all when ``keys`` is None) in D order, printing progress."""
    selected = [(k, m) for k, m in EXPERIMENTS if keys is None or k in keys]
    results = []
    for key, module in selected:
        print(f"=== {key} ({module}) ===", flush=True)
        result = run_experiment(key, module)
        timing = "" if result.status == MISSING else f" in {result.seconds:.1f} s"
        print(f"--- {key}: {result.status}{timing} ({result.note})", flush=True)
        results.append(result)
    return results


def format_summary(results: Sequence[Result]) -> str:
    """Return a plain-text table: experiment, module, status, seconds, outputs, note."""
    header = ("exp", "module", "status", "seconds", "outputs", "note")
    rows = [
        (
            r.key,
            r.module,
            r.status,
            "-" if r.status == MISSING else f"{r.seconds:.1f}",
            "-" if r.status == MISSING else str(r.outputs),
            r.note,
        )
        for r in results
    ]
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header) - 1)]
    lines = []
    for row in [header, *rows]:
        cells = [cell.ljust(width) for cell, width in zip(row[:-1], widths, strict=True)]
        lines.append("  ".join([*cells, row[-1]]).rstrip())
    counts = {s: sum(r.status == s for r in results) for s in (PASSED, NO_OUTPUT, FAILED, MISSING)}
    total = sum(r.seconds for r in results)
    lines.append(", ".join(f"{n} {s}" for s, n in counts.items()) + f"; total {total:.1f} s")
    return "\n".join(lines)


def exit_code(results: Sequence[Result], strict: bool = False) -> int:
    """1 if any experiment failed (or, with ``strict``, did not pass); otherwise 0."""
    bad = {FAILED, NO_OUTPUT, MISSING} if strict else {FAILED}
    return int(any(r.status in bad for r in results))


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, run the experiments, print the summary and return the exit code."""
    keys = [k for k, _ in EXPERIMENTS]
    parser = argparse.ArgumentParser(
        prog="python -m experiments.run_all",
        description="Run the experiment scripts D1-D8 and report status and time.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        type=str.lower,
        choices=keys,
        metavar="dN",
        help=f"run only these experiments ({', '.join(keys)})",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="also exit with 1 when an experiment is missing or writes no output",
    )
    args = parser.parse_args(argv)
    use_headless_backend()
    results = run(args.only)
    print()
    print(format_summary(results))
    return exit_code(results, strict=args.strict)


if __name__ == "__main__":
    sys.exit(main())
