"""Aggregate RL run metrics and check the gate criteria.

Reads run reports under --runs-dir in either of two schemas:
  - ``metrics.json`` from ``scripts/train_rl.py`` — ``in_sample`` /
    ``out_of_sample`` blocks (also legacy flat top-level reports); or
  - ``training_log.json`` from ``training/runner/training.py`` — flat
    ``test_sharpe`` / ``test_max_dd`` / ``test_trades`` / ``test_return`` /
    ``test_breaches`` keys (the test-split metrics *are* the OOS block).

Prints a comparison table and evaluates, on the **out-of-sample** metrics
block only:
  - conditional Sharpe > 1.0 on the held-out test slice
  - zero kill-switch breaches

Example:
    python scripts/report_g3.py --runs-dir outputs --sharpe-threshold 1.0
    python scripts/report_g3.py --runs-dir outputs/rl_runs --sharpe-threshold 1.0
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Returns:
        An ``argparse.Namespace`` with ``runs_dir`` (default ``"outputs/rl_runs"``),
        the base directory holding ``*/metrics.json`` or ``*/training_log.json``
        run reports, and ``sharpe_threshold`` (float, default ``1.0``).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-dir",
        default="outputs/rl_runs",
        help="Base dir containing either */metrics.json (scripts/train_rl.py) "
        "or */training_log.json (training/runner/training.py) run reports",
    )
    parser.add_argument("--sharpe-threshold", type=float, default=1.0)
    return parser.parse_args()


def iter_reports(runs_dir: Path) -> list[tuple[Path, dict[str, object]]]:
    """Return (run_dir, report) for every run under *runs_dir*.

    Prefers ``metrics.json`` when a run dir contains both (the richer,
    in/out-of-sample schema); falls back to flat ``training_log.json``.

    Args:
        runs_dir: Directory whose immediate subdirectories are run directories. A
            path that is not a directory yields an empty list.

    Returns:
        A list of ``(run_dir, report)`` tuples, sorted by run directory name. Each
        report is the parsed JSON of the preferred file. Run directories with
        neither file are skipped.
    """
    found: list[tuple[Path, dict[str, object]]] = []
    if not runs_dir.is_dir():
        return found
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        metrics = run_dir / "metrics.json"
        legacy = run_dir / "training_log.json"
        if metrics.is_file():
            found.append((run_dir, json.loads(metrics.read_text())))
        elif legacy.is_file():
            found.append((run_dir, json.loads(legacy.read_text())))
    return found


def _is_flat_log(run_dir: Path) -> bool:
    """True when the run dir holds only the flat ``training_log.json`` shape."""
    return (run_dir / "training_log.json").is_file() and not (run_dir / "metrics.json").is_file()


def _oos(report: dict[str, Any], *, is_flat_log: bool) -> dict[str, Any]:
    """Extract the out-of-sample metrics block from either schema.

    For the flat ``training_log.json`` shape the test-split metric keys
    (``test_sharpe`` etc.) *are* the OOS block; legacy metrics.json reports
    with only a top-level ``sharpe`` key fall back to the whole report.
    """
    if not is_flat_log:
        oos = report.get("out_of_sample")
        return oos if isinstance(oos, dict) else report
    return {
        "sharpe": report.get("test_sharpe"),
        "max_drawdown": report.get("test_max_dd"),
        "breach_count": report.get("test_breaches"),
        "n_trades": report.get("test_trades"),
    }


def _finite_metric(metrics: dict[str, Any], name: str) -> float | None:
    """Return one finite recorded metric, preserving missing values as N/A."""
    value = metrics.get(name)
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _display(value: float | None, precision: int) -> str:
    """Format a recorded metric or render unavailable/non-finite data as N/A."""
    return "N/A" if value is None else f"{value:.{precision}f}"


def main() -> None:
    """Load all run reports, print a table and evaluate the gate.

    Raises:
        SystemExit: If no ``metrics.json`` or ``training_log.json`` is found under the runs
            directory.
    """
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    reports = iter_reports(runs_dir)
    if not reports:
        raise SystemExit(f"no metrics.json or training_log.json found under {runs_dir}")

    rows: list[dict[str, Any]] = []
    for run_dir, report in reports:
        is_flat = _is_flat_log(run_dir)
        name = str(report.get("run_name", run_dir.name))
        rows.append(
            {
                "name": name,
                "algo": str(report.get("algo", name.split("_")[0] if "_" in name else "?")),
                "arch": str(report.get("arch", name.split("_")[1] if "_" in name else "?")),
                "vae": "_vae1" in name,
                "oos": _oos(report, is_flat_log=is_flat),
            }
        )

    header = (
        f"{'run':32} {'algo':5} {'arch':12} {'vae':4} {'oos_shr':>8} {'oos_mdd':>8} {'brch':>5}"
    )
    print(header)
    print("-" * len(header))
    conditional_passes: list[bool] = []
    required_metrics_present = True
    observed_sharpes: list[float] = []
    for r in rows:
        name, oos = str(r["name"]), r["oos"]
        sharpe = _finite_metric(oos, "sharpe")
        mdd = _finite_metric(oos, "max_drawdown")
        breach_value = _finite_metric(oos, "breach_count")
        breach = None if breach_value is None else int(breach_value)
        required_metrics_present &= sharpe is not None and mdd is not None and breach is not None
        if sharpe is not None:
            observed_sharpes.append(sharpe)
        print(
            f"{name:32} {r['algo']:5} {r['arch']:12} "
            f"{'yes' if r['vae'] else 'no':4} {_display(sharpe, 3):>8} "
            f"{_display(mdd, 4):>8} {'N/A' if breach is None else f'{breach:d}':>5}"
        )
        if r["vae"]:
            conditional_passes.append(
                sharpe is not None
                and breach is not None
                and sharpe > args.sharpe_threshold
                and breach == 0
            )

    best_sharpe = max(observed_sharpes) if observed_sharpes else None
    any_breach = any(
        (breach_count_value := _finite_metric(r["oos"], "breach_count")) is not None
        and breach_count_value > 0
        for r in rows
    )
    g3 = (
        bool(conditional_passes)
        and required_metrics_present
        and not any_breach
        and best_sharpe is not None
        and best_sharpe > args.sharpe_threshold
    )
    print("-" * len(header))
    verdict = "PASS" if g3 else "NOT PASSED"
    print(
        f"Gate G3 ({verdict}, out-of-sample): best Sharpe {_display(best_sharpe, 3)} "
        f"(threshold {args.sharpe_threshold}), breaches={'yes' if any_breach else 'no'}"
    )


if __name__ == "__main__":
    main()
