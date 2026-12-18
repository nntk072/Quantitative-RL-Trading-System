"""Summarise per-stage outcomes of an experiment run across arms and seeds.

Each key of an experiment run writes ``evaluations/stages.json`` with one record per configured
stage. This module turns those records into one row per arm and stage, so the validation and
testing outcomes of every learned model are reported from the same artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median, stdev
from typing import Any


def arm_and_seed(key: str) -> tuple[str, int]:
    """Split an experiment key such as ``setup_m1__seed42`` into its arm and seed.

    Args:
        key: Experiment key written as ``<variant>__seed<integer>``.

    Returns:
        The variant name and the integer seed.

    Raises:
        ValueError: If the key does not end in ``__seed<integer>``.
    """
    variant, separator, seed_text = key.rpartition("__seed")
    if not separator or not variant or not seed_text.isdigit():
        raise ValueError(f"experiment key must end in __seed<integer>: {key!r}")
    return variant, int(seed_text)


def stage_outcome_rows(
    stages_by_key: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    """Flatten each key's stage records into one row per key and stage.

    Args:
        stages_by_key: Parsed ``stages.json`` records for each experiment key.

    Returns:
        One row per key and stage with the arm, seed, stage name and its metrics. A stage
        record without ``profit_factor`` (written before that field existed) yields ``None``.
    """
    rows: list[dict[str, Any]] = []
    for key, records in sorted(stages_by_key.items()):
        arm, seed = arm_and_seed(key)
        for record in records:
            rows.append(
                {
                    "key": key,
                    "arm": arm,
                    "seed": seed,
                    "stage": str(record["name"]),
                    "role": str(record["role"]),
                    "total_return_pct": float(record["total_return_pct"]),
                    "n_trades": int(record["n_trades"]),
                    "max_drawdown_pct": 100.0 * float(record["max_drawdown"]),
                    "profit_factor": _optional_float(record.get("profit_factor")),
                }
            )
    return rows


def summarise_stage(rows: Sequence[Mapping[str, Any]], stage: str) -> list[dict[str, Any]]:
    """Summarise one stage across seeds for every arm.

    Args:
        rows: Rows from :func:`stage_outcome_rows`.
        stage: Stage name to summarise, such as ``validation`` or ``testing``.

    Returns:
        One row per arm, sorted by arm name. The standard deviation is the sample standard
        deviation over seeds and is ``None`` for a single seed. Profit factor is summarised
        over the finite values only, and the number of undefined or missing values is reported.
    """
    by_arm: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        if row["stage"] == stage:
            by_arm.setdefault(str(row["arm"]), []).append(row)
    summaries: list[dict[str, Any]] = []
    for arm in sorted(by_arm):
        arm_rows = sorted(by_arm[arm], key=lambda row: int(row["seed"]))
        returns = [float(row["total_return_pct"]) for row in arm_rows]
        trades = [int(row["n_trades"]) for row in arm_rows]
        drawdowns = [float(row["max_drawdown_pct"]) for row in arm_rows]
        finite_pf = [
            float(row["profit_factor"])
            for row in arm_rows
            if row["profit_factor"] is not None and math.isfinite(float(row["profit_factor"]))
        ]
        summaries.append(
            {
                "arm": arm,
                "stage": stage,
                "seeds": len(arm_rows),
                "mean_return_pct": _mean(returns),
                "sd_return_pct": stdev(returns) if len(returns) > 1 else None,
                "min_return_pct": min(returns),
                "max_return_pct": max(returns),
                "positive_seeds": sum(1 for value in returns if value > 0.0),
                "trades_mean": _mean([float(value) for value in trades]),
                "trades_min": min(trades),
                "trades_max": max(trades),
                "max_drawdown_mean_pct": _mean(drawdowns),
                "profit_factor_median": median(finite_pf) if finite_pf else None,
                "profit_factor_finite_seeds": len(finite_pf),
                "profit_factor_missing_or_undefined_seeds": len(arm_rows) - len(finite_pf),
            }
        )
    return summaries


def _mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean of a non-empty sequence.

    Args:
        values: Non-empty sequence of numbers.

    Returns:
        The arithmetic mean.
    """
    return sum(values) / len(values)


def _optional_float(value: Any) -> float | None:
    """Return the value as a float, or ``None`` when it is absent.

    Args:
        value: Raw value from a stage record, or ``None``.

    Returns:
        The value as a float, or ``None``.
    """
    if value is None:
        return None
    return float(value)


def read_stage_records(run_root: Path) -> dict[str, list[dict[str, Any]]]:
    """Read every key's ``evaluations/stages.json`` under one experiment run root.

    Args:
        run_root: Experiment run output directory containing ``runs/attempts``.

    Returns:
        Stage records keyed by experiment key. Keys without a stages artifact are absent.
    """
    records: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(
        (run_root / "runs" / "attempts").glob("*/attempt1/*/*/evaluations/stages.json")
    ):
        key = path.parts[-6]
        payload = json.loads(path.read_text(encoding="utf-8"))
        records[key] = list(payload["stages"])
    return records


def write_stage_summary(run_root: Path, out_dir: Path) -> list[Path]:
    """Write the per-key stage rows and one per-arm summary CSV for each stage.

    Args:
        run_root: Experiment run output directory.
        out_dir: Directory that receives the CSV files.

    Returns:
        The paths written, in order: the per-key rows, then each stage summary.
    """
    rows = stage_outcome_rows(read_stage_records(run_root))
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [out_dir / "stage_outcomes.csv"]
    _write_csv(written[0], rows)
    for stage in sorted({str(row["stage"]) for row in rows}):
        path = out_dir / f"stage_summary_{stage}.csv"
        _write_csv(path, summarise_stage(rows, stage))
        written.append(path)
    return written


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write rows of equal key sets to a CSV file with a header line.

    Args:
        path: CSV file to write; an empty row list leaves an empty file.
        rows: Mappings sharing the same keys, written in the first row's key order.
    """
    with path.open("w", newline="", encoding="utf-8") as handle:
        if not rows:
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: summarise one experiment run's stage artifacts.

    Args:
        argv: Command-line arguments without the program name; ``None`` reads ``sys.argv``.

    Returns:
        Process exit status, ``0`` on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_root", type=Path, help="experiment run output directory")
    parser.add_argument("out_dir", type=Path, help="directory that receives the CSV files")
    arguments = parser.parse_args(argv)
    for path in write_stage_summary(arguments.run_root, arguments.out_dir):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
