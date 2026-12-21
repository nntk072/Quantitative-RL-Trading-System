"""Compare each final checkpoint's training-year replay with its validation and testing results."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections.abc import Sequence
from pathlib import Path

ARMS = (
    "price_only_m1",
    "setup_m1",
    "setup_mtf_masked_history",
    "setup_mtf_completed_history",
)


def read_comparison_rows(
    screens_dir: Path, stage_outcomes: Path
) -> list[dict[str, float | int | str]]:
    """Join the train-only screens of the final checkpoints with their stage outcomes.

    Args:
        screens_dir: Folder with one ``<key>.json`` train-only screen per final checkpoint.
        stage_outcomes: ``stage_outcomes.csv`` written by ``evaluation.reporting.stage_summary``.

    Returns:
        One row per checkpoint with the training-year, validation and testing return and trades.
    """
    with stage_outcomes.open(encoding="utf-8", newline="") as handle:
        stage = {(row["key"], row["stage"]): row for row in csv.DictReader(handle)}
    rows: list[dict[str, float | int | str]] = []
    for path in sorted(screens_dir.glob("*.json")):
        key = path.stem
        arm, seed = key.split("__seed")
        metrics = json.loads(path.read_text(encoding="utf-8"))["training_split"]["metrics"]
        validation = stage[(key, "validation")]
        testing = stage[(key, "testing")]
        rows.append(
            {
                "key": key,
                "arm": arm,
                "seed": int(seed),
                "in_sample_return_pct": metrics["total_return_pct"],
                "in_sample_trades": metrics["n_trades"],
                "in_sample_max_dd_pct": 100 * metrics["max_drawdown"],
                "in_sample_sessions": metrics["daily_return_count"],
                "validation_return_pct": float(validation["total_return_pct"]),
                "validation_trades": int(float(validation["n_trades"])),
                "testing_return_pct": float(testing["total_return_pct"]),
                "testing_trades": int(float(testing["n_trades"])),
            }
        )
    return rows


def summarise_by_arm(rows: Sequence[dict[str, float | int | str]]) -> list[str]:
    """Format one summary line per arm of the comparison rows.

    Args:
        rows: Rows from :func:`read_comparison_rows`.

    Returns:
        One text line per arm that has rows, in the order of :data:`ARMS`.
    """
    lines = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        if not group:
            continue
        mean = {
            field: statistics.fmean(float(row[field]) for row in group)
            for field in ("in_sample_return_pct", "validation_return_pct", "testing_return_pct")
        }
        positive = sum(float(row["in_sample_return_pct"]) > 0 for row in group)
        lines.append(
            f"{arm}: n={len(group)} training year {mean['in_sample_return_pct']:.2f}% "
            f"({positive} positive), validation {mean['validation_return_pct']:.2f}%, "
            f"testing {mean['testing_return_pct']:.2f}%"
        )
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Write the comparison table and print one summary line per arm.

    Args:
        argv: Command-line arguments without the program name; ``None`` reads ``sys.argv``.

    Returns:
        Process exit status, ``0`` on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("screens_dir", type=Path)
    parser.add_argument("stage_outcomes", type=Path)
    parser.add_argument("out_csv", type=Path)
    arguments = parser.parse_args(argv)
    rows = read_comparison_rows(arguments.screens_dir, arguments.stage_outcomes)
    arguments.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with arguments.out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("\n".join(summarise_by_arm(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
