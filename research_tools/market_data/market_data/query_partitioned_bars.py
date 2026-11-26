#!/usr/bin/env python3
"""Print manifest-resolved coverage and bar-gap views for one published partitioned bar dataset.

The dataset is resolved through its manifest only. ``--verify`` additionally checks every
partition's schema, row count, content hash and logical keys before any view is computed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from market_data.dataset_views import bar_gaps, coverage_by_day
from market_data.partitioned_bars import DatasetResolutionError, resolve_dataset, verify_dataset

NANOSECONDS_PER_MINUTE = 60 * 1_000_000_000


def build_report(
    dataset_root: Path,
    *,
    timeframe_minutes: int,
    start_date: str | None = None,
    end_date: str | None = None,
    verify: bool = False,
) -> dict[str, Any]:
    """Resolve a dataset and return its coverage and bar-gap views as plain values.

    Args:
        dataset_root: Published dataset directory named by its identity.
        timeframe_minutes: Native bar spacing in minutes, for example 1 for M1.
        start_date: Optional inclusive lower UTC date bound (YYYY-MM-DD) for coverage.
        end_date: Optional inclusive upper UTC date bound (YYYY-MM-DD) for coverage.
        verify: When true, verify every partition's content before computing views.

    Returns:
        A JSON-ready report with the identity, row count and both views.
    """
    dataset = resolve_dataset(dataset_root)
    if verify:
        verify_dataset(dataset)
    coverage = coverage_by_day(dataset, start_date=start_date, end_date=end_date)
    gaps = bar_gaps(dataset, timeframe_ns=timeframe_minutes * NANOSECONDS_PER_MINUTE)
    return {
        "identity": dataset.identity,
        "row_count": dataset.row_count,
        "content_verified": verify,
        "timeframe_minutes": timeframe_minutes,
        "coverage": coverage.to_pylist(),
        "gaps": gaps.to_pylist(),
    }


def main(argv: list[str] | None = None) -> int:
    """Run the query and print the report as JSON.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Zero on success, two when the dataset or the arguments are rejected.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="Published dataset directory (its identity).")
    parser.add_argument("--timeframe-minutes", type=int, required=True)
    parser.add_argument("--start-date", default=None, help="Inclusive UTC date, YYYY-MM-DD.")
    parser.add_argument("--end-date", default=None, help="Inclusive UTC date, YYYY-MM-DD.")
    parser.add_argument("--verify", action="store_true", help="Verify partition contents first.")
    args = parser.parse_args(argv)
    if args.timeframe_minutes <= 0:
        parser.error("--timeframe-minutes must be positive")
    try:
        report = build_report(
            args.dataset,
            timeframe_minutes=args.timeframe_minutes,
            start_date=args.start_date,
            end_date=args.end_date,
            verify=args.verify,
        )
    except (DatasetResolutionError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
