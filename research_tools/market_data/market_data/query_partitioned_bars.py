#!/usr/bin/env python3
"""Print manifest-resolved views for one published partitioned dataset.

The dataset is resolved through its manifest only. ``--verify`` additionally checks every
partition's schema, row count, content hash and logical keys before any view is computed.
``--engine duckdb`` computes the same views with DuckDB over an in-memory read model, so no
database file is written. Bar datasets report coverage and bar gaps, quote datasets report coverage
and quote quality, and feature datasets report coverage and feature coverage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]

from market_data import dataset_sql as sql
from market_data.dataset_views import (
    bar_gaps,
    coverage_by_day,
    feature_coverage_by_day,
    quote_quality_by_day,
)
from market_data.partitioned_bars import (
    DatasetResolutionError,
    ResolvedDataset,
    resolve_dataset,
    verify_dataset,
)

NANOSECONDS_PER_MINUTE = 60 * 1_000_000_000
ENGINES = ("arrow", "duckdb")


def _views(
    dataset: ResolvedDataset,
    *,
    engine: str,
    timeframe_minutes: int | None,
    start_date: str | None,
    end_date: str | None,
) -> dict[str, pa.Table]:
    """Compute the views for one event kind with the chosen engine.

    Args:
        dataset: Resolved dataset.
        engine: ``arrow`` or ``duckdb``.
        timeframe_minutes: Native bar spacing in minutes; required for bar datasets.
        start_date: Optional inclusive lower UTC date bound (YYYY-MM-DD) for the day views.
        end_date: Optional inclusive upper UTC date bound (YYYY-MM-DD) for the day views.

    Returns:
        View tables keyed by report name; ``coverage`` is always present.

    Raises:
        ValueError: When the event kind has no view or a bar dataset lacks a timeframe.
    """
    kind = dataset.event_kind
    if kind not in {"bar", "quote", "feature"}:
        raise ValueError(f"no query views for event_kind {kind!r}")
    if kind == "bar" and timeframe_minutes is None:
        raise ValueError("--timeframe-minutes is required for bar datasets")
    timeframe_ns = (timeframe_minutes or 0) * NANOSECONDS_PER_MINUTE
    if engine == "arrow":
        views: dict[str, pa.Table] = {
            "coverage": coverage_by_day(dataset, start_date=start_date, end_date=end_date)
        }
        if kind == "bar":
            views["gaps"] = bar_gaps(dataset, timeframe_ns=timeframe_ns)
        elif kind == "quote":
            views["quote_quality"] = quote_quality_by_day(
                dataset, start_date=start_date, end_date=end_date
            )
        else:
            views["feature_coverage"] = feature_coverage_by_day(
                dataset, start_date=start_date, end_date=end_date
            )
        return views
    con = sql.open_ephemeral_read_model([dataset])
    try:
        views = {
            "coverage": sql.coverage_by_day_sql(
                con, dataset.identity, start_date=start_date, end_date=end_date
            )
        }
        if kind == "bar":
            views["gaps"] = sql.bar_gaps_sql(con, dataset, timeframe_ns=timeframe_ns)
        elif kind == "quote":
            views["quote_quality"] = sql.quote_quality_by_day_sql(
                con, dataset, start_date=start_date, end_date=end_date
            )
        else:
            views["feature_coverage"] = sql.feature_coverage_by_day_sql(
                con, dataset, start_date=start_date, end_date=end_date
            )
        return views
    finally:
        con.close()


def build_report(
    dataset_root: Path,
    *,
    timeframe_minutes: int | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    verify: bool = False,
    engine: str = "arrow",
) -> dict[str, Any]:
    """Resolve a dataset and return its views as plain values.

    Args:
        dataset_root: Published dataset directory named by its identity.
        timeframe_minutes: Native bar spacing in minutes, for example 1 for M1; bar datasets only.
        start_date: Optional inclusive lower UTC date bound (YYYY-MM-DD) for the day views.
        end_date: Optional inclusive upper UTC date bound (YYYY-MM-DD) for the day views.
        verify: When true, verify every partition's content before computing views.
        engine: ``arrow`` for the Arrow views or ``duckdb`` for the DuckDB views.

    Returns:
        A JSON-ready report with the identity, row count, engine and views.

    Raises:
        ValueError: When the engine is unknown or the dataset cannot be viewed.
    """
    if engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r}; expected one of {ENGINES}")
    dataset = resolve_dataset(dataset_root)
    if verify:
        verify_dataset(dataset)
    views = _views(
        dataset,
        engine=engine,
        timeframe_minutes=timeframe_minutes,
        start_date=start_date,
        end_date=end_date,
    )
    report: dict[str, Any] = {
        "identity": dataset.identity,
        "event_kind": dataset.event_kind,
        "engine": engine,
        "row_count": dataset.row_count,
        "content_verified": verify,
    }
    if dataset.event_kind == "bar":
        report["timeframe_minutes"] = timeframe_minutes
    for name, table in views.items():
        report[name] = table.to_pylist()
    return report


def main(argv: list[str] | None = None) -> int:
    """Run the query and print the report as JSON.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Zero on success, two when the dataset or the arguments are rejected.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="Published dataset directory (its identity).")
    parser.add_argument(
        "--timeframe-minutes",
        type=int,
        default=None,
        help="Native bar spacing in minutes; required for bar datasets.",
    )
    parser.add_argument("--start-date", default=None, help="Inclusive UTC date, YYYY-MM-DD.")
    parser.add_argument("--end-date", default=None, help="Inclusive UTC date, YYYY-MM-DD.")
    parser.add_argument("--verify", action="store_true", help="Verify partition contents first.")
    parser.add_argument(
        "--engine",
        choices=ENGINES,
        default="arrow",
        help="arrow (default) or duckdb; both print the same views.",
    )
    args = parser.parse_args(argv)
    if args.timeframe_minutes is not None and args.timeframe_minutes <= 0:
        parser.error("--timeframe-minutes must be positive")
    try:
        report = build_report(
            args.dataset,
            timeframe_minutes=args.timeframe_minutes,
            start_date=args.start_date,
            end_date=args.end_date,
            verify=args.verify,
            engine=args.engine,
        )
    except (DatasetResolutionError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
