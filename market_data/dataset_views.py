"""Analytical views over published partitioned bar datasets (DATA-QUERY, offline part).

Writer and reader model
- :func:`market_data.partitioned_bars.publish_bars_dataset` is the only writer. It publishes an
  immutable directory named by the manifest SHA-256 and never changes it afterwards.
- Every view here starts from :func:`market_data.partitioned_bars.resolve_dataset`, so only the
  partitions listed in the manifest are opened. Directory globbing and uncommitted partitions are
  never read.
- No database file is written and no connection is kept open. Views are recomputed from the
  manifests and partition files on each call, so there is no persisted read model to corrupt. If a
  dataset fails verification, it is rebuilt by republishing from the authoritative source.
- Environment-step code must not import this module; see the isolation test.

Views
- :func:`coverage_by_day`: rows and first/last event time per UTC date partition. Partitions
  outside the requested date range are pruned from the manifest and never opened.
- :func:`bar_gaps`: consecutive-bar intervals that differ from the native timeframe, with an
  alignment flag. Weekend and holiday closures appear as gaps by design; they are not errors.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from market_data.partitioned_bars import PartitionEntry, ResolvedDataset

_UTC_NS = pa.timestamp("ns", tz="UTC")

COVERAGE_SCHEMA = pa.schema(
    [
        pa.field("date", pa.string(), nullable=False),
        pa.field("row_count", pa.int64(), nullable=False),
        pa.field("first_event_time", _UTC_NS, nullable=False),
        pa.field("last_event_time", _UTC_NS, nullable=False),
    ]
)

GAP_SCHEMA = pa.schema(
    [
        pa.field("previous_event_time", _UTC_NS, nullable=False),
        pa.field("event_time", _UTC_NS, nullable=False),
        pa.field("delta_ns", pa.int64(), nullable=False),
        pa.field("aligned", pa.bool_(), nullable=False),
        pa.field("missing_bars", pa.int64(), nullable=True),
    ]
)


def select_partitions(
    dataset: ResolvedDataset, *, start_date: str | None = None, end_date: str | None = None
) -> tuple[PartitionEntry, ...]:
    """Select manifest partitions whose UTC date lies in the inclusive range.

    Args:
        dataset: Resolved dataset.
        start_date: First UTC date (YYYY-MM-DD) to include, or None for no lower bound.
        end_date: Last UTC date (YYYY-MM-DD) to include, or None for no upper bound.

    Returns:
        Selected partitions in manifest order. Dates are validated before comparison.

    Raises:
        ValueError: When a bound is not a valid ISO date or the range is inverted.
    """
    low = date.fromisoformat(start_date).isoformat() if start_date is not None else None
    high = date.fromisoformat(end_date).isoformat() if end_date is not None else None
    if low is not None and high is not None and low > high:
        raise ValueError(f"start_date {low} is after end_date {high}")
    return tuple(
        part
        for part in dataset.partitions
        if (low is None or part.date >= low) and (high is None or part.date <= high)
    )


def coverage_by_day(
    dataset: ResolvedDataset, *, start_date: str | None = None, end_date: str | None = None
) -> pa.Table:
    """Return rows and the first and last event time for each selected UTC date partition.

    Args:
        dataset: Resolved dataset.
        start_date: Optional inclusive lower bound (YYYY-MM-DD).
        end_date: Optional inclusive upper bound (YYYY-MM-DD).

    Returns:
        Table with COVERAGE_SCHEMA, one row per selected partition in date order.
    """
    dates: list[str] = []
    counts: list[int] = []
    first: list[int] = []
    last: list[int] = []
    for part in select_partitions(dataset, start_date=start_date, end_date=end_date):
        times = pq.read_table(dataset.root / part.path, columns=["event_time"]).column("event_time")
        ns = times.cast(pa.int64())
        dates.append(part.date)
        counts.append(len(times))
        first.append(int(ns.to_numpy().min()))
        last.append(int(ns.to_numpy().max()))
    return pa.table(
        {
            "date": pa.array(dates, type=pa.string()),
            "row_count": pa.array(counts, type=pa.int64()),
            "first_event_time": pa.array(first, type=pa.int64()).cast(_UTC_NS),
            "last_event_time": pa.array(last, type=pa.int64()).cast(_UTC_NS),
        },
        schema=COVERAGE_SCHEMA,
    )


def bar_gaps(dataset: ResolvedDataset, *, timeframe_ns: int) -> pa.Table:
    """Return every consecutive bar interval that differs from the native timeframe.

    Bars are ordered by (event_time, source_sequence) across all partitions. An interval is
    ``aligned`` when it is a positive whole multiple of the timeframe; ``missing_bars`` is then the
    number of absent bars. Unaligned intervals (duplicates, overlaps or off-grid times) carry a
    null ``missing_bars``.

    Args:
        dataset: Resolved dataset.
        timeframe_ns: Native bar spacing in nanoseconds, for example 60e9 for M1.

    Returns:
        Table with GAP_SCHEMA, one row per interval that is not exactly one timeframe.

    Raises:
        ValueError: When ``timeframe_ns`` is not positive.
    """
    if timeframe_ns <= 0:
        raise ValueError("timeframe_ns must be positive")
    if not dataset.partitions:
        return GAP_SCHEMA.empty_table()
    combined = pa.concat_tables(
        [
            pq.read_table(dataset.root / part.path, columns=["event_time", "source_sequence"])
            for part in dataset.partitions
        ]
    ).sort_by([("event_time", "ascending"), ("source_sequence", "ascending")])
    times = np.asarray(combined.column("event_time").cast(pa.int64()).to_numpy(), dtype=np.int64)
    deltas = np.diff(times)
    gap_index = np.flatnonzero(deltas != timeframe_ns)
    gap_deltas = deltas[gap_index]
    aligned = (gap_deltas > 0) & (gap_deltas % timeframe_ns == 0)
    missing = np.where(aligned, gap_deltas // timeframe_ns - 1, 0)
    return pa.table(
        {
            "previous_event_time": pa.array(times[gap_index], type=pa.int64()).cast(_UTC_NS),
            "event_time": pa.array(times[gap_index + 1], type=pa.int64()).cast(_UTC_NS),
            "delta_ns": pa.array(gap_deltas, type=pa.int64()),
            "aligned": pa.array(aligned, type=pa.bool_()),
            "missing_bars": pa.array(missing, type=pa.int64(), mask=~aligned),
        },
        schema=GAP_SCHEMA,
    )
