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
- :func:`quote_quality_by_day`: per UTC day, one-sided and empty quotes, crossed quotes, and the
  spread range over two-sided quotes. Missing sides are counted, never filled with zero.
- :func:`feature_coverage_by_day`: per UTC day and feature position, the share of non-null values.
- :func:`equity_run_metrics` and :func:`trade_run_metrics`: run summaries from verified episode
  ledger tables, as independent Python references for the DuckDB ledger views.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.compute as pc  # type: ignore[import-untyped]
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


QUOTE_QUALITY_SCHEMA = pa.schema(
    [
        pa.field("date", pa.string(), nullable=False),
        pa.field("row_count", pa.int64(), nullable=False),
        pa.field("one_sided_count", pa.int64(), nullable=False),
        pa.field("empty_count", pa.int64(), nullable=False),
        pa.field("crossed_count", pa.int64(), nullable=False),
        pa.field("min_spread", pa.float64(), nullable=True),
        pa.field("max_spread", pa.float64(), nullable=True),
    ]
)

FEATURE_COVERAGE_SCHEMA = pa.schema(
    [
        pa.field("date", pa.string(), nullable=False),
        pa.field("feature_index", pa.int64(), nullable=False),
        pa.field("row_count", pa.int64(), nullable=False),
        pa.field("non_null_count", pa.int64(), nullable=False),
        pa.field("coverage", pa.float64(), nullable=False),
    ]
)


@dataclass(frozen=True, slots=True)
class EquityRunMetrics:
    """Summary of one episode ledger equity table.

    Attributes:
        rows: Number of bar rows.
        valued_rows: Rows with a non-null equity value.
        first_equity: Equity at the lowest bar index, or None when missing.
        last_equity: Equity at the highest bar index, or None when missing.
        min_equity: Smallest non-null equity, or None.
        max_equity: Largest non-null equity, or None.
        max_drawdown: Largest running-peak minus equity over valued rows, or None.
    """

    rows: int
    valued_rows: int
    first_equity: float | None
    last_equity: float | None
    min_equity: float | None
    max_equity: float | None
    max_drawdown: float | None


@dataclass(frozen=True, slots=True)
class TradeRunMetrics:
    """Summary of one episode ledger trades table.

    Attributes:
        trade_rows: Number of trade ledger rows.
        positions: Distinct non-null position identities.
        net_pnl_sum: Sum of non-null ``net_pnl``, or None when no row has one.
        complete_rows: Rows flagged ``position_complete``.
        losing_rows: Rows whose ``net_pnl`` is negative.
    """

    trade_rows: int
    positions: int
    net_pnl_sum: float | None
    complete_rows: int
    losing_rows: int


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


def quote_quality_by_day(
    dataset: ResolvedDataset, *, start_date: str | None = None, end_date: str | None = None
) -> pa.Table:
    """Return per-day quote quality counts and the spread range over two-sided quotes.

    Args:
        dataset: Resolved quote dataset.
        start_date: Optional inclusive lower bound (YYYY-MM-DD).
        end_date: Optional inclusive upper bound (YYYY-MM-DD).

    Returns:
        Table with QUOTE_QUALITY_SCHEMA, one row per selected partition in date order.
    """
    rows: list[dict[str, object]] = []
    for part in select_partitions(dataset, start_date=start_date, end_date=end_date):
        table = pq.read_table(dataset.root / part.path, columns=["bid", "ask"])
        bid_null = pc.is_null(table.column("bid")).to_numpy(zero_copy_only=False)
        ask_null = pc.is_null(table.column("ask")).to_numpy(zero_copy_only=False)
        bid = table.column("bid").to_numpy(zero_copy_only=False)
        ask = table.column("ask").to_numpy(zero_copy_only=False)
        both = ~bid_null & ~ask_null
        two_bid = np.asarray(bid[both], dtype=np.float64)
        two_ask = np.asarray(ask[both], dtype=np.float64)
        spread = two_ask - two_bid
        rows.append(
            {
                "date": part.date,
                "row_count": table.num_rows,
                "one_sided_count": int(np.count_nonzero(bid_null != ask_null)),
                "empty_count": int(np.count_nonzero(bid_null & ask_null)),
                "crossed_count": int(np.count_nonzero(two_bid > two_ask)),
                "min_spread": float(spread.min()) if spread.size else None,
                "max_spread": float(spread.max()) if spread.size else None,
            }
        )
    return pa.Table.from_pylist(rows, schema=QUOTE_QUALITY_SCHEMA)


def feature_coverage_by_day(
    dataset: ResolvedDataset, *, start_date: str | None = None, end_date: str | None = None
) -> pa.Table:
    """Return the non-null share of each feature position for each selected UTC day.

    Args:
        dataset: Resolved feature-row dataset.
        start_date: Optional inclusive lower bound (YYYY-MM-DD).
        end_date: Optional inclusive upper bound (YYYY-MM-DD).

    Returns:
        Table with FEATURE_COVERAGE_SCHEMA, one row per (day, feature position).
    """
    rows: list[dict[str, object]] = []
    for part in select_partitions(dataset, start_date=start_date, end_date=end_date):
        column = pq.read_table(dataset.root / part.path, columns=["values"]).column("values")
        values = column.combine_chunks()
        count = len(values)
        width = int(pc.list_value_length(values)[0].as_py()) if count else 0
        flat_null = values.flatten().is_null().to_numpy(zero_copy_only=False)
        non_null = (~flat_null.reshape(count, width)).sum(axis=0) if count else np.zeros(0)
        for position in range(width):
            present = int(non_null[position])
            rows.append(
                {
                    "date": part.date,
                    "feature_index": position,
                    "row_count": count,
                    "non_null_count": present,
                    "coverage": present / count,
                }
            )
    return pa.Table.from_pylist(rows, schema=FEATURE_COVERAGE_SCHEMA)


def equity_run_metrics(equity: pa.Table) -> EquityRunMetrics:
    """Summarize a verified episode ledger ``equity`` table, including its running-peak drawdown.

    Args:
        equity: Table with ``bar_index`` and nullable ``equity`` columns.

    Returns:
        The run summary. Rows are ordered by ``bar_index``.
    """
    ordered = equity.sort_by([("bar_index", "ascending")])
    values = ordered.column("equity").to_pandas()
    if values.empty:
        return EquityRunMetrics(0, 0, None, None, None, None, None)
    peak = values.cummax()
    drawdown = float((peak - values).max()) if values.notna().any() else None
    valued = values.dropna()
    return EquityRunMetrics(
        rows=int(len(values)),
        valued_rows=int(len(valued)),
        first_equity=_optional_float(values.iloc[0]),
        last_equity=_optional_float(values.iloc[-1]),
        min_equity=_optional_float(valued.min()) if len(valued) else None,
        max_equity=_optional_float(valued.max()) if len(valued) else None,
        max_drawdown=drawdown,
    )


def trade_run_metrics(trades: pa.Table) -> TradeRunMetrics:
    """Summarize a verified episode ledger ``trades`` table.

    Args:
        trades: Table with nullable ``position_id``, ``net_pnl`` and ``position_complete``.

    Returns:
        The run summary.
    """
    net = trades.column("net_pnl").to_pandas()
    positions = trades.column("position_id").to_pandas().dropna().nunique()
    return TradeRunMetrics(
        trade_rows=int(trades.num_rows),
        positions=int(positions),
        net_pnl_sum=_optional_float(net.sum()) if net.notna().any() else None,
        complete_rows=int(
            pc.sum(pc.fill_null(trades.column("position_complete"), False).cast(pa.int64())).as_py()
            or 0
        ),
        losing_rows=int((net < 0).sum()),
    )


def _optional_float(value: object) -> float | None:
    """Return a Python float for a present value, or None for a missing one.

    Args:
        value: Numeric value or pandas missing marker.

    Returns:
        The value as float, or None when it is missing.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return float(value)  # type: ignore[arg-type]
