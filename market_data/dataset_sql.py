"""DuckDB analytical views and a rebuildable read model over manifest-resolved bar datasets (DATA-QUERY).

Rules

- Every value reaches DuckDB as a bound parameter. SQL text is a module constant. Identifiers are
  never formatted from input, and the tests reject f-strings, ``%`` formatting and ``.format`` calls
  in this module.
- Partition files are named by an explicit list taken from the manifest. DuckDB never globs a
  directory, so uncommitted or unlisted partitions are never read.
- The read model is a cache of manifest facts and per-partition coverage. It is never repaired in
  place. A corrupt, stale or mismatched file is replaced by a rebuild from the manifests.
- One writer. :func:`rebuild_read_model` holds an exclusive, non-blocking ``flock`` on
  ``<db>.lock``, builds a staging file, and publishes it with one atomic rename. Readers open the
  published file read-only. Advisory locks are only as reliable as the filesystem; keep the read
  model on local disk, not on a shared Lustre path written by more than one host.
- Environment-step code must not import this module; see the isolation test.
- Episode-ledger views read only chunks that :func:`verified_chunk_files` has checked against the
  ledger manifest (SHA-256, schema and row count). The caller supplies the manifest entries, so this
  module never imports the evaluation package.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from market_data.dataset_views import (
    COVERAGE_SCHEMA,
    FEATURE_COVERAGE_SCHEMA,
    GAP_SCHEMA,
    QUOTE_QUALITY_SCHEMA,
    EquityRunMetrics,
    TradeRunMetrics,
    select_partitions,
)
from market_data.event_schemas import DEPTH_EVENT_SCHEMA, FUTURES_BAR_SCHEMA, FUTURES_TRADE_SCHEMA
from market_data.partitioned_bars import ResolvedDataset, verify_dataset

READ_MODEL_VERSION = "dataset-read-model.v1"
_UTC_NS = pa.timestamp("ns", tz="UTC")

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    "CREATE TABLE read_model_meta (key VARCHAR PRIMARY KEY, value VARCHAR NOT NULL)",
    "CREATE TABLE datasets ("
    "identity VARCHAR PRIMARY KEY, root VARCHAR NOT NULL, source_id VARCHAR NOT NULL, "
    "instrument_id VARCHAR NOT NULL, event_kind VARCHAR NOT NULL, row_count BIGINT NOT NULL)",
    "CREATE TABLE partitions ("
    "identity VARCHAR NOT NULL, path VARCHAR NOT NULL, abs_path VARCHAR NOT NULL, "
    "date VARCHAR NOT NULL, row_count BIGINT NOT NULL, content_sha256 VARCHAR NOT NULL, "
    "PRIMARY KEY (identity, path))",
    "CREATE TABLE coverage ("
    "identity VARCHAR NOT NULL, date VARCHAR NOT NULL, row_count BIGINT NOT NULL, "
    "first_event_ns BIGINT NOT NULL, last_event_ns BIGINT NOT NULL, "
    "PRIMARY KEY (identity, date))",
)
_SESSION_SQL = "SET TimeZone = 'UTC'"
_INSERT_META_SQL = "INSERT INTO read_model_meta VALUES (?, ?)"
_INSERT_DATASET_SQL = "INSERT INTO datasets VALUES (?, ?, ?, ?, ?, ?)"
_INSERT_PARTITION_SQL = "INSERT INTO partitions VALUES (?, ?, ?, ?, ?, ?)"
_COVERAGE_FROM_FILES_SQL = (
    "INSERT INTO coverage "
    "SELECT p.identity, p.date, count(*), "
    "min(epoch_ns(f.event_time)), max(epoch_ns(f.event_time)) "
    "FROM read_parquet(?, filename = true) AS f "
    "JOIN partitions AS p ON p.abs_path = f.filename "
    "GROUP BY p.identity, p.date"
)
_FINGERPRINT_DATASETS_SQL = (
    "SELECT identity, root, source_id, instrument_id, event_kind, row_count FROM datasets"
)
_FINGERPRINT_PARTITIONS_SQL = (
    "SELECT identity, path, abs_path, date, row_count, content_sha256 FROM partitions"
)
_FINGERPRINT_META_SQL = "SELECT key, value FROM read_model_meta"
_COVERAGE_SQL = (
    "SELECT date, row_count, first_event_ns, last_event_ns FROM coverage "
    "WHERE identity = ? "
    "AND (CAST(? AS VARCHAR) IS NULL OR date >= CAST(? AS VARCHAR)) "
    "AND (CAST(? AS VARCHAR) IS NULL OR date <= CAST(? AS VARCHAR)) "
    "ORDER BY date"
)
_SELECTED_PATHS_SQL = (
    "SELECT abs_path FROM partitions "
    "WHERE identity = ? "
    "AND (CAST(? AS VARCHAR) IS NULL OR date >= CAST(? AS VARCHAR)) "
    "AND (CAST(? AS VARCHAR) IS NULL OR date <= CAST(? AS VARCHAR)) "
    "ORDER BY path"
)
_GAPS_SQL = (
    "SELECT prev_ns, event_ns, delta_ns, "
    "delta_ns > 0 AND delta_ns % CAST(? AS BIGINT) = 0 AS aligned, "
    "CASE WHEN delta_ns > 0 AND delta_ns % CAST(? AS BIGINT) = 0 "
    "THEN delta_ns // CAST(? AS BIGINT) - 1 END AS missing_bars "
    "FROM ( "
    "SELECT ev AS event_ns, "
    "lag(ev) OVER (ORDER BY ev, source_sequence) AS prev_ns, "
    "ev - lag(ev) OVER (ORDER BY ev, source_sequence) AS delta_ns "
    "FROM (SELECT epoch_ns(event_time) AS ev, source_sequence FROM read_parquet(?)) AS s "
    ") AS g "
    "WHERE prev_ns IS NOT NULL AND delta_ns <> CAST(? AS BIGINT) "
    "ORDER BY event_ns"
)
_QUOTE_QUALITY_SQL = (
    "SELECT day, count(*), "
    "count(*) FILTER (WHERE (bid IS NULL) <> (ask IS NULL)), "
    "count(*) FILTER (WHERE bid IS NULL AND ask IS NULL), "
    "count(*) FILTER (WHERE bid > ask), "
    "min(ask - bid) FILTER (WHERE bid IS NOT NULL AND ask IS NOT NULL), "
    "max(ask - bid) FILTER (WHERE bid IS NOT NULL AND ask IS NOT NULL) "
    "FROM (SELECT CAST(timezone('UTC', event_time) AS DATE)::VARCHAR AS day, bid, ask "
    "FROM read_parquet(?)) AS q "
    "GROUP BY day ORDER BY day"
)
_FEATURE_COVERAGE_SQL = (
    "SELECT day, pos, count(*), count(value), count(value)::DOUBLE / count(*)::DOUBLE "
    "FROM (SELECT CAST(timezone('UTC', event_time) AS DATE)::VARCHAR AS day, "
    'unnest("values") AS value, unnest(range(0, len("values"))) AS pos '
    "FROM read_parquet(?)) AS f "
    "GROUP BY day, pos ORDER BY day, pos"
)
_EQUITY_METRICS_SQL = (
    "WITH run AS ("
    "SELECT bar_index, equity, "
    "max(equity) OVER (ORDER BY bar_index ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) "
    "AS peak FROM read_parquet(?)) "
    "SELECT count(*), count(equity), arg_min(equity, bar_index), arg_max(equity, bar_index), "
    "min(equity), max(equity), max(peak - equity) FROM run"
)
_TRADE_METRICS_SQL = (
    "SELECT count(*), count(DISTINCT position_id), sum(net_pnl), "
    "count(*) FILTER (WHERE position_complete), count(*) FILTER (WHERE net_pnl < 0) "
    "FROM read_parquet(?)"
)
_EXPLAIN_RANGE_SQL = (
    "EXPLAIN ANALYZE (FORMAT JSON) SELECT epoch_ns(event_time) FROM read_parquet(?) "
    "WHERE event_time >= CAST(? AS TIMESTAMPTZ) AND event_time < CAST(? AS TIMESTAMPTZ)"
)


class ReadModelBusyError(RuntimeError):
    """Another process holds the writer lock for the read model."""


@dataclass(frozen=True, slots=True)
class DateRangePlan:
    """Manifest-selected files for a date range and what the engine reported scanning.

    Attributes:
        selected_files: Absolute partition paths the manifest selects for the range, in path order.
        scanned_files: Files the Parquet scan reported in ``EXPLAIN ANALYZE``.
        pushed_filters: The predicate text the engine pushed into the Parquet scan.
        bytes_read: Bytes read by the query, as reported by ``EXPLAIN ANALYZE``.
    """

    selected_files: tuple[str, ...]
    scanned_files: tuple[str, ...]
    pushed_filters: str
    bytes_read: int


def _configure(con: duckdb.DuckDBPyConnection) -> None:
    """Pin session settings that affect timestamp text, without persisting them.

    Args:
        con: Open DuckDB connection to configure.
    """
    con.execute(_SESSION_SQL)


@contextmanager
def writer_lock(db_path: Path) -> Iterator[None]:
    """Hold the exclusive writer lock for a read model file.

    Args:
        db_path: Read model database path; the lock is ``<db_path>.lock``.

    Yields:
        Nothing; the lock is held for the duration of the block.

    Raises:
        ReadModelBusyError: When another holder has the lock.
    """
    lock_path = db_path.with_name(db_path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ReadModelBusyError(f"another writer holds {lock_path}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _fingerprint(datasets: Sequence[ResolvedDataset]) -> list[tuple[Any, ...]]:
    """Return the sorted rows a read model built from these datasets must contain.

    Args:
        datasets: Resolved datasets whose manifests define the read model.

    Returns:
        Sorted fingerprint rows.
    """
    rows: list[tuple[Any, ...]] = [("meta", "version", READ_MODEL_VERSION)]
    for dataset in datasets:
        root = str(dataset.root.resolve())
        rows.append(
            (
                "dataset",
                dataset.identity,
                root,
                dataset.source_id,
                dataset.instrument_id,
                dataset.event_kind,
                dataset.row_count,
            )
        )
        for part in dataset.partitions:
            rows.append(
                (
                    "partition",
                    dataset.identity,
                    part.path,
                    str(Path(root) / part.path),
                    part.date,
                    part.row_count,
                    part.content_sha256,
                )
            )
    return sorted(rows, key=repr)


def _stored_fingerprint(con: duckdb.DuckDBPyConnection) -> list[tuple[Any, ...]]:
    """Return the same rows as :func:`_fingerprint` from an open read model.

    Args:
        con: Open read-only connection to the read model.

    Returns:
        Fingerprint rows stored in the read model.
    """
    rows: list[tuple[Any, ...]] = []
    for key, value in con.execute(_FINGERPRINT_META_SQL).fetchall():
        rows.append(("meta", key, value))
    for identity, root, source_id, instrument_id, event_kind, row_count in con.execute(
        _FINGERPRINT_DATASETS_SQL
    ).fetchall():
        rows.append(("dataset", identity, root, source_id, instrument_id, event_kind, row_count))
    for identity, path, abs_path, part_date, row_count, sha in con.execute(
        _FINGERPRINT_PARTITIONS_SQL
    ).fetchall():
        rows.append(("partition", identity, path, abs_path, part_date, row_count, sha))
    return sorted(rows, key=repr)


def _populate(con: duckdb.DuckDBPyConnection, datasets: Sequence[ResolvedDataset]) -> None:
    """Create the schema and fill it from resolved manifests only.

    Args:
        con: Connection to the database being built.
        datasets: Resolved datasets to load.
    """
    _configure(con)
    for statement in _SCHEMA_STATEMENTS:
        con.execute(statement)
    con.execute(_INSERT_META_SQL, ["version", READ_MODEL_VERSION])
    files: list[str] = []
    for dataset in datasets:
        root = dataset.root.resolve()
        con.execute(
            _INSERT_DATASET_SQL,
            [
                dataset.identity,
                str(root),
                dataset.source_id,
                dataset.instrument_id,
                dataset.event_kind,
                dataset.row_count,
            ],
        )
        partition_rows = [
            (
                dataset.identity,
                part.path,
                str(root / part.path),
                part.date,
                part.row_count,
                part.content_sha256,
            )
            for part in dataset.partitions
        ]
        if partition_rows:
            con.executemany(_INSERT_PARTITION_SQL, partition_rows)
        files.extend(row[2] for row in partition_rows)
    if files:
        con.execute(_COVERAGE_FROM_FILES_SQL, [files])


def rebuild_read_model(db_path: Path, datasets: Sequence[ResolvedDataset]) -> Path:
    """Build the read model from resolved manifests and publish it atomically.

    The previous file, if any, stays in place until the staged file is complete. A crash leaves
    either the old file or no file, never a half-built one.

    Args:
        db_path: Destination database file.
        datasets: Datasets resolved by :func:`market_data.partitioned_bars.resolve_dataset`.

    Returns:
        The destination path.

    Raises:
        ReadModelBusyError: When another writer holds the lock.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with writer_lock(db_path):
        staging = db_path.with_name(f".{db_path.name}.{os.getpid()}.staging")
        _remove_database_files(staging)
        published = False
        try:
            con = duckdb.connect(str(staging))
            try:
                _populate(con, datasets)
            finally:
                con.close()
            db_path.with_name(db_path.name + ".wal").unlink(missing_ok=True)
            os.replace(staging, db_path)
            published = True
        finally:
            if not published:
                _remove_database_files(staging)
    return db_path


def _remove_database_files(path: Path) -> None:
    """Delete a DuckDB database file and its write-ahead log, if present.

    Args:
        path: Database file path.
    """
    path.unlink(missing_ok=True)
    path.with_name(path.name + ".wal").unlink(missing_ok=True)


def read_model_matches(db_path: Path, datasets: Sequence[ResolvedDataset]) -> bool:
    """Return True when the read model at ``db_path`` holds exactly these manifest facts.

    A missing, unreadable or corrupt file counts as not matching. The check reads the manifests
    the caller resolved and the stored rows; it does not re-hash partition contents, which is the
    job of :func:`market_data.partitioned_bars.verify_dataset`.

    Args:
        db_path: Read model database path.
        datasets: Datasets resolved from their manifests.

    Returns:
        Whether the stored rows equal the expected rows.
    """
    if not db_path.is_file():
        return False
    try:
        con = duckdb.connect(str(db_path), read_only=True)
    except duckdb.Error:
        return False
    try:
        return _stored_fingerprint(con) == _fingerprint(datasets)
    except duckdb.Error:
        return False
    finally:
        con.close()


def ensure_read_model(db_path: Path, datasets: Sequence[ResolvedDataset]) -> bool:
    """Rebuild the read model only when it does not match the manifests.

    Args:
        db_path: Read model database path.
        datasets: Datasets resolved from their manifests.

    Returns:
        True when a rebuild ran, False when the existing file already matched.
    """
    if read_model_matches(db_path, datasets):
        return False
    rebuild_read_model(db_path, datasets)
    return True


def open_read_model(db_path: Path) -> duckdb.DuckDBPyConnection:
    """Open an existing read model read-only. Readers never write.

    Args:
        db_path: Read model database path.

    Returns:
        A read-only DuckDB connection.
    """
    con = duckdb.connect(str(db_path), read_only=True)
    _configure(con)
    return con


def _date_bound(value: str | None) -> str | None:
    """Validate an optional ISO date and return it in canonical form.

    Args:
        value: Optional ISO date string, or None.

    Returns:
        Canonical ISO date, or None.
    """
    return date.fromisoformat(value).isoformat() if value is not None else None


def _coverage_table(rows: list[tuple[str, int, int, int]]) -> pa.Table:
    """Build the coverage table from per-day rows.

    Args:
        rows: Per-day coverage rows.

    Returns:
        Arrow table of coverage rows.
    """
    return pa.table(
        {
            "date": pa.array([row[0] for row in rows], type=pa.string()),
            "row_count": pa.array([row[1] for row in rows], type=pa.int64()),
            "first_event_time": pa.array([row[2] for row in rows], type=pa.int64()).cast(_UTC_NS),
            "last_event_time": pa.array([row[3] for row in rows], type=pa.int64()).cast(_UTC_NS),
        },
        schema=COVERAGE_SCHEMA,
    )


def coverage_by_day_sql(
    con: duckdb.DuckDBPyConnection,
    identity: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pa.Table:
    """Return the per-day coverage of one dataset from a read model connection.

    Args:
        con: Connection to a read model.
        identity: Dataset identity.
        start_date: Optional inclusive lower UTC date bound (YYYY-MM-DD).
        end_date: Optional inclusive upper UTC date bound (YYYY-MM-DD).

    Returns:
        Table with the same schema and values as :func:`market_data.dataset_views.coverage_by_day`.
    """
    low = _date_bound(start_date)
    high = _date_bound(end_date)
    rows = con.execute(_COVERAGE_SQL, [identity, low, low, high, high]).fetchall()
    return _coverage_table([(d, int(n), int(first), int(last)) for d, n, first, last in rows])


def bar_gaps_sql(
    con: duckdb.DuckDBPyConnection, dataset: ResolvedDataset, *, timeframe_ns: int
) -> pa.Table:
    """Return the same bar-gap intervals as :func:`market_data.dataset_views.bar_gaps`, in SQL.

    The window function orders by (event time, source sequence) over the manifest-listed files.

    Args:
        con: Any DuckDB connection; the query reads the Parquet files directly.
        dataset: Resolved dataset.
        timeframe_ns: Native bar spacing in nanoseconds; must be positive.

    Returns:
        Table with GAP_SCHEMA.

    Raises:
        ValueError: When ``timeframe_ns`` is not positive.
    """
    if timeframe_ns <= 0:
        raise ValueError("timeframe_ns must be positive")
    if not dataset.partitions:
        return GAP_SCHEMA.empty_table()
    files = [str(dataset.root.resolve() / part.path) for part in dataset.partitions]
    rows = con.execute(
        _GAPS_SQL, [timeframe_ns, timeframe_ns, timeframe_ns, files, timeframe_ns]
    ).fetchall()
    return pa.table(
        {
            "previous_event_time": pa.array([r[0] for r in rows], type=pa.int64()).cast(_UTC_NS),
            "event_time": pa.array([r[1] for r in rows], type=pa.int64()).cast(_UTC_NS),
            "delta_ns": pa.array([r[2] for r in rows], type=pa.int64()),
            "aligned": pa.array([r[3] for r in rows], type=pa.bool_()),
            "missing_bars": pa.array([r[4] for r in rows], type=pa.int64()),
        },
        schema=GAP_SCHEMA,
    )


def futures_event_tape_sql(
    con: duckdb.DuckDBPyConnection,
    dataset: ResolvedDataset,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pa.Table:
    """Read verified futures trades or depth events in deterministic availability order.

    Args:
        con: DuckDB connection used for the manifest-listed Parquet files.
        dataset: Resolved futures trade or depth dataset.
        start_date: Optional inclusive lower UTC event-date bound.
        end_date: Optional inclusive upper UTC event-date bound.

    Returns:
        Arrow table with the futures dataset's exact schema.

    Raises:
        ValueError: If the dataset is not a futures trade or depth tape.
    """
    schemas = {
        "futures_trade": FUTURES_TRADE_SCHEMA,
        "depth": DEPTH_EVENT_SCHEMA,
        "futures_bar": FUTURES_BAR_SCHEMA,
    }
    schema = schemas.get(dataset.event_kind)
    if schema is None:
        raise ValueError(f"unsupported futures event kind {dataset.event_kind!r}")
    verify_dataset(dataset)
    files = _selected_files(dataset, start_date, end_date)
    if not files:
        return schema.empty_table()
    return con.sql(
        "SELECT * FROM read_parquet(?) "
        "ORDER BY available_at, source_id, channel_id NULLS FIRST, source_sequence NULLS FIRST, event_index",
        params=[files],
    ).to_arrow_table()


def _utc_day_bounds(start_date: str, end_date: str) -> tuple[str, str]:
    """Return inclusive-start and exclusive-end UTC timestamps for a date range.

    Args:
        start_date: First day, inclusive, as an ISO date.
        end_date: Last day, inclusive, as an ISO date.

    Returns:
        Inclusive start and exclusive end timestamps in UTC text.
    """
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    if start > end:
        raise ValueError(f"start_date {start} is after end_date {end}")
    following = date.fromordinal(end.toordinal() + 1)
    return f"{start.isoformat()} 00:00:00+00", f"{following.isoformat()} 00:00:00+00"


def _find_scan(node: Any) -> dict[str, Any] | None:
    """Return the first plan node whose extra info reports scanned filenames.

    Args:
        node: Plan node to search from.

    Returns:
        First matching plan node, or None.
    """
    if isinstance(node, dict):
        extra = node.get("extra_info")
        if isinstance(extra, dict) and "Filename(s)" in extra:
            return extra
        for value in node.values():
            found = _find_scan(value)
            if found is not None:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find_scan(value)
            if found is not None:
                return found
    return None


def explain_date_range(
    con: duckdb.DuckDBPyConnection,
    identity: str,
    *,
    start_date: str,
    end_date: str,
    time_window: tuple[str, str] | None = None,
) -> DateRangePlan:
    """Run the date-range scan under ``EXPLAIN ANALYZE`` and report what it read.

    The files come from the read model's manifest partitions, so the plan shows whether the engine
    scanned exactly the manifest-selected files. The timestamp predicate is the whole-day range
    unless ``time_window`` narrows it. A whole-day predicate over date-aligned partitions is
    usually redundant, so the engine may keep no filter on the scan; a narrower window shows the
    pushdown.

    Args:
        con: Connection to a read model.
        identity: Dataset identity.
        start_date: Inclusive first UTC date (YYYY-MM-DD).
        end_date: Inclusive last UTC date (YYYY-MM-DD).
        time_window: Optional half-open ``(start, end)`` UTC timestamps as ``YYYY-MM-DD HH:MM:SS+00``
            text, replacing the whole-day predicate.

    Returns:
        The selected and scanned files, the pushed filter text and the bytes read.
    """
    low, high = time_window if time_window is not None else _utc_day_bounds(start_date, end_date)
    selected_rows = con.execute(
        _SELECTED_PATHS_SQL,
        [
            identity,
            _date_bound(start_date),
            _date_bound(start_date),
            _date_bound(end_date),
            _date_bound(end_date),
        ],
    ).fetchall()
    selected = tuple(str(row[0]) for row in selected_rows)
    if not selected:
        return DateRangePlan((), (), "", 0)
    plan_rows = con.execute(_EXPLAIN_RANGE_SQL, [list(selected), low, high]).fetchall()
    plan: Any = json.loads(str(plan_rows[0][-1]))
    scan = _find_scan(plan)
    if scan is None:
        raise RuntimeError("EXPLAIN ANALYZE reported no Parquet scan")
    scanned = tuple(part for part in str(scan["Filename(s)"]).split(", ") if part)
    bytes_read = int(plan["io"]["total_bytes_read"]) if isinstance(plan, dict) else 0
    return DateRangePlan(
        selected_files=selected,
        scanned_files=scanned,
        pushed_filters=str(scan.get("Filters", "")),
        bytes_read=bytes_read,
    )


def open_ephemeral_connection() -> duckdb.DuckDBPyConnection:
    """Open an in-memory DuckDB connection with the same session settings. No file is written.

    Returns:
        A new in-memory connection; the caller closes it.
    """
    con = duckdb.connect(":memory:")
    _configure(con)
    return con


def open_ephemeral_read_model(datasets: Sequence[ResolvedDataset]) -> duckdb.DuckDBPyConnection:
    """Build the read model in memory from resolved manifests, for a single process.

    Args:
        datasets: Datasets resolved from their manifests.

    Returns:
        An in-memory connection holding the same tables a published read model holds.
    """
    con = duckdb.connect(":memory:")
    try:
        _populate(con, datasets)
    except BaseException:
        con.close()
        raise
    return con


def _selected_files(
    dataset: ResolvedDataset, start_date: str | None, end_date: str | None
) -> list[str]:
    """Return absolute paths of the manifest partitions in a date range, in path order.

    Args:
        dataset: Resolved dataset.
        start_date: Optional inclusive lower UTC date bound.
        end_date: Optional inclusive upper UTC date bound.

    Returns:
        Absolute partition paths. Dates are validated by ``select_partitions``.
    """
    root = dataset.root.resolve()
    return [
        str(root / part.path)
        for part in select_partitions(dataset, start_date=start_date, end_date=end_date)
    ]


def quote_quality_by_day_sql(
    con: duckdb.DuckDBPyConnection,
    dataset: ResolvedDataset,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pa.Table:
    """Return the same per-day quote quality as :func:`market_data.dataset_views.quote_quality_by_day`.

    Args:
        con: Any DuckDB connection; the query reads the manifest-listed Parquet files directly.
        dataset: Resolved quote dataset.
        start_date: Optional inclusive lower UTC date bound (YYYY-MM-DD).
        end_date: Optional inclusive upper UTC date bound (YYYY-MM-DD).

    Returns:
        Table with QUOTE_QUALITY_SCHEMA.
    """
    files = _selected_files(dataset, start_date, end_date)
    if not files:
        return QUOTE_QUALITY_SCHEMA.empty_table()
    rows = con.execute(_QUOTE_QUALITY_SQL, [files]).fetchall()
    return pa.Table.from_pylist(
        [
            {
                "date": str(day),
                "row_count": int(n),
                "one_sided_count": int(one_sided),
                "empty_count": int(empty),
                "crossed_count": int(crossed),
                "min_spread": None if lo is None else float(lo),
                "max_spread": None if hi is None else float(hi),
            }
            for day, n, one_sided, empty, crossed, lo, hi in rows
        ],
        schema=QUOTE_QUALITY_SCHEMA,
    )


def feature_coverage_by_day_sql(
    con: duckdb.DuckDBPyConnection,
    dataset: ResolvedDataset,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pa.Table:
    """Return the same per-day feature coverage as :func:`market_data.dataset_views.feature_coverage_by_day`.

    Args:
        con: Any DuckDB connection; the query reads the manifest-listed Parquet files directly.
        dataset: Resolved feature-row dataset.
        start_date: Optional inclusive lower UTC date bound (YYYY-MM-DD).
        end_date: Optional inclusive upper UTC date bound (YYYY-MM-DD).

    Returns:
        Table with FEATURE_COVERAGE_SCHEMA.
    """
    files = _selected_files(dataset, start_date, end_date)
    if not files:
        return FEATURE_COVERAGE_SCHEMA.empty_table()
    rows = con.execute(_FEATURE_COVERAGE_SQL, [files]).fetchall()
    return pa.Table.from_pylist(
        [
            {
                "date": str(day),
                "feature_index": int(position),
                "row_count": int(n),
                "non_null_count": int(present),
                "coverage": float(share),
            }
            for day, position, n, present, share in rows
        ],
        schema=FEATURE_COVERAGE_SCHEMA,
    )


def _schema_signature(schema: pa.Schema) -> tuple[tuple[str, str, bool], ...]:
    """Return the name, type and nullability of every field, for exact schema comparison.

    Args:
        schema: Arrow schema.

    Returns:
        Tuple of (name, type text, nullable) per field.
    """
    return tuple((field.name, str(field.type), field.nullable) for field in schema)


def _file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in bounded chunks.

    Args:
        path: File to hash.

    Returns:
        Hex digest of the file bytes.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_chunk_files(
    root: Path, chunks: Sequence[tuple[str, str, int]], schema: pa.Schema
) -> list[str]:
    """Check manifest-listed Parquet chunks and return their absolute paths for DuckDB.

    Each chunk must stay inside ``root``, match its SHA-256, carry the expected schema and have the
    listed row count. Nothing is read beyond the listed files.

    Args:
        root: Ledger directory that holds the chunks.
        chunks: ``(relative path, SHA-256, row count)`` per chunk, in manifest order.
        schema: Expected physical schema of every chunk.

    Returns:
        Absolute chunk paths in manifest order.

    Raises:
        ValueError: On an escaping, missing, altered, mis-typed or mis-sized chunk.
    """
    expected = _schema_signature(schema)
    paths: list[str] = []
    for relative, sha256, rows in chunks:
        rel = Path(relative)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"chunk path escapes the ledger: {relative}")
        path = root / rel
        if not path.is_file():
            raise ValueError(f"chunk is missing: {relative}")
        if _file_sha256(path) != sha256:
            raise ValueError(f"chunk checksum mismatch: {relative}")
        parquet = pq.ParquetFile(path)
        if _schema_signature(parquet.schema_arrow) != expected:
            raise ValueError(f"chunk schema mismatch: {relative}")
        if parquet.metadata.num_rows != rows:
            raise ValueError(f"chunk row count mismatch: {relative}")
        paths.append(str(path.resolve()))
    return paths


def equity_run_metrics_sql(
    con: duckdb.DuckDBPyConnection, files: Sequence[str]
) -> EquityRunMetrics:
    """Return the run summary of verified equity chunks, computed in DuckDB.

    The drawdown is the largest running-peak minus equity, with the peak taken over bar order.

    Args:
        con: Any DuckDB connection.
        files: Verified equity chunk paths from :func:`verified_chunk_files`.

    Returns:
        The same values as :func:`market_data.dataset_views.equity_run_metrics`.
    """
    if not files:
        return EquityRunMetrics(0, 0, None, None, None, None, None)
    row = con.execute(_EQUITY_METRICS_SQL, [list(files)]).fetchone()
    if row is None:
        raise RuntimeError("equity summary returned no row")
    rows, valued, first, last, low, high, drawdown = row
    return EquityRunMetrics(
        rows=int(rows),
        valued_rows=int(valued),
        first_equity=None if first is None else float(first),
        last_equity=None if last is None else float(last),
        min_equity=None if low is None else float(low),
        max_equity=None if high is None else float(high),
        max_drawdown=None if drawdown is None else float(drawdown),
    )


def trade_run_metrics_sql(con: duckdb.DuckDBPyConnection, files: Sequence[str]) -> TradeRunMetrics:
    """Return the run summary of verified trade chunks, computed in DuckDB.

    Args:
        con: Any DuckDB connection.
        files: Verified trade chunk paths from :func:`verified_chunk_files`.

    Returns:
        The same values as :func:`market_data.dataset_views.trade_run_metrics`.
    """
    if not files:
        return TradeRunMetrics(0, 0, None, 0, 0)
    row = con.execute(_TRADE_METRICS_SQL, [list(files)]).fetchone()
    if row is None:
        raise RuntimeError("trade summary returned no row")
    rows, positions, net, complete, losing = row
    return TradeRunMetrics(
        trade_rows=int(rows),
        positions=int(positions),
        net_pnl_sum=None if net is None else float(net),
        complete_rows=int(complete),
        losing_rows=int(losing),
    )
