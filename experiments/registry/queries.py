"""Read-only queries over the result registry, and the renderers that present them.

Every query runs parameterized SQL against an open read-only connection. The CSV,
JSON and Markdown outputs are all rendered from the same :class:`Table`, so no
output is maintained by hand. Missing values stay ``None`` in every format. A
missing value is never printed as zero.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import duckdb
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from artifacts.blobs import BlobStore
from artifacts.integrity import ArtifactIntegrityError

from .records import RegistryIntegrityError

FORMATS: Final[tuple[str, ...]] = ("csv", "json", "md")


@dataclass(frozen=True, slots=True)
class Table:
    """A query result with its column order kept, so empty results still render headers.

    Attributes:
        columns: Column names in query order.
        rows: Rows as tuples aligned with ``columns``.
    """

    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]

    def records(self) -> list[dict[str, Any]]:
        """Return the rows as dictionaries.

        Returns:
            One dictionary per row.
        """
        return [dict(zip(self.columns, row, strict=True)) for row in self.rows]


def _table(con: duckdb.DuckDBPyConnection, sql: str, params: Sequence[Any] = ()) -> Table:
    """Run one parameterized query and return its rows with column names.

    Args:
        con: Read-only connection.
        sql: Constant SQL text.
        params: Bound parameters.

    Returns:
        The query result.
    """
    cursor = con.execute(sql, list(params))
    columns = tuple(str(item[0]) for item in cursor.description)
    return Table(columns=columns, rows=tuple(tuple(row) for row in cursor.fetchall()))


_COMPARE_SQL: Final = (
    "SELECT m.study_id, m.arm_label, m.seed, r.run_id, a.attempt_id, a.engineering_status, "
    "a.scientific_outcome, e.evaluation_id, e.status AS evaluation_status, "
    "x.metric_name, x.value, x.unit, x.validity, x.validity_reason "
    "FROM comparison_memberships AS m "
    "JOIN run_specs AS r ON r.run_id = m.run_id "
    "LEFT JOIN run_attempts AS a ON a.run_id = r.run_id "
    "LEFT JOIN evaluations AS e ON e.attempt_id = a.attempt_id "
    "LEFT JOIN metrics AS x ON x.evaluation_id = e.evaluation_id "
    "WHERE (CAST(? AS VARCHAR) IS NULL OR m.study_id = CAST(? AS VARCHAR)) "
    "AND (CAST(? AS VARCHAR) IS NULL OR x.metric_name IS NULL OR x.metric_name = CAST(? AS VARCHAR)) "
    "ORDER BY m.study_id, m.arm_label, m.seed, a.attempt_id, x.metric_name"
)


def compare_metrics(
    con: duckdb.DuckDBPyConnection, *, study_id: str | None = None, metric: str | None = None
) -> Table:
    """Return every arm-seed run, its attempts and its metric values in long form.

    Runs and attempts without an evaluation are kept, with null outcome and metric
    columns, so a failed or unevaluated arm is visible in the comparison.

    Args:
        con: Read-only connection.
        study_id: Restrict to one comparison family, or ``None`` for all.
        metric: Restrict to one metric name, or ``None`` for all.

    Returns:
        The comparison table.
    """
    return _table(con, _COMPARE_SQL, [study_id, study_id, metric, metric])


_RUN_METRICS_SQL: Final = (
    "SELECT e.evaluation_id, a.attempt_id, a.run_id, r.seed, e.status AS evaluation_status, "
    "x.metric_name, x.metric_window, x.aggregation, x.value, x.unit, x.validity, "
    "x.validity_reason "
    "FROM metrics AS x "
    "JOIN evaluations AS e ON e.evaluation_id = x.evaluation_id "
    "JOIN run_attempts AS a ON a.attempt_id = e.attempt_id "
    "JOIN run_specs AS r ON r.run_id = a.run_id "
    "WHERE CAST(? AS VARCHAR) IS NULL OR x.metric_name = CAST(? AS VARCHAR) "
    "ORDER BY a.attempt_id, e.evaluation_id, x.metric_name, x.metric_window, x.aggregation"
)


def run_metrics(con: duckdb.DuckDBPyConnection, *, metric: str | None = None) -> Table:
    """Return one row per evaluation and metric, with its run and attempt identities.

    This is the run-metric view over the registry projection. It is a parameterized query, not a
    persisted view, because the projection is opened read-only. Attempts without an evaluation
    (failed, interrupted or blocked runs) have no metric rows and therefore no rows here. A
    missing value stays ``None``.

    Args:
        con: Read-only connection to a current read model.
        metric: Restrict to one metric name, or ``None`` for all.

    Returns:
        Columns ``evaluation_id``, ``attempt_id``, ``run_id``, ``seed``, ``evaluation_status``,
        ``metric_name``, ``metric_window``, ``aggregation``, ``value``, ``unit``, ``validity``
        and ``validity_reason``.
    """
    return _table(con, _RUN_METRICS_SQL, [metric, metric])


_INCOMPLETE_SQL: Final = (
    "SELECT attempt_id, run_id, engineering_status, scientific_outcome, failure_reason "
    "FROM run_attempts "
    "WHERE engineering_status <> 'succeeded' OR scientific_outcome = 'not_evaluated' "
    "ORDER BY attempt_id"
)


def incomplete_attempts(con: duckdb.DuckDBPyConnection) -> Table:
    """Return attempts that failed, are still running, or have no evaluation.

    Args:
        con: Read-only connection.

    Returns:
        The incomplete attempts.
    """
    return _table(con, _INCOMPLETE_SQL)


_STATUS_SQL: Final = (
    "SELECT 'engineering' AS dimension, engineering_status AS state, count(*) AS attempts "
    "FROM run_attempts GROUP BY engineering_status "
    "UNION ALL "
    "SELECT 'scientific' AS dimension, scientific_outcome AS state, count(*) AS attempts "
    "FROM run_attempts GROUP BY scientific_outcome "
    "ORDER BY dimension, state"
)


def status_summary(con: duckdb.DuckDBPyConnection) -> Table:
    """Return attempt counts by engineering state and by scientific outcome.

    Args:
        con: Read-only connection.

    Returns:
        Counts per state.
    """
    return _table(con, _STATUS_SQL)


_RESOURCE_SQL: Final = (
    "SELECT attempt_id, count(*) AS samples, count(cpu_seconds) AS cpu_samples, "
    "sum(cpu_seconds) AS cpu_seconds, count(peak_rss_bytes) AS rss_samples, "
    "max(peak_rss_bytes) AS peak_rss_bytes, count(gpu_memory_bytes) AS gpu_samples, "
    "max(gpu_memory_bytes) AS peak_gpu_memory_bytes "
    "FROM resource_samples "
    "WHERE CAST(? AS VARCHAR) IS NULL OR attempt_id = CAST(? AS VARCHAR) "
    "GROUP BY attempt_id ORDER BY attempt_id"
)


def resource_use(con: duckdb.DuckDBPyConnection, *, attempt_id: str | None = None) -> Table:
    """Return resource totals per attempt; unavailable samples are counted, never summed as zero.

    Args:
        con: Read-only connection.
        attempt_id: Restrict to one attempt, or ``None`` for all.

    Returns:
        Totals with the number of samples that contributed to each total.
    """
    return _table(con, _RESOURCE_SQL, [attempt_id, attempt_id])


@dataclass(frozen=True, slots=True)
class Lineage:
    """Everything a metric value traces back to, read through verified references.

    Attributes:
        metric: The metric row.
        evaluation: The evaluation that computed it.
        attempt: The attempt the evaluation belongs to.
        run: The run the attempt executed.
        memberships: Comparison arms that report the run.
        config_path: Verified path of the frozen configuration blob.
        ledger_chunks: Verified ledger chunks of the requested table, in order.
        event_table: Name of the ledger table whose rows are returned.
        event_rows: Rows of that table, read from the verified chunks.
    """

    metric: dict[str, Any]
    evaluation: dict[str, Any]
    attempt: dict[str, Any]
    run: dict[str, Any]
    memberships: tuple[dict[str, Any], ...]
    config_path: str
    ledger_chunks: tuple[dict[str, Any], ...]
    event_table: str
    event_rows: tuple[dict[str, Any], ...]


def _one(con: duckdb.DuckDBPyConnection, sql: str, params: Sequence[Any]) -> dict[str, Any]:
    """Return exactly one row as a dictionary.

    Args:
        con: Read-only connection.
        sql: Constant SQL text.
        params: Bound parameters.

    Returns:
        The single row.

    Raises:
        LookupError: If the query does not return exactly one row.
    """
    table = _table(con, sql, params)
    if len(table.rows) != 1:
        raise LookupError(f"expected one row, found {len(table.rows)}")
    return table.records()[0]


def _read_event_rows(blobs: BlobStore, chunks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Read ledger chunks from verified blobs and check each against its declared row count.

    Args:
        blobs: Blob store that holds the chunks.
        chunks: Chunk rows in index order.

    Returns:
        All rows, in chunk order.

    Raises:
        RegistryIntegrityError: If a chunk fails verification or disagrees with its row count
            or first row.
    """
    rows: list[dict[str, Any]] = []
    for chunk in chunks:
        try:
            path = blobs.verified_path(str(chunk["artifact_sha256"]))
        except ArtifactIntegrityError as exc:
            raise RegistryIntegrityError(f"ledger chunk {chunk['ledger_artifact_id']}") from exc
        if int(chunk["first_row"]) != len(rows):
            raise RegistryIntegrityError(
                f"ledger chunk {chunk['ledger_artifact_id']} is out of order"
            )
        table: pa.Table = pq.read_table(path)
        if table.num_rows != int(chunk["row_count"]):
            raise RegistryIntegrityError(
                f"ledger chunk {chunk['ledger_artifact_id']} row count differs"
            )
        rows.extend(table.to_pylist())
    return rows


def lineage(
    con: duckdb.DuckDBPyConnection,
    blobs: BlobStore,
    *,
    evaluation_id: str,
    metric: str,
    event_table: str = "trades",
    window: str | None = None,
) -> Lineage:
    """Trace one metric to its evaluation, attempt, run, configuration, code and event rows.

    Args:
        con: Read-only connection to a current read model.
        blobs: Blob store that holds the configuration and ledger chunks.
        evaluation_id: Evaluation that produced the metric.
        metric: Metric name.
        event_table: Ledger table whose rows to return.
        window: Window of the metric, required when the evaluation has several.

    Returns:
        The lineage of the metric.

    Raises:
        LookupError: If the metric, evaluation or attempt does not exist, or is ambiguous.
        RegistryIntegrityError: If a referenced blob or ledger chunk fails verification.
    """
    metric_row = _one(
        con,
        "SELECT * FROM metrics WHERE evaluation_id = ? AND metric_name = ? "
        "AND (CAST(? AS VARCHAR) IS NULL OR metric_window = CAST(? AS VARCHAR))",
        [evaluation_id, metric, window, window],
    )
    evaluation = _one(con, "SELECT * FROM evaluations WHERE evaluation_id = ?", [evaluation_id])
    attempt = _one(
        con, "SELECT * FROM run_attempts WHERE attempt_id = ?", [evaluation["attempt_id"]]
    )
    run = _one(con, "SELECT * FROM run_specs WHERE run_id = ?", [attempt["run_id"]])
    memberships = _table(
        con,
        "SELECT * FROM comparison_memberships WHERE run_id = ? ORDER BY study_id, arm_label, seed",
        [run["run_id"]],
    ).records()
    chunks = _table(
        con,
        "SELECT * FROM ledger_artifacts WHERE evaluation_id = ? AND table_name = ? "
        "ORDER BY chunk_index",
        [evaluation_id, event_table],
    ).records()
    try:
        config_path = str(blobs.verified_path(str(attempt["config_sha256"])))
    except ArtifactIntegrityError as exc:
        raise RegistryIntegrityError("configuration blob fails verification") from exc
    event_rows = _read_event_rows(blobs, chunks)
    return Lineage(
        metric=metric_row,
        evaluation=evaluation,
        attempt=attempt,
        run=run,
        memberships=tuple(memberships),
        config_path=config_path,
        ledger_chunks=tuple(chunks),
        event_table=event_table,
        event_rows=tuple(event_rows),
    )


def render(table: Table, fmt: str) -> str:
    """Render a query result as CSV, JSON or Markdown.

    Args:
        table: Query result.
        fmt: One of ``csv``, ``json`` or ``md``.

    Returns:
        The rendered text.

    Raises:
        ValueError: If the format is unknown.
    """
    if fmt == "json":
        return json.dumps(table.records(), indent=2, sort_keys=True, default=str) + "\n"
    if fmt == "csv":
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(table.columns)
        for row in table.rows:
            writer.writerow(["" if value is None else value for value in row])
        return buffer.getvalue()
    if fmt == "md":
        header = "| " + " | ".join(table.columns) + " |"
        divider = "| " + " | ".join("---" for _ in table.columns) + " |"
        lines = [header, divider]
        for row in table.rows:
            cells = ["" if value is None else str(value).replace("|", "\\|") for value in row]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n"
    raise ValueError(f"unknown format {fmt!r}; expected one of {FORMATS}")
