"""Read-only queries over the result registry, and the renderers that present them.

Every query runs parameterized SQL against an open read-only connection. The CSV,
JSON and Markdown outputs are all rendered from the same :class:`Table`, so no
output is maintained by hand. Missing values stay ``None`` in every format. A
missing value is never printed as zero.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from artifacts.blobs import BlobStore
from artifacts.integrity import ArtifactIntegrityError
from training.configuration.variant_registry import RunIdentity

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


def resolve_candidate_label_contract(
    con: duckdb.DuckDBPyConnection,
    *,
    blobs: BlobStore | None = None,
    study_id: str,
    run_id: str,
    dataset_id: str,
    protocol_sha256: str,
    mapping_set_id: str,
    contract_id: str,
) -> dict[str, Any]:
    """Resolve one label rule only through its exact registered mapping-set binding.

    Args:
        con: Read-only connection to the current registry projection.
        blobs: Blob store used to verify the bound protocol artifact bytes.
        study_id: Registered study identity.
        run_id: Run registered as a member of the study.
        dataset_id: Dataset identity expected by the caller.
        protocol_sha256: Digest of the expected registered protocol artifact.
        mapping_set_id: Content identity of the mapping inventory bound to this rule.
        contract_id: Content identity of the expected label contract.

    Returns:
        The registered contract row, including its validated rule fields.

    Raises:
        ValueError: If the dataset identity or digest arguments are invalid.
        LookupError: If the exact contract, mapping set, or pair registration is absent.
        RegistryIntegrityError: If the stored contract, protocol binding, or blob is invalid.
    """
    if not dataset_id.strip():
        raise ValueError("dataset_id must be non-empty and registered")
    for name, value in (
        ("protocol_sha256", protocol_sha256),
        ("mapping_set_id", mapping_set_id),
        ("contract_id", contract_id),
    ):
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    _resolve_candidate_horizon_mapping_set_record(
        con,
        study_id=study_id,
        run_id=run_id,
        dataset_id=dataset_id,
        protocol_sha256=protocol_sha256,
        mapping_set_id=mapping_set_id,
    )
    registration = _one(
        con,
        "SELECT registration_id, study_id, run_id, dataset_id, protocol_sha256, "
        "mapping_set_id, contract_id, payload_sha256 FROM candidate_label_registrations "
        "WHERE mapping_set_id = ? AND contract_id = ? AND study_id = ? AND run_id = ? "
        "AND dataset_id = ? AND protocol_sha256 = ?",
        (mapping_set_id, contract_id, study_id, run_id, dataset_id, protocol_sha256),
    )
    registration_payload = {
        key: registration[key]
        for key in (
            "study_id",
            "run_id",
            "dataset_id",
            "protocol_sha256",
            "mapping_set_id",
            "contract_id",
        )
    }
    registration_digest = hashlib.sha256(
        json.dumps(
            registration_payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()
    if (
        registration_digest != registration["registration_id"]
        or registration_digest != registration["payload_sha256"]
    ):
        raise RegistryIntegrityError("candidate label registration digest mismatch")
    row = _one(
        con,
        "SELECT c.contract_id, c.study_id, c.run_id, c.dataset_id, c.protocol_sha256, "
        "c.operator, c.threshold, c.input_unit, c.payload_sha256 FROM candidate_label_contracts c "
        "JOIN comparison_memberships m ON m.study_id = c.study_id AND m.run_id = c.run_id "
        "JOIN study_specs s ON s.study_id = c.study_id AND s.dataset_id = c.dataset_id "
        "WHERE c.contract_id = ? AND c.study_id = ? AND c.run_id = ? AND c.dataset_id = ? "
        "AND c.protocol_sha256 = ?",
        (contract_id, study_id, run_id, dataset_id, protocol_sha256),
    )
    if row["input_unit"] != "R" or row["operator"] not in {"gt", "gte", "lt", "lte"}:
        raise RegistryIntegrityError("registered candidate label contract has invalid semantics")
    payload = {
        key: row[key]
        for key in (
            "study_id",
            "run_id",
            "dataset_id",
            "protocol_sha256",
            "operator",
            "threshold",
            "input_unit",
        )
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if digest != contract_id or digest != row["payload_sha256"]:
        raise RegistryIntegrityError("registered candidate label contract digest mismatch")
    if blobs is None:
        raise RegistryIntegrityError("candidate label resolution requires verified protocol bytes")
    binding = con.execute(
        "SELECT 1 FROM protocol_bindings WHERE protocol_sha256 = ? AND study_id = ? AND run_id = ?",
        (protocol_sha256, study_id, run_id),
    ).fetchone()
    if binding is None:
        raise RegistryIntegrityError("candidate label protocol binding is missing")
    try:
        protocol_path = blobs.verified_path(protocol_sha256)
        protocol_bytes = protocol_path.read_bytes()
    except Exception as exc:
        raise RegistryIntegrityError("candidate label protocol blob is missing or corrupt") from exc
    if hashlib.sha256(protocol_bytes).hexdigest() != protocol_sha256:
        raise RegistryIntegrityError("candidate label protocol blob is missing or corrupt")
    return {**row, "mapping_set_id": mapping_set_id, "registration_id": registration_digest}


def _resolve_candidate_horizon_mapping_set_record(
    con: duckdb.DuckDBPyConnection,
    *,
    study_id: str,
    run_id: str,
    dataset_id: str,
    protocol_sha256: str,
    mapping_set_id: str,
    bar_grid_sha256: str | None = None,
) -> dict[str, Any]:
    """Resolve one registry mapping-set row and verify its canonical identity.

    Args:
        con: Read-only DuckDB connection to the registry projection.
        study_id: Registered study identity expected by the caller.
        run_id: Run identity bound to the mapping set.
        dataset_id: Dataset identity bound to the mapping set.
        protocol_sha256: Content hash of the registered label protocol.
        mapping_set_id: Content hash used to locate the exact mapping-set row.
        bar_grid_sha256: Optional bar-grid digest that further scopes the row.

    Returns:
        The verified mapping-set row, including its canonical mapping-ID inventory.

    Raises:
        RegistryIntegrityError: If the row digest or mapping-ID inventory is invalid.
    """
    sql = (
        "SELECT mapping_set_id, study_id, run_id, dataset_id, protocol_sha256, "
        "bar_grid_sha256, mapping_ids_json, payload_sha256 "
        "FROM candidate_horizon_mapping_sets WHERE mapping_set_id = ? AND study_id = ? "
        "AND run_id = ? AND dataset_id = ? AND protocol_sha256 = ?"
    )
    params: list[Any] = [mapping_set_id, study_id, run_id, dataset_id, protocol_sha256]
    if bar_grid_sha256 is not None:
        sql += " AND bar_grid_sha256 = ?"
        params.append(bar_grid_sha256)
    row = _one(con, sql, params)
    payload = {
        key: row[key]
        for key in (
            "study_id",
            "run_id",
            "dataset_id",
            "protocol_sha256",
            "bar_grid_sha256",
            "mapping_ids_json",
        )
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    if digest != mapping_set_id or digest != row["payload_sha256"]:
        raise RegistryIntegrityError("registered candidate horizon mapping-set digest mismatch")
    try:
        entries = json.loads(row["mapping_ids_json"])
    except (TypeError, json.JSONDecodeError) as exc:
        raise RegistryIntegrityError(
            "registered candidate horizon mapping-set inventory is invalid"
        ) from exc
    if not isinstance(entries, list) or not entries:
        raise RegistryIntegrityError("registered candidate horizon mapping-set inventory is empty")
    if any(
        not isinstance(item, list)
        or len(item) != 2
        or any(not isinstance(value, str) or not value.strip() for value in item)
        for item in entries
    ):
        raise RegistryIntegrityError(
            "registered candidate horizon mapping-set inventory is invalid"
        )
    if (
        entries != sorted(entries)
        or json.dumps(entries, separators=(",", ":"), ensure_ascii=False) != row["mapping_ids_json"]
    ):
        raise RegistryIntegrityError(
            "registered candidate horizon mapping-set inventory is not canonical"
        )
    if len({item[0] for item in entries}) != len(entries) or len(
        {item[1] for item in entries}
    ) != len(entries):
        raise RegistryIntegrityError(
            "registered candidate horizon mapping-set inventory has duplicates"
        )
    return row


def resolve_candidate_horizon_mapping(
    con: duckdb.DuckDBPyConnection,
    *,
    blobs: BlobStore | None = None,
    study_id: str,
    run_id: str,
    dataset_id: str,
    protocol_sha256: str,
    proposal_id: str,
    mapping_id: str,
    bar_grid_sha256: str,
) -> dict[str, Any]:
    """Resolve one exact, content-addressed concrete proposal cutoff mapping.

    Args:
        con: Read-only connection to the current registry projection.
        blobs: Blob store used to verify the bound protocol artifact bytes.
        study_id: Expected registered study identity.
        run_id: Expected member run identity.
        dataset_id: Expected dataset registered to the study.
        protocol_sha256: Expected bound protocol artifact digest.
        proposal_id: Proposal whose concrete mapping is requested.
        mapping_id: Expected content identity of the mapping row.
        bar_grid_sha256: Expected complete M1 grid digest.

    Returns:
        The verified mapping row with context, proposal, anchor, cutoff, and grid digest.

    Raises:
        ValueError: If a required identity or digest has invalid syntax.
        LookupError: If no row matches the exact expected context.
        RegistryIntegrityError: If content identity, timestamps, protocol binding, or blob bytes
            fail verification.
    """
    if not dataset_id.strip() or not proposal_id.strip():
        raise ValueError("dataset_id and proposal_id must be non-empty")
    for name, value in (
        ("protocol_sha256", protocol_sha256),
        ("mapping_id", mapping_id),
        ("bar_grid_sha256", bar_grid_sha256),
    ):
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    row = _one(
        con,
        "SELECT h.mapping_id, h.study_id, h.run_id, h.dataset_id, h.protocol_sha256, "
        "h.proposal_id, h.anchor_at, h.cutoff_at, h.bar_grid_sha256, h.payload_sha256 "
        "FROM candidate_horizon_mappings h "
        "JOIN comparison_memberships m ON m.study_id = h.study_id AND m.run_id = h.run_id "
        "JOIN study_specs s ON s.study_id = h.study_id AND s.dataset_id = h.dataset_id "
        "WHERE h.mapping_id = ? AND h.study_id = ? AND h.run_id = ? AND h.dataset_id = ? "
        "AND h.protocol_sha256 = ? AND h.proposal_id = ? AND h.bar_grid_sha256 = ?",
        (mapping_id, study_id, run_id, dataset_id, protocol_sha256, proposal_id, bar_grid_sha256),
    )
    payload = {
        key: row[key]
        for key in (
            "study_id",
            "run_id",
            "dataset_id",
            "protocol_sha256",
            "proposal_id",
            "anchor_at",
            "cutoff_at",
            "bar_grid_sha256",
        )
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if digest != mapping_id or digest != row["payload_sha256"]:
        raise RegistryIntegrityError("registered candidate horizon mapping digest mismatch")
    try:
        anchor = datetime.fromisoformat(str(row["anchor_at"]).replace("Z", "+00:00"))
        cutoff = datetime.fromisoformat(str(row["cutoff_at"]).replace("Z", "+00:00"))
    except ValueError as exc:
        raise RegistryIntegrityError("registered candidate horizon timestamps are invalid") from exc
    if anchor.tzinfo is None or cutoff.tzinfo is None:
        raise RegistryIntegrityError(
            "registered candidate horizon timestamps must be timezone-aware"
        )
    if cutoff < anchor:
        raise RegistryIntegrityError("registered candidate horizon cutoff precedes its anchor")
    if blobs is None:
        raise RegistryIntegrityError(
            "candidate horizon resolution requires verified protocol bytes"
        )
    binding = con.execute(
        "SELECT 1 FROM protocol_bindings WHERE protocol_sha256 = ? AND study_id = ? AND run_id = ?",
        (protocol_sha256, study_id, run_id),
    ).fetchone()
    if binding is None:
        raise RegistryIntegrityError("candidate horizon protocol binding is missing")
    try:
        protocol_bytes = blobs.verified_path(protocol_sha256).read_bytes()
    except Exception as exc:
        raise RegistryIntegrityError(
            "candidate horizon protocol blob is missing or corrupt"
        ) from exc
    if hashlib.sha256(protocol_bytes).hexdigest() != protocol_sha256:
        raise RegistryIntegrityError("candidate horizon protocol blob is missing or corrupt")
    return row


def resolve_candidate_horizon_mapping_from_set(
    con: duckdb.DuckDBPyConnection,
    *,
    blobs: BlobStore,
    study_id: str,
    run_id: str,
    dataset_id: str,
    protocol_sha256: str,
    mapping_set_id: str,
    proposal_id: str,
    bar_grid_sha256: str,
) -> dict[str, Any]:
    """Resolve one proposal only through its exact registered mapping-set inventory.

    Args:
        con: Read-only connection to the current registry projection.
        blobs: Blob store used to verify bound protocol artifact bytes.
        study_id: Expected registered study identity.
        run_id: Expected member run identity.
        dataset_id: Expected dataset registered to the study.
        protocol_sha256: Expected bound protocol artifact digest.
        mapping_set_id: Expected content identity of the immutable inventory.
        proposal_id: Proposal whose mapping must appear in that inventory.
        bar_grid_sha256: Expected complete M1 grid digest.

    Returns:
        The verified concrete proposal mapping row selected by exact inventory membership.

    Raises:
        LookupError: If the exact mapping set is absent or the proposal is not an inventory member.
        RegistryIntegrityError: If inventory identity, canonical shape, uniqueness, mapping row,
            protocol binding, or protocol bytes fail verification.
    """
    row = _one(
        con,
        "SELECT mapping_set_id, study_id, run_id, dataset_id, protocol_sha256, "
        "bar_grid_sha256, mapping_ids_json, payload_sha256 "
        "FROM candidate_horizon_mapping_sets WHERE mapping_set_id = ? AND study_id = ? "
        "AND run_id = ? AND dataset_id = ? AND protocol_sha256 = ? AND bar_grid_sha256 = ?",
        (mapping_set_id, study_id, run_id, dataset_id, protocol_sha256, bar_grid_sha256),
    )
    payload = {
        key: row[key]
        for key in (
            "study_id",
            "run_id",
            "dataset_id",
            "protocol_sha256",
            "bar_grid_sha256",
            "mapping_ids_json",
        )
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if digest != mapping_set_id or digest != row["payload_sha256"]:
        raise RegistryIntegrityError("registered candidate horizon mapping-set digest mismatch")
    try:
        entries = json.loads(row["mapping_ids_json"])
    except (TypeError, json.JSONDecodeError) as exc:
        raise RegistryIntegrityError(
            "registered candidate horizon mapping-set inventory is invalid"
        ) from exc
    if not isinstance(entries, list) or not entries:
        raise RegistryIntegrityError("registered candidate horizon mapping-set inventory is empty")
    if any(
        not isinstance(item, list)
        or len(item) != 2
        or any(not isinstance(value, str) or not value.strip() for value in item)
        for item in entries
    ):
        raise RegistryIntegrityError(
            "registered candidate horizon mapping-set inventory is invalid"
        )
    if entries != sorted(entries):
        raise RegistryIntegrityError(
            "registered candidate horizon mapping-set inventory is not canonical"
        )
    if len({item[0] for item in entries}) != len(entries) or len(
        {item[1] for item in entries}
    ) != len(entries):
        raise RegistryIntegrityError(
            "registered candidate horizon mapping-set inventory has duplicates"
        )
    mapping_ids = {item[0]: item[1] for item in entries}
    if proposal_id not in mapping_ids:
        raise LookupError("proposal is absent from the registered horizon mapping set")
    return resolve_candidate_horizon_mapping(
        con,
        blobs=blobs,
        study_id=study_id,
        run_id=run_id,
        dataset_id=dataset_id,
        protocol_sha256=protocol_sha256,
        proposal_id=proposal_id,
        mapping_id=mapping_ids[proposal_id],
        bar_grid_sha256=bar_grid_sha256,
    )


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
    "WITH lifecycle AS ("
    "SELECT s.attempt_id, s.run_id, t.engineering_status AS terminal_status, "
    "t.failure_reason AS terminal_failure_reason "
    "FROM run_attempt_events AS s "
    "LEFT JOIN run_attempt_events AS t ON t.attempt_id = s.attempt_id "
    "AND t.phase = 'terminal' "
    "WHERE s.phase = 'start'"
    ") "
    "SELECT a.attempt_id, a.run_id, "
    "CASE WHEN l.attempt_id IS NOT NULL AND l.terminal_status IS NULL "
    "THEN 'unresolved' ELSE a.engineering_status END AS engineering_status, "
    "a.scientific_outcome, "
    "CASE WHEN l.attempt_id IS NOT NULL AND l.terminal_status IS NULL "
    "THEN 'no terminal lifecycle event was recorded' ELSE a.failure_reason END AS failure_reason "
    "FROM run_attempts AS a LEFT JOIN lifecycle AS l ON l.attempt_id = a.attempt_id "
    "WHERE a.engineering_status <> 'succeeded' OR a.scientific_outcome = 'not_evaluated' "
    "OR (l.attempt_id IS NOT NULL AND l.terminal_status IS NULL) "
    "UNION ALL "
    "SELECT l.attempt_id, l.run_id, "
    "COALESCE(l.terminal_status, 'unresolved') AS engineering_status, "
    "'not_evaluated' AS scientific_outcome, "
    "CASE WHEN l.terminal_status IS NULL "
    "THEN 'no terminal lifecycle event was recorded' ELSE l.terminal_failure_reason END "
    "AS failure_reason "
    "FROM lifecycle AS l LEFT JOIN run_attempts AS a ON a.attempt_id = l.attempt_id "
    "WHERE a.attempt_id IS NULL "
    "ORDER BY attempt_id"
)


def incomplete_attempts(con: duckdb.DuckDBPyConnection) -> Table:
    """Return failed, unevaluated, or lifecycle-unresolved attempts.

    A start event without a terminal event is labelled ``unresolved`` because the registry
    cannot distinguish a currently running process from one that exited before recording
    completion.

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


def registered_run_identity(
    con: duckdb.DuckDBPyConnection, *, study_id: str, run_id: str
) -> RunIdentity:
    """Resolve one run identity only when the exact run belongs to the study.

    Args:
        con: Current read-only registry connection.
        study_id: Registered study expected to own the run.
        run_id: Canonical run key requested by the caller.

    Returns:
        The run identity reconstructed from its canonical ``run_specs`` row.

    Raises:
        RegistryIntegrityError: If the exact study/run membership or unique run row is absent.
    """
    if not study_id or not run_id:
        raise RegistryIntegrityError("study_id and run_id are required for registered identity")
    try:
        row = _one(
            con,
            "SELECT DISTINCT r.design_id, r.seed, r.run_id, r.resume_id "
            "FROM run_specs r JOIN comparison_memberships m ON m.run_id = r.run_id "
            "WHERE m.study_id = ? AND m.run_id = ?",
            [study_id, run_id],
        )
    except LookupError as exc:
        raise RegistryIntegrityError(
            "exact study/run membership does not resolve to one canonical run"
        ) from exc
    return RunIdentity(
        design_id=str(row["design_id"]),
        seed=int(row["seed"]),
        run_id=str(row["run_id"]),
        resume_id=str(row["resume_id"]),
    )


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
