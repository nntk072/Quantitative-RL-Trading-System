"""Publish immutable partitioned bars, quotes, features, and futures event datasets.

Legacy partitions use ``source/instrument/event_kind/date``. Futures event partitions add
``venue/root/contract/schema`` dimensions and use UTC event date until the calendar owner can
resolve a trading date. Datasets are staged in a temporary directory and published by one atomic
rename. Identity is the SHA-256 of the canonical manifest; interrupted publication leaves no
published directory.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from artifacts.atomic import write_text_atomic
from market_data.arrow_schemas import (
    BAR_SCHEMA,
    QUOTE_SCHEMA,
    SCHEMA_VERSION,
    RowProblem,
    mt5_export_to_bars,
    validate_quotes,
)
from market_data.contracts import FinalizedCaptureIdentity
from market_data.event_schemas import (
    DEPTH_EVENT_SCHEMA,
    FEATURE_ROW_SCHEMA,
    FUTURES_BAR_SCHEMA,
    FUTURES_ROLL_LEDGER_SCHEMA,
    FUTURES_ROLL_LEDGER_SCHEMA_ID,
    FUTURES_TRADE_SCHEMA,
    LEGACY_DEPTH_EVENT_SCHEMA,
    LEGACY_FUTURES_TRADE_SCHEMA,
    validate_depth_events,
    validate_feature_rows,
    validate_futures_bars,
    validate_futures_roll_ledger,
    validate_futures_trades,
)
from market_data.futures.rollover import (
    FuturesFeatureIdentity,
    RollOpportunityCompletenessWitness,
    roll_opportunity_witness_set_sha256,
)
from market_data.futures.specs import InstrumentMaster, InstrumentSpec
from market_data.sequence_continuity import (
    SequenceContinuityResult,
    SequenceDomainDeclaration,
    SequenceObservation,
    reconcile_sequence_continuity,
    validate_sequence_continuity_metadata,
)

LAYOUT_VERSION = "partitioned-bars.v1"
MANIFEST_NAME = "_manifest.json"
_NS_PER_DAY = 86_400 * 1_000_000_000
_FUTURES_FEATURE_IDENTITY_KEYS = frozenset(
    {
        "contract_mapping_sha256",
        "calendar_revision_sha256",
        "roll_rule_id",
        "roll_rule_sha256",
        "roll_ledger_sha256",
        "content_sha256",
        "roll_opportunity_witness_sha256",
    }
)
_PARTITION_PATTERN = re.compile(
    r"source=(?P<source>[^/]+)/instrument=(?P<instrument>[^/]+)/event_kind=(?P<event_kind>[^/]+)"
    r"/date=(?P<date>\d{4}-\d{2}-\d{2})/part-0000\.parquet"
)
_FUTURES_PARTITION_PATTERN = re.compile(
    r"venue=(?P<venue>[^/]+)/root=(?P<root>[^/]+)/contract=(?P<contract>[^/]+)/"
    r"schema=(?P<schema>[^/]+)/source=(?P<source>[^/]+)/instrument=(?P<instrument>[^/]+)/"
    r"event_kind=(?P<event_kind>[^/]+)/date=(?P<date>\d{4}-\d{2}-\d{2})/part-0000\.parquet"
)
_KIND_SCHEMA: dict[str, pa.Schema] = {
    "bar": BAR_SCHEMA,
    "quote": QUOTE_SCHEMA,
    "feature": FEATURE_ROW_SCHEMA,
    "futures_trade": FUTURES_TRADE_SCHEMA,
    "depth": DEPTH_EVENT_SCHEMA,
    "futures_bar": FUTURES_BAR_SCHEMA,
    "futures_roll_ledger": FUTURES_ROLL_LEDGER_SCHEMA,
}
"""Physical schema each verifiable event kind must carry in every listed partition."""
_KIND_SOURCE_COLUMN: dict[str, str] = {
    "bar": "source_id",
    "quote": "source_id",
    "feature": "feature_set_id",
    "futures_trade": "source_id",
    "depth": "source_id",
    "futures_bar": "source_id",
    "futures_roll_ledger": "source_id",
}
"""Column that must equal the manifest source identity: ``feature_set_id`` for feature rows."""


@dataclass(frozen=True, slots=True)
class PublishedDataset:
    """A published dataset directory, its identity and its total row count."""

    path: Path
    identity: str
    row_count: int


class DatasetResolutionError(ValueError):
    """A published dataset failed its identity, layout or content check."""


@dataclass(frozen=True, slots=True)
class PartitionEntry:
    """One partition file listed by a dataset manifest."""

    path: str
    date: str
    row_count: int
    content_sha256: str


@dataclass(frozen=True, slots=True)
class SessionCoverageReceipt:
    """Manifest-bound declaration of source-scope coverage for venue sessions.

    Provenance is deliberately fixed to ``unknown`` until a trusted publisher path
    can authenticate the source. A structurally complete receipt is not source
    authentication and cannot by itself close the scientific acceptance gate.
    """

    requested_start_date: str
    requested_end_date_exclusive: str
    calendar_id: str
    calendar_revision_sha256: str
    source_scope: str
    session_status: tuple[tuple[str, str], ...]
    provenance: str = "unknown"

    def __post_init__(self) -> None:
        """Validate canonical range, identity, and per-session statuses."""
        from datetime import date

        start = date.fromisoformat(self.requested_start_date)
        end = date.fromisoformat(self.requested_end_date_exclusive)
        if end <= start:
            raise ValueError("coverage interval must be non-empty and half-open")
        if not self.calendar_id or not self.source_scope:
            raise ValueError("coverage calendar and source scope are required")
        _check_sha256(self.calendar_revision_sha256, "calendar_revision_sha256")
        if self.provenance != "unknown":
            raise ValueError("coverage provenance must remain unknown until authenticated")
        dates = tuple(day for day, _ in self.session_status)
        if dates != tuple(sorted(set(dates))):
            raise ValueError("coverage sessions must be sorted and unique")
        if any(status not in {"observed", "gap"} for _, status in self.session_status):
            raise ValueError("coverage status must be observed or gap")
        if any(
            not self.requested_start_date <= day < self.requested_end_date_exclusive
            for day in dates
        ):
            raise ValueError("coverage session lies outside requested interval")

    def to_metadata(self) -> dict[str, Any]:
        """Return canonical manifest metadata for this receipt.

        Returns:
            Receipt fields and a SHA-256 digest of their canonical JSON encoding.
        """
        value = {
            "requested_start_date": self.requested_start_date,
            "requested_end_date_exclusive": self.requested_end_date_exclusive,
            "calendar_id": self.calendar_id,
            "calendar_revision_sha256": self.calendar_revision_sha256,
            "source_scope": self.source_scope,
            "session_status": [[day, status] for day, status in self.session_status],
            "provenance": self.provenance,
        }
        canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        value["receipt_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return value

    @classmethod
    def from_metadata(cls, value: Any) -> SessionCoverageReceipt:
        """Parse and validate manifest coverage metadata.

        Args:
            value: Decoded metadata object with exactly the receipt fields and digest.

        Returns:
            The validated immutable session coverage receipt.

        Raises:
            ValueError: If fields, row shapes, values, or the receipt digest are invalid.
        """
        if not isinstance(value, dict):
            raise ValueError("coverage receipt must be an object")
        expected = {
            "requested_start_date",
            "requested_end_date_exclusive",
            "calendar_id",
            "calendar_revision_sha256",
            "source_scope",
            "session_status",
            "provenance",
            "receipt_sha256",
        }
        if set(value) != expected or not isinstance(value["session_status"], list):
            raise ValueError("coverage receipt fields are incomplete")
        rows = value["session_status"]
        if any(not isinstance(row, list) or len(row) != 2 for row in rows):
            raise ValueError("coverage session status rows are invalid")
        receipt = cls(
            requested_start_date=value["requested_start_date"],
            requested_end_date_exclusive=value["requested_end_date_exclusive"],
            calendar_id=value["calendar_id"],
            calendar_revision_sha256=value["calendar_revision_sha256"],
            source_scope=value["source_scope"],
            session_status=tuple((row[0], row[1]) for row in rows),
            provenance=value["provenance"],
        )
        if receipt.to_metadata() != value:
            raise ValueError("coverage receipt content hash is invalid")
        return receipt


@dataclass(frozen=True, slots=True)
class ResolvedDataset:
    """A dataset resolved from the manifest-listed partitions.

    Attributes:
        root: Published immutable dataset directory.
        identity: SHA-256 identity encoded by the manifest directory name.
        source_id: Feed/source identity recorded in the manifest.
        instrument_id: Local instrument identity recorded in the manifest.
        event_kind: Registered physical event layout.
        row_count: Sum of manifest partition row counts.
        partitions: Manifest-listed paths, UTC event dates, row counts, and content hashes.
        venue: Effective futures venue, absent for legacy datasets.
        instrument_root: Futures product root, absent for legacy datasets.
        contract_code: Futures contract code, absent for legacy datasets.
        instrument_master_sha256: Semantic reference-master hash for futures datasets.
        schema_id: Futures event schema identity, absent for legacy datasets.
    """

    root: Path
    identity: str
    source_id: str
    instrument_id: str
    event_kind: str
    row_count: int
    partitions: tuple[PartitionEntry, ...]
    venue: str | None = None
    instrument_root: str | None = None
    contract_code: str | None = None
    instrument_master_sha256: str | None = None
    schema_id: str | None = None
    futures_feature_identity: FuturesFeatureIdentity | None = None
    sequence_continuity: SequenceContinuityResult | None = None
    session_coverage: SessionCoverageReceipt | None = None
    roll_opportunity_witnesses: tuple[RollOpportunityCompletenessWitness, ...] | None = None


def read_mt5_export(path: Path) -> pd.DataFrame:
    """Read an MT5 chart export file into a DataFrame.

    Args:
        path: Path to the tab-separated export.

    Returns:
        Raw export rows as a DataFrame.
    """
    return pd.read_csv(path, sep="\t", dtype=str).rename(columns=lambda name: name.strip("<>"))


def write_partition(table: pa.Table, path: Path) -> None:
    """Write one partition table to a Parquet file.

    Args:
        table: Arrow table to write.
        path: Destination file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def _sha256(data: bytes) -> str:
    """Return the SHA-256 hex digest of the given bytes.

    Args:
        data: Bytes to hash.

    Returns:
        Hex digest string.
    """
    return hashlib.sha256(data).hexdigest()


def _ipc_bytes(table: pa.Table) -> bytes:
    """Serialize an Arrow table to Arrow IPC stream bytes.

    Args:
        table: Arrow table to serialize.

    Returns:
        IPC stream bytes.
    """
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    payload: bytes = sink.getvalue().to_pybytes()
    return payload


def _canonical_list_names(table: pa.Table) -> pa.Table:
    """Rename top-level list children to ``item`` so Parquet's ``element`` naming cannot change a hash.

    Args:
        table: Table whose list columns may carry a different child name after a round trip.

    Returns:
        The table cast to the canonical child naming, or the input when it already matches.
    """
    fields = []
    renamed = False
    for field in table.schema:
        if pa.types.is_list(field.type) and field.type.value_field.name != "item":
            value = field.type.value_field
            canonical = pa.list_(pa.field("item", value.type, value.nullable))
            fields.append(pa.field(field.name, canonical, field.nullable))
            renamed = True
        else:
            fields.append(field)
    return table.cast(pa.schema(fields)) if renamed else table


def partition_content_sha256(table: pa.Table) -> str:
    """Return the layout-independent content hash of a partition table.

    Chunks are combined first, so an in-memory table and its Parquet round trip (which may split
    row groups into several chunks) hash identically. List child names are canonicalized because
    Parquet stores a list child as ``element``; tables without list columns hash as before.

    Args:
        table: Partition table.

    Returns:
        Hex SHA-256 digest of the combined Arrow IPC stream.
    """
    return _sha256(_ipc_bytes(_canonical_list_names(table.combine_chunks())))


def _partitions(
    table: pa.Table,
    source_id: str,
    instrument_id: str,
    event_kind: str,
    *,
    path_prefix: str = "",
) -> list[tuple[str, pa.Table]]:
    """Split rows into (relative path, partition table) pairs ordered by UTC date.

    Args:
        table: Normalized bar table.
        source_id: Source identity.
        instrument_id: Instrument identity.
        event_kind: Event kind, for example bar.
        path_prefix: Optional versioned futures identity dimensions.

    Returns:
        List of (relative path, partition table) pairs.
    """
    days = table.column("event_time").cast(pa.int64()).to_numpy() // _NS_PER_DAY
    parts: list[tuple[str, pa.Table]] = []
    for day in np.unique(days):
        date = np.datetime64(int(day), "D").astype(str)
        relative = (
            f"{path_prefix}source={source_id}/instrument={instrument_id}/event_kind={event_kind}"
            f"/date={date}/part-0000.parquet"
        )
        parts.append((relative, table.filter(pa.array(days == day))))
    return parts


def _canonical_manifest(
    *,
    source_sha256: str,
    source_id: str,
    instrument_id: str,
    event_kind: str,
    partitions: list[tuple[str, pa.Table]],
    metadata: dict[str, Any] | None = None,
) -> str:
    """Build the canonical manifest JSON for a dataset.

    Args:
        source_sha256: SHA-256 of the source file.
        source_id: Source identity.
        instrument_id: Instrument identity.
        event_kind: Event kind.
        partitions: Partition pairs from _partitions.
        metadata: Optional versioned identity fields added to the manifest.

    Returns:
        Canonical JSON text of the manifest.
    """
    entries = [
        {"path": rel, "row_count": part.num_rows, "content_sha256": partition_content_sha256(part)}
        for rel, part in partitions
    ]
    entries.sort(key=lambda entry: entry["path"])
    manifest: dict[str, Any] = {
        "layout": LAYOUT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "source_sha256": source_sha256,
        "source_id": source_id,
        "instrument_id": instrument_id,
        "event_kind": event_kind,
        "row_count": sum(entry["row_count"] for entry in entries),
        "partitions": entries,
    }
    if metadata is not None:
        manifest.update(metadata)
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"


def publish_bars_dataset(
    csv_path: Path,
    store: Path,
    *,
    instrument_id: str,
    timeframe: str,
    source_id: str = "mt5-export",
    event_kind: str = "bar",
) -> PublishedDataset:
    """Convert an MT5 chart export and publish it as an identity-named partitioned dataset.

    Args:
        csv_path: MT5 export file to convert.
        store: Root folder for published datasets.
        instrument_id: Instrument identity.
        timeframe: Native timeframe label, for example M1.
        source_id: Source identity.
        event_kind: Event kind.

    Returns:
        PublishedDataset with the identity and partition counts.
    """
    with csv_path.open("rb") as handle:
        source_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    table, problems = mt5_export_to_bars(
        read_mt5_export(csv_path),
        instrument_id=instrument_id,
        timeframe=timeframe,
        source_id=source_id,
    )
    if problems:
        raise ValueError(f"{len(problems)} rows failed bar validation; first: {problems[0]}")
    return _publish_partitions(
        table,
        store,
        source_sha256=source_sha256,
        source_id=source_id,
        instrument_id=instrument_id,
        event_kind=event_kind,
    )


def _check_identifier(value: str, name: str) -> None:
    """Reject identities that cannot appear as one path segment of the partition layout.

    Args:
        value: Identity text.
        name: Field name for the error message.

    Raises:
        ValueError: When the value is empty or contains a path separator.
    """
    if not value or "/" in value:
        raise ValueError(f"{name} must be non-empty and contain no '/': {value!r}")


def _require_single(table: pa.Table, column: str, expected: str) -> None:
    """Require every row of a column to carry the expected identity; an empty table passes.

    Args:
        table: Table to check.
        column: Identity column name.
        expected: Identity the publisher was called with.

    Raises:
        ValueError: When any row carries a different identity.
    """
    values = set(table.column(column).to_pylist())
    if values and values != {expected}:
        raise ValueError(f"{column} must be {expected!r} on every row; found {sorted(values)!r}")


def publish_quote_dataset(
    table: pa.Table, store: Path, *, instrument_id: str, source_id: str
) -> PublishedDataset:
    """Publish a normalized quote table as an identity-named partitioned dataset.

    Rows must use QUOTE_SCHEMA, carry the given instrument and source on every row, and pass
    :func:`market_data.arrow_schemas.validate_quotes`. One-sided quotes stay null, never zero.

    Args:
        table: Normalized quote table.
        store: Root folder for published datasets.
        instrument_id: Instrument identity written to every row.
        source_id: Source identity written to every row.

    Returns:
        PublishedDataset with the identity and row count.

    Raises:
        ValueError: On a schema mismatch, a foreign identity, an invalid identifier, or any row
            that fails quote validation.
    """
    _check_identifier(instrument_id, "instrument_id")
    _check_identifier(source_id, "source_id")
    if not table.schema.equals(QUOTE_SCHEMA):
        raise ValueError("quote table must use QUOTE_SCHEMA")
    _require_single(table, "instrument_id", instrument_id)
    _require_single(table, "source_id", source_id)
    problems = validate_quotes(table)
    if problems:
        raise ValueError(f"{len(problems)} quote rows failed validation; first: {problems[0]}")
    return _publish_partitions(
        table,
        store,
        source_sha256=partition_content_sha256(table),
        source_id=source_id,
        instrument_id=instrument_id,
        event_kind="quote",
    )


def publish_feature_row_dataset(
    table: pa.Table,
    store: Path,
    *,
    feature_set_id: str,
    instrument_id: str,
    feature_names: Sequence[str],
) -> PublishedDataset:
    """Publish one feature set's rows as an identity-named partitioned dataset.

    The feature set identity is the partition source, so it must match every row's
    ``feature_set_id``. Rows must pass :func:`market_data.event_schemas.validate_feature_rows` for
    the declared output names.

    Args:
        table: Feature-row table with FEATURE_ROW_SCHEMA.
        store: Root folder for published datasets.
        feature_set_id: Feature set identity; the partition source.
        instrument_id: Instrument identity written to every row.
        feature_names: Output names of the feature set in manifest order.

    Returns:
        PublishedDataset with the identity and row count.

    Raises:
        ValueError: On a schema mismatch, a foreign identity, an invalid identifier, a width
            mismatch, or any row that fails feature validation.
    """
    _check_identifier(feature_set_id, "feature_set_id")
    _check_identifier(instrument_id, "instrument_id")
    if not table.schema.equals(FEATURE_ROW_SCHEMA):
        raise ValueError("feature-row table must use FEATURE_ROW_SCHEMA")
    _require_single(table, "feature_set_id", feature_set_id)
    _require_single(table, "instrument_id", instrument_id)
    problems = validate_feature_rows(table, feature_names)
    if problems:
        raise ValueError(f"{len(problems)} feature rows failed validation; first: {problems[0]}")
    return _publish_partitions(
        table,
        store,
        source_sha256=partition_content_sha256(table),
        source_id=feature_set_id,
        instrument_id=instrument_id,
        event_kind="feature",
    )


def publish_futures_trade_dataset(
    table: pa.Table,
    store: Path,
    *,
    instrument_master: InstrumentMaster,
    instrument_id: str,
    source_id: str,
    raw_source_sha256: str,
    request_sha256: str,
    source_version: str,
    sequence_declaration: SequenceDomainDeclaration | None = None,
    capture_identity: FinalizedCaptureIdentity | None = None,
) -> PublishedDataset:
    """Publish validated exact-tick trades bound to effective-dated contract metadata.

    Records are partitioned by UTC event date and by venue, root, contract, and schema. The
    manifest includes the semantic instrument-master hash, so a corrected reference master
    creates a distinct immutable dataset identity.

    Args:
        table: Trades using :data:`market_data.event_schemas.FUTURES_TRADE_SCHEMA`.
        store: Root directory for immutable partitioned datasets.
        instrument_master: Effective-dated reference definitions used to validate every event.
        instrument_id: Local instrument identity carried by every row.
        source_id: Feed/source identity carried by every row.
        raw_source_sha256: SHA-256 of the exact immutable source receipt bytes.
        request_sha256: SHA-256 of the canonical source request and mapping options.
        source_version: Immutable provider/decoder version identifier.
        sequence_declaration: Explicit provider sequence contract; ``None`` records unknown continuity.
        capture_identity: Optional closed-capture identity, verified against its raw payload before publication.

    Returns:
        Published directory, manifest identity, and row count.

    Raises:
        KeyError: If a trade event has no effective instrument definition.
        ValueError: If the schema, source, venue, or any trade row is invalid.
    """
    return _publish_futures_event_dataset(
        table,
        store,
        instrument_master=instrument_master,
        instrument_id=instrument_id,
        source_id=source_id,
        raw_source_sha256=raw_source_sha256,
        request_sha256=request_sha256,
        source_version=source_version,
        event_kind="futures_trade",
        schema=FUTURES_TRADE_SCHEMA,
        validator=validate_futures_trades,
        sequence_declaration=sequence_declaration,
        capture_identity=capture_identity,
    )


def publish_depth_event_dataset(
    table: pa.Table,
    store: Path,
    *,
    instrument_master: InstrumentMaster,
    instrument_id: str,
    source_id: str,
    raw_source_sha256: str,
    request_sha256: str,
    source_version: str,
    sequence_declaration: SequenceDomainDeclaration | None = None,
    capture_identity: FinalizedCaptureIdentity | None = None,
) -> PublishedDataset:
    """Publish validated futures depth events without inventing order identities.

    Records are partitioned by UTC event date and by venue, root, contract, and schema. Nullable
    ``order_id`` remains null for market-by-price sources; order identifiers are retained only
    when the source provides actual order identity.

    Args:
        table: Snapshot, delta, or reset events using :data:`DEPTH_EVENT_SCHEMA`.
        store: Root directory for immutable partitioned datasets.
        instrument_master: Effective-dated reference definitions used to validate every event.
        instrument_id: Local instrument identity carried by every row.
        source_id: Feed/source identity carried by every row.
        raw_source_sha256: SHA-256 of the exact immutable source receipt bytes.
        request_sha256: SHA-256 of the canonical source request and mapping options.
        source_version: Immutable provider/decoder version identifier.
        sequence_declaration: Explicit provider sequence contract; ``None`` records unknown continuity.
        capture_identity: Optional closed-capture identity, verified against its raw payload before publication.

    Returns:
        Published directory, manifest identity, and row count.

    Raises:
        KeyError: If a depth event has no effective instrument definition.
        ValueError: If the schema, source, venue, or any depth event is invalid.
    """
    return _publish_futures_event_dataset(
        table,
        store,
        instrument_master=instrument_master,
        instrument_id=instrument_id,
        source_id=source_id,
        raw_source_sha256=raw_source_sha256,
        request_sha256=request_sha256,
        source_version=source_version,
        event_kind="depth",
        schema=DEPTH_EVENT_SCHEMA,
        validator=validate_depth_events,
        sequence_declaration=sequence_declaration,
        capture_identity=capture_identity,
    )


def publish_futures_bar_dataset(
    table: pa.Table,
    store: Path,
    *,
    instrument_master: InstrumentMaster,
    instrument_id: str,
    source_id: str,
    raw_source_sha256: str,
    request_sha256: str,
    source_version: str,
    sequence_declaration: SequenceDomainDeclaration | None = None,
    session_coverage: SessionCoverageReceipt | None = None,
    capture_identity: FinalizedCaptureIdentity | None = None,
) -> PublishedDataset:
    """Publish raw completed futures bars with exact ticks and causal availability.

    Args:
        table: Non-empty completed-bar rows using :data:`FUTURES_BAR_SCHEMA`.
        store: Root directory for immutable partitioned event datasets.
        instrument_master: Effective-dated definitions used to validate each bar.
        instrument_id: Local instrument identity expected in every row.
        source_id: Historical feed identity expected in every row.
        raw_source_sha256: Digest of the verified raw archive receipt.
        request_sha256: Digest of the canonical historical request.
        source_version: Immutable decoder/provider version bound to the manifest.
        sequence_declaration: Explicit provider sequence contract; ``None`` records unknown continuity.
        session_coverage: Optional per-session source-scope receipt. Its provenance remains unknown.
        capture_identity: Optional closed-capture identity, verified against its raw payload before publication.

    Returns:
        Published directory, manifest identity, and row count.

    Raises:
        KeyError: If no instrument definition is effective for a bar timestamp.
        ValueError: If the schema, source identity, or a futures-bar row is invalid.
    """
    return _publish_futures_event_dataset(
        table,
        store,
        instrument_master=instrument_master,
        instrument_id=instrument_id,
        source_id=source_id,
        raw_source_sha256=raw_source_sha256,
        request_sha256=request_sha256,
        source_version=source_version,
        event_kind="futures_bar",
        schema=FUTURES_BAR_SCHEMA,
        validator=validate_futures_bars,
        session_coverage=session_coverage,
        sequence_declaration=sequence_declaration,
        capture_identity=capture_identity,
    )


def publish_futures_roll_ledger_dataset(
    table: pa.Table,
    store: Path,
    *,
    instrument_master: InstrumentMaster,
    instrument_id: str,
    source_id: str,
    raw_source_sha256: str,
    request_sha256: str,
    source_version: str,
    requested_start_date: str,
    requested_end_date_exclusive: str,
    calendar_id: str,
    calendar_revision_sha256: str,
    expected_session_dates: Sequence[str],
    capture_identity: FinalizedCaptureIdentity | None = None,
) -> PublishedDataset:
    """Publish per-session roll-ledger coverage rows, retaining unknown provenance.

    Args:
        table: Per-session source-coverage rows in the roll-ledger schema.
        store: Immutable partition root.
        instrument_master: Effective-dated reference master for the rows.
        instrument_id: Futures instrument identity.
        source_id: Source identity.
        raw_source_sha256: Digest of supplied source receipt bytes.
        request_sha256: Digest of the source request.
        source_version: Decoder/provider version label.
        requested_start_date: Inclusive ISO date of requested coverage.
        requested_end_date_exclusive: Exclusive ISO date of requested coverage.
        calendar_id: Venue calendar identity.
        calendar_revision_sha256: Pinned calendar revision digest.
        expected_session_dates: Ordered open sessions from that calendar revision.
        capture_identity: Optional closed-capture identity, verified against its raw payload before publication.

    Returns:
        Published immutable dataset with a structurally validated coverage receipt.

    Raises:
        ValueError: If rows omit expected sessions or have invalid source coverage.
    """
    if not table.schema.equals(FUTURES_ROLL_LEDGER_SCHEMA):
        raise ValueError("unsupported futures roll-ledger schema")
    problems = validate_futures_roll_ledger(table)
    if problems:
        raise ValueError(f"invalid futures roll-ledger rows: {problems[0]}")
    rows = table.to_pylist()
    dates = tuple(row["session_date"] for row in rows)
    if dates != tuple(expected_session_dates):
        raise ValueError("roll-ledger rows must cover every expected session in order")
    scopes = {row["source_scope"] for row in rows}
    if len(scopes) != 1:
        raise ValueError("roll-ledger rows must share one source scope")
    receipt = SessionCoverageReceipt(
        requested_start_date=requested_start_date,
        requested_end_date_exclusive=requested_end_date_exclusive,
        calendar_id=calendar_id,
        calendar_revision_sha256=calendar_revision_sha256,
        source_scope=next(iter(scopes)),
        session_status=tuple((row["session_date"], row["coverage_status"]) for row in rows),
    )
    return _publish_futures_event_dataset(
        table,
        store,
        instrument_master=instrument_master,
        instrument_id=instrument_id,
        source_id=source_id,
        raw_source_sha256=raw_source_sha256,
        request_sha256=request_sha256,
        source_version=source_version,
        event_kind="futures_roll_ledger",
        schema=FUTURES_ROLL_LEDGER_SCHEMA,
        validator=validate_futures_roll_ledger,
        session_coverage=receipt,
        capture_identity=capture_identity,
    )


def publish_derived_futures_bar_dataset(
    table: pa.Table,
    store: Path,
    *,
    instrument_master: InstrumentMaster,
    instrument_id: str,
    source_id: str,
    raw_source_sha256: str,
    request_sha256: str,
    source_version: str,
    futures_feature_identity: FuturesFeatureIdentity,
    roll_opportunity_witnesses: Sequence[RollOpportunityCompletenessWitness],
    sequence_declaration: SequenceDomainDeclaration | None = None,
    capture_identity: FinalizedCaptureIdentity | None = None,
) -> PublishedDataset:
    """Publish derived or rolled futures bars bound to their feature identity.

    Args:
        table: Non-empty completed-bar rows using :data:`FUTURES_BAR_SCHEMA`.
        store: Root directory for immutable partitioned event datasets.
        instrument_master: Effective-dated definitions used to validate each bar.
        instrument_id: Local instrument identity expected in every row.
        source_id: Historical feed/source identity expected in every row.
        raw_source_sha256: Digest of the source receipt used to derive the bars.
        request_sha256: Digest of the canonical historical request.
        source_version: Immutable decoder/provider version bound to the manifest.
        futures_feature_identity: Canonical mapping, calendar, roll rule, and ledger identity.
        roll_opportunity_witnesses: Complete versioned witnesses for each resolved roll decision.
        sequence_declaration: Explicit provider sequence contract; ``None`` records unknown continuity.
        capture_identity: Optional closed-capture identity, verified against its raw payload before publication.

    Returns:
        Published directory, manifest identity, and row count.

    Raises:
        KeyError: If no instrument definition is effective for a bar timestamp.
        TypeError: If ``futures_feature_identity`` is not a FuturesFeatureIdentity.
        ValueError: If the schema, source identity, or a futures-bar row is invalid.
    """
    if not isinstance(futures_feature_identity, FuturesFeatureIdentity):
        raise TypeError("futures_feature_identity must be a FuturesFeatureIdentity")
    witnesses = tuple(roll_opportunity_witnesses)
    if not all(isinstance(item, RollOpportunityCompletenessWitness) for item in witnesses):
        raise TypeError("roll_opportunity_witnesses must contain witness values")
    witness_sha256 = roll_opportunity_witness_set_sha256(witnesses)
    if any(item.status != "complete" for item in witnesses):
        raise ValueError("derived futures bars require complete roll-opportunity witnesses")
    if futures_feature_identity.roll_opportunity_witness_sha256 != witness_sha256:
        raise ValueError("feature identity does not bind roll-opportunity witness set")
    return _publish_futures_event_dataset(
        table,
        store,
        instrument_master=instrument_master,
        instrument_id=instrument_id,
        source_id=source_id,
        raw_source_sha256=raw_source_sha256,
        request_sha256=request_sha256,
        source_version=source_version,
        event_kind="futures_bar",
        schema=FUTURES_BAR_SCHEMA,
        validator=validate_futures_bars,
        futures_feature_identity=futures_feature_identity,
        roll_opportunity_witnesses=witnesses,
        sequence_declaration=sequence_declaration,
        capture_identity=capture_identity,
    )


def _publish_futures_event_dataset(
    table: pa.Table,
    store: Path,
    *,
    instrument_master: InstrumentMaster,
    instrument_id: str,
    source_id: str,
    raw_source_sha256: str,
    request_sha256: str,
    source_version: str,
    event_kind: str,
    schema: pa.Schema,
    validator: Callable[[pa.Table], list[RowProblem]],
    futures_feature_identity: FuturesFeatureIdentity | None = None,
    roll_opportunity_witnesses: tuple[RollOpportunityCompletenessWitness, ...] | None = None,
    sequence_declaration: SequenceDomainDeclaration | None = None,
    session_coverage: SessionCoverageReceipt | None = None,
    capture_identity: FinalizedCaptureIdentity | None = None,
) -> PublishedDataset:
    """Validate, bind, and atomically publish one futures event table.

    Args:
        table: Non-empty Arrow table for one futures event kind.
        store: Root directory for immutable partitions.
        instrument_master: Effective-dated instrument master used for event-time resolution.
        instrument_id: Instrument identity expected in every row.
        source_id: Source identity expected in every row.
        raw_source_sha256: Hash of the immutable source receipt bytes.
        request_sha256: Hash of the canonical source request and mapping options.
        source_version: Immutable provider/decoder version identifier.
        event_kind: Registered futures publisher kind.
        schema: Exact Arrow layout required for the selected event kind.
        validator: Row validator for that layout.
        futures_feature_identity: Optional identity for derived futures bars.
        roll_opportunity_witnesses: Optional complete roll-opportunity evidence for derived bars.
        sequence_declaration: Provider-declared sequence scope and per-event reset epochs.
        capture_identity: Optional closed-capture identity, verified against its raw payload before publication.
        session_coverage: Optional structural session receipt; provenance is fixed to unknown.

    Returns:
        Published directory and its content-derived identity.

    Raises:
        KeyError: If no instrument definition is effective at an event timestamp.
        ValueError: If input identities, schema, reference mapping, or event rows are invalid.
    """
    _check_identifier(instrument_id, "instrument_id")
    _check_identifier(source_id, "source_id")
    _check_sha256(raw_source_sha256, "raw_source_sha256")
    _check_sha256(request_sha256, "request_sha256")
    if capture_identity is not None:
        if not isinstance(capture_identity, FinalizedCaptureIdentity):
            raise TypeError("capture_identity must be a FinalizedCaptureIdentity")
        capture_identity.verify()
        if (
            capture_identity.raw_sha256 != raw_source_sha256
            or capture_identity.request_sha256 != request_sha256
        ):
            raise ValueError("capture identity differs from raw/request dataset identity")
    _check_identifier(source_version, "source_version")
    schema_id = str(table.column("schema_id")[0].as_py()) if table.num_rows else ""
    if schema_id == "futures-trade-v1":
        schema = LEGACY_FUTURES_TRADE_SCHEMA
    elif schema_id == "depth-event-v1":
        schema = LEGACY_DEPTH_EVENT_SCHEMA
    elif schema_id == FUTURES_ROLL_LEDGER_SCHEMA_ID:
        schema = FUTURES_ROLL_LEDGER_SCHEMA
    if not table.schema.equals(schema):
        raise ValueError(f"{event_kind} table has an unsupported Arrow schema")
    table = _deduplicate_exact_futures_rows(table)
    if table.num_rows == 0:
        raise ValueError("futures event datasets must contain at least one row")
    _require_single(table, "instrument_id", instrument_id)
    _require_single(table, "source_id", source_id)
    problems = validator(table)
    if problems:
        raise ValueError(
            f"{len(problems)} {event_kind} rows failed validation; first: {problems[0]}"
        )
    definitions = _resolve_instrument_definitions(table, instrument_master, instrument_id)
    identities = {(spec.venue, spec.root, spec.contract_code) for spec in definitions}
    if len(identities) != 1:
        raise ValueError("one futures event dataset must resolve to one venue/root/contract")
    venue, root, contract_code = next(iter(identities))
    schema_id = str(table.column("schema_id")[0].as_py())
    for name, value in (("venue", venue), ("root", root), ("contract", contract_code)):
        _check_identifier(value, name)
    _require_single(table, "venue", venue)
    _check_identifier(schema_id, "schema")
    metadata: dict[str, Any] = {
        "venue": venue,
        "root": root,
        "contract_code": contract_code,
        "instrument_master_sha256": instrument_master.content_sha256,
        "event_schema_id": schema_id,
        "raw_source_sha256": raw_source_sha256,
        "request_sha256": request_sha256,
        "source_version": source_version,
        "normalized_content_sha256": partition_content_sha256(table),
    }
    if capture_identity is not None:
        metadata["source_capture_identity"] = capture_identity.to_metadata()
    if futures_feature_identity is not None:
        if event_kind != "futures_bar":
            raise ValueError("futures feature identity is only valid for futures bars")
        if not isinstance(futures_feature_identity, FuturesFeatureIdentity):
            raise TypeError("futures_feature_identity must be a FuturesFeatureIdentity")
        metadata.update(futures_feature_identity.to_metadata())
        if roll_opportunity_witnesses is None:
            raise ValueError("derived futures bars require roll-opportunity witnesses")
        witness_sha256 = roll_opportunity_witness_set_sha256(roll_opportunity_witnesses)
        if witness_sha256 != futures_feature_identity.roll_opportunity_witness_sha256:
            raise ValueError("roll-opportunity witness set differs from feature identity")
        if any(item.status != "complete" for item in roll_opportunity_witnesses):
            raise ValueError("derived futures bars require complete roll-opportunity witnesses")
        metadata["roll_opportunity_witnesses"] = [
            item.to_metadata() for item in roll_opportunity_witnesses
        ]
    if session_coverage is not None:
        if not isinstance(session_coverage, SessionCoverageReceipt):
            raise TypeError("session_coverage must be a SessionCoverageReceipt")
        metadata["session_coverage"] = session_coverage.to_metadata()
    sequence_rows = (
        ()
        if event_kind == "futures_roll_ledger"
        else _sequence_observations(table, sequence_declaration)
    )
    sequence_result = reconcile_sequence_continuity(sequence_rows, sequence_declaration)
    metadata["sequence_continuity"] = sequence_result.to_metadata()
    path_prefix = f"venue={venue}/root={root}/contract={contract_code}/schema={schema_id}/"
    return _publish_partitions(
        table,
        store,
        source_sha256=partition_content_sha256(table),
        source_id=source_id,
        instrument_id=instrument_id,
        event_kind=event_kind,
        path_prefix=path_prefix,
        manifest_metadata=metadata,
    )


def _sequence_observations(
    table: pa.Table, declaration: SequenceDomainDeclaration | None
) -> tuple[SequenceObservation, ...]:
    """Build event identities, binding epochs only from the explicit declaration.

    Args:
        table: Arrow table with source, channel, sequence, and event-index columns.
        declaration: Provider sequence semantics, optionally mapping event indexes
            to reset epochs.

    Returns:
        One sequence observation per table row in table order.
    """
    epoch_map = dict(declaration.event_epoch_by_index) if declaration is not None else {}
    return tuple(
        SequenceObservation(
            source_id=str(row["source_id"]),
            channel_id=row.get("channel_id"),
            source_sequence=row.get("source_sequence"),
            event_index=int(row["event_index"]),
            reset_epoch=(
                epoch_map.get(int(row["event_index"])) if declaration is not None else None
            ),
        )
        for row in table.select(
            ["source_id", "channel_id", "source_sequence", "event_index"]
        ).to_pylist()
    )


def _check_sha256(value: str, name: str) -> None:
    """Require a canonical SHA-256 hex digest for source/request identity.

    Args:
        value: Candidate digest; must contain 64 lowercase hexadecimal characters.
        name: Field name included in the validation error when ``value`` is invalid.

    Raises:
        ValueError: If ``value`` is not a lowercase 64-character SHA-256 hex digest.
    """
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")


def _deduplicate_exact_futures_rows(table: pa.Table) -> pa.Table:
    """Collapse exact repeated event identities while leaving conflicts for validation.

    Args:
        table: Futures event rows with source, channel, sequence, and event-index identity fields.

    Returns:
        A table with repeated identical rows removed; rows sharing an identity but differing in
        content remain for the downstream validator to reject.
    """
    if table.num_rows < 2:
        return table
    keys = ("source_id", "channel_id", "source_sequence", "event_index")
    seen: dict[tuple[Any, ...], dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for row in table.to_pylist():
        key = tuple(row[name] for name in keys)
        previous = seen.get(key)
        if previous is not None and previous == row:
            continue
        seen.setdefault(key, row)
        rows.append(row)
    return pa.Table.from_pylist(rows, schema=table.schema)


def _resolve_instrument_definitions(
    table: pa.Table, instrument_master: InstrumentMaster, instrument_id: str
) -> tuple[InstrumentSpec, ...]:
    """Resolve each effective instrument revision touched by the event timestamps.

    Timestamps and definitions are traversed in sorted order so resolution work scales with the
    number of events plus the number of reference revisions, rather than repeatedly scanning the
    entire master for each row.

    Args:
        table: Non-empty futures event table with UTC ``event_time`` values.
        instrument_master: Sorted effective-dated reference definitions.
        instrument_id: Instrument identity to resolve.

    Returns:
        Distinct instrument definitions used by the events.

    Raises:
        KeyError: If any event time falls outside the instrument's effective ranges.
    """
    timestamps = sorted(set(table.column("event_time").cast(pa.int64()).to_pylist()))
    candidates = [spec for spec in instrument_master.specs if spec.instrument_id == instrument_id]
    position = 0
    definitions: dict[tuple[str, int, int | None], InstrumentSpec] = {}
    for timestamp in timestamps:
        while (
            position < len(candidates)
            and candidates[position].effective_to_ns is not None
            and timestamp >= candidates[position].effective_to_ns
        ):
            position += 1
        if (
            position == len(candidates)
            or timestamp < candidates[position].effective_from_ns
            or (
                candidates[position].effective_to_ns is not None
                and timestamp >= candidates[position].effective_to_ns
            )
        ):
            instrument_master.resolve(instrument_id, timestamp)
            raise RuntimeError("instrument master resolution unexpectedly returned no definition")
        spec = candidates[position]
        key = (spec.instrument_id, spec.effective_from_ns, spec.effective_to_ns)
        definitions[key] = spec
    return tuple(definitions.values())


def publish_staged_directory_noreplace(source: Path, destination: Path) -> None:
    """Atomically publish a staged directory without replacing any destination.

    Args:
        source: Completed staging directory on the destination filesystem.
        destination: Immutable dataset path to claim.

    Raises:
        FileExistsError: If another publisher already claimed ``destination``.
        OSError: If atomic no-replace directory publication is unavailable or fails.
    """
    if os.name == "nt":
        if os.path.lexists(destination):
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(destination))
        os.rename(source, destination)
        return

    import fcntl

    parent_fd = os.open(destination.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        fcntl.flock(parent_fd, fcntl.LOCK_EX)
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is not None:
            renameat2.argtypes = [
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint,
            ]
            renameat2.restype = ctypes.c_int
            result = renameat2(
                -100,
                os.fsencode(source),
                -100,
                os.fsencode(destination),
                1,
            )
            if result == 0:
                return
            error_code = ctypes.get_errno()
            if error_code == errno.EEXIST:
                raise FileExistsError(error_code, os.strerror(error_code), str(destination))
            unsupported_errors = {
                errno.EINVAL,
                errno.ENOSYS,
                getattr(errno, "EOPNOTSUPP", errno.EINVAL),
            }
            if error_code not in unsupported_errors:
                raise OSError(error_code, os.strerror(error_code), str(destination))
        if os.path.lexists(destination):
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(destination))
        os.rename(source, destination)
    finally:
        os.close(parent_fd)


def _publish_partitions(
    table: pa.Table,
    store: Path,
    *,
    source_sha256: str,
    source_id: str,
    instrument_id: str,
    event_kind: str,
    path_prefix: str = "",
    manifest_metadata: dict[str, Any] | None = None,
) -> PublishedDataset:
    """Partition a validated table by UTC day and publish it under its manifest identity.

    Args:
        table: Validated table of one event kind.
        store: Root folder for published datasets.
        source_sha256: Hash of the source the table was built from.
        source_id: Source identity for the partition layout and manifest.
        instrument_id: Instrument identity for the partition layout and manifest.
        event_kind: Event kind for the partition layout and manifest.
        path_prefix: Optional futures identity dimensions prepended to partition paths.
        manifest_metadata: Optional identity fields included in the canonical manifest.

    Returns:
        PublishedDataset with the identity and row count.
    """
    partitions = _partitions(table, source_id, instrument_id, event_kind, path_prefix=path_prefix)
    text = _canonical_manifest(
        source_sha256=source_sha256,
        source_id=source_id,
        instrument_id=instrument_id,
        event_kind=event_kind,
        partitions=partitions,
        metadata=manifest_metadata,
    )
    identity = _sha256(text.encode("utf-8"))
    store.mkdir(parents=True, exist_ok=True)
    final = store / identity
    if final.exists():
        verify_dataset(resolve_dataset(final))
        return PublishedDataset(final, identity, table.num_rows)

    staging = Path(tempfile.mkdtemp(prefix=f".{identity}.", suffix=".partial", dir=store))
    try:
        for relative, part in partitions:
            write_partition(part, staging / relative)
        write_text_atomic(staging / MANIFEST_NAME, text)
        publish_staged_directory_noreplace(staging, final)
    except OSError as exc:
        if exc.errno != errno.EEXIST or not final.exists():
            raise
        verify_dataset(resolve_dataset(final))
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return PublishedDataset(final, identity, table.num_rows)


def resolve_dataset(
    root: Path,
    *,
    expected_futures_feature_identity: FuturesFeatureIdentity | None = None,
) -> ResolvedDataset:
    """Resolve a published dataset through its manifest.

    The directory name must equal the SHA-256 of the manifest bytes, the layout and schema must be
    the supported ones, and only the partitions the manifest lists are considered. Their paths must
    match the logical layout of the manifest, so unlisted or stray files are never read.

    Args:
        root: Published dataset directory, named by its identity.
        expected_futures_feature_identity: Optional consumer identity that must match the
            manifest before this dataset can be returned.

    Returns:
        The resolved dataset with its manifest partitions.

    Raises:
        DatasetResolutionError: When the manifest or the listed partitions fail a check.
    """
    manifest_path = root / MANIFEST_NAME
    try:
        raw = manifest_path.read_bytes()
    except OSError as exc:
        raise DatasetResolutionError(f"manifest unreadable: {manifest_path}") from exc
    identity = _sha256(raw)
    if identity != root.name:
        raise DatasetResolutionError(f"manifest hash {identity} does not name {root}")
    try:
        manifest: dict[str, Any] = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise DatasetResolutionError(f"manifest is not JSON: {manifest_path}") from exc
    if manifest.get("layout") != LAYOUT_VERSION or manifest.get("schema_version") != SCHEMA_VERSION:
        raise DatasetResolutionError(f"unsupported layout or schema in {manifest_path}")
    source_id = str(manifest["source_id"])
    instrument_id = str(manifest["instrument_id"])
    event_kind = str(manifest["event_kind"])
    futures_layout = event_kind in {"futures_trade", "depth", "futures_bar", "futures_roll_ledger"}
    venue = manifest.get("venue")
    root_symbol = manifest.get("root")
    contract_code = manifest.get("contract_code")
    instrument_master_sha256 = manifest.get("instrument_master_sha256")
    schema_id = manifest.get("event_schema_id")
    raw_coverage = manifest.get("session_coverage")
    session_coverage: SessionCoverageReceipt | None = None
    if raw_coverage is not None:
        try:
            session_coverage = SessionCoverageReceipt.from_metadata(raw_coverage)
        except (TypeError, ValueError, KeyError) as exc:
            raise DatasetResolutionError("manifest has invalid session coverage receipt") from exc
    if event_kind == "futures_roll_ledger" and session_coverage is None:
        raise DatasetResolutionError("roll-ledger manifest lacks session coverage receipt")
    identity_keys = _FUTURES_FEATURE_IDENTITY_KEYS
    present_identity_keys = identity_keys.intersection(manifest)
    futures_feature_identity: FuturesFeatureIdentity | None = None
    if present_identity_keys:
        if (
            present_identity_keys
            not in (identity_keys, identity_keys - {"roll_opportunity_witness_sha256"})
            or event_kind != "futures_bar"
        ):
            raise DatasetResolutionError(
                "manifest has incomplete or misplaced futures feature identity"
            )
        try:
            identity_values = {key: manifest[key] for key in present_identity_keys}
            if any(not isinstance(value, str) for value in identity_values.values()):
                raise ValueError("identity values must be strings")
            futures_feature_identity = FuturesFeatureIdentity(
                contract_mapping_sha256=identity_values["contract_mapping_sha256"],
                calendar_revision_sha256=identity_values["calendar_revision_sha256"],
                roll_rule_id=identity_values["roll_rule_id"],
                roll_rule_sha256=identity_values["roll_rule_sha256"],
                roll_ledger_sha256=identity_values["roll_ledger_sha256"],
                roll_opportunity_witness_sha256=identity_values.get(
                    "roll_opportunity_witness_sha256"
                ),
            )
            if futures_feature_identity.to_metadata() != identity_values:
                raise ValueError("canonical identity values differ")
        except (KeyError, TypeError, ValueError) as exc:
            raise DatasetResolutionError("manifest has invalid futures feature identity") from exc
    raw_witnesses = manifest.get("roll_opportunity_witnesses")
    roll_opportunity_witnesses: tuple[RollOpportunityCompletenessWitness, ...] | None = None
    if raw_witnesses is not None:
        if event_kind != "futures_bar" or not isinstance(raw_witnesses, list):
            raise DatasetResolutionError("roll-opportunity witnesses are misplaced or invalid")
        try:
            roll_opportunity_witnesses = tuple(
                RollOpportunityCompletenessWitness.from_metadata(item) for item in raw_witnesses
            )
            if any(item.status != "complete" for item in roll_opportunity_witnesses):
                raise ValueError("witness set contains incomplete coverage")
            if (
                futures_feature_identity is None
                or roll_opportunity_witness_set_sha256(roll_opportunity_witnesses)
                != futures_feature_identity.roll_opportunity_witness_sha256
            ):
                raise ValueError("witness set differs from futures feature identity")
        except (TypeError, ValueError, KeyError) as exc:
            raise DatasetResolutionError("manifest has invalid roll-opportunity witness") from exc
    elif (
        futures_feature_identity is not None
        and futures_feature_identity.roll_opportunity_witness_sha256 is not None
    ):
        raise DatasetResolutionError("futures-bar manifest lacks roll-opportunity witness")
    if expected_futures_feature_identity is not None:
        if not isinstance(expected_futures_feature_identity, FuturesFeatureIdentity):
            raise DatasetResolutionError("expected futures feature identity has unsupported type")
        if futures_feature_identity != expected_futures_feature_identity:
            raise DatasetResolutionError(
                "futures feature identity differs from consumer expectation"
            )
    sequence_continuity: SequenceContinuityResult | None = None
    raw_sequence_continuity = manifest.get("sequence_continuity")
    if futures_layout:
        try:
            sequence_continuity = (
                reconcile_sequence_continuity((), None)
                if raw_sequence_continuity is None
                else validate_sequence_continuity_metadata(raw_sequence_continuity)
            )
        except (TypeError, ValueError) as exc:
            raise DatasetResolutionError(
                "manifest has invalid sequence continuity evidence"
            ) from exc
    raw_source_sha256 = manifest.get("raw_source_sha256")
    request_sha256 = manifest.get("request_sha256")
    source_version = manifest.get("source_version")
    if futures_layout:
        if not all(
            isinstance(value, str) and value
            for value in (
                venue,
                root_symbol,
                contract_code,
                instrument_master_sha256,
                schema_id,
                source_version,
            )
        ):
            raise DatasetResolutionError(
                "futures manifest is missing instrument or schema identity"
            )
        for name, value in (
            ("instrument-master", instrument_master_sha256),
            ("raw-source", raw_source_sha256),
            ("request", request_sha256),
        ):
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise DatasetResolutionError(f"futures manifest has invalid {name} hash")
        raw_capture_identity = manifest.get("source_capture_identity")
        if raw_capture_identity is not None:
            try:
                FinalizedCaptureIdentity.validate_metadata(
                    raw_capture_identity,
                    raw_sha256=raw_source_sha256,
                    request_sha256=request_sha256,
                )
            except (TypeError, ValueError) as exc:
                raise DatasetResolutionError(
                    "futures manifest has invalid capture identity"
                ) from exc
    partitions: list[PartitionEntry] = []
    for entry in manifest["partitions"]:
        rel = str(entry["path"])
        match = (
            _FUTURES_PARTITION_PATTERN.fullmatch(rel)
            if futures_layout
            else _PARTITION_PATTERN.fullmatch(rel)
        )
        if (
            match is None
            or match["source"] != source_id
            or match["instrument"] != instrument_id
            or match["event_kind"] != event_kind
        ):
            raise DatasetResolutionError(f"partition path outside the manifest layout: {rel}")
        if futures_layout and any(
            match[key] != manifest_value
            for key, manifest_value in (
                ("venue", venue),
                ("root", root_symbol),
                ("contract", contract_code),
                ("schema", schema_id),
            )
        ):
            raise DatasetResolutionError(f"futures partition identity differs from manifest: {rel}")
        if not (root / rel).is_file():
            raise DatasetResolutionError(f"manifest partition missing: {rel}")
        partitions.append(
            PartitionEntry(
                path=rel,
                date=match["date"],
                row_count=int(entry["row_count"]),
                content_sha256=str(entry["content_sha256"]),
            )
        )
    if len({part.path for part in partitions}) != len(partitions):
        raise DatasetResolutionError(f"duplicate partition paths in {manifest_path}")
    listed_rows = sum(part.row_count for part in partitions)
    if listed_rows != int(manifest["row_count"]):
        raise DatasetResolutionError(
            f"partition rows {listed_rows} differ from manifest row_count {manifest['row_count']}"
        )
    if futures_layout and raw_sequence_continuity is not None:
        if sequence_continuity is None:
            raise DatasetResolutionError("futures dataset has no resolved sequence continuity")
        try:
            stored_rows = (
                ()
                if event_kind == "futures_roll_ledger"
                else tuple(
                    observation
                    for part in partitions
                    for observation in _sequence_observations(
                        pq.read_table(root / part.path), sequence_continuity.declaration
                    )
                )
            )
            recomputed = reconcile_sequence_continuity(stored_rows, sequence_continuity.declaration)
            if recomputed.to_metadata() != raw_sequence_continuity:
                raise ValueError("persisted sequence result differs from stored event rows")
        except (OSError, ValueError, KeyError) as exc:
            raise DatasetResolutionError(
                "sequence continuity does not match stored event rows"
            ) from exc
    elif (
        futures_layout
        and sequence_continuity is not None
        and sequence_continuity.status != "unknown"
    ):
        raise DatasetResolutionError("legacy dataset cannot claim verified sequence continuity")
    return ResolvedDataset(
        root=root,
        identity=identity,
        source_id=source_id,
        instrument_id=instrument_id,
        event_kind=event_kind,
        row_count=listed_rows,
        partitions=tuple(partitions),
        venue=venue,
        instrument_root=root_symbol,
        contract_code=contract_code,
        instrument_master_sha256=instrument_master_sha256,
        schema_id=schema_id,
        futures_feature_identity=futures_feature_identity,
        sequence_continuity=sequence_continuity,
        session_coverage=session_coverage,
        roll_opportunity_witnesses=roll_opportunity_witnesses,
    )


def verify_dataset(dataset: ResolvedDataset) -> None:
    """Check every manifest partition's schema, row count, content hash and logical keys.

    Args:
        dataset: A dataset returned by :func:`resolve_dataset`.

    Raises:
        DatasetResolutionError: On the first partition that fails a check, or when the event kind
            has no verifier.
    """
    schema = _KIND_SCHEMA.get(dataset.event_kind)
    if dataset.event_kind == "futures_trade" and dataset.schema_id == "futures-trade-v1":
        schema = LEGACY_FUTURES_TRADE_SCHEMA
    elif dataset.event_kind == "depth" and dataset.schema_id == "depth-event-v1":
        schema = LEGACY_DEPTH_EVENT_SCHEMA
    if schema is None:
        raise DatasetResolutionError(f"no verifier for event_kind {dataset.event_kind!r}")
    try:
        manifest_bytes = (dataset.root / MANIFEST_NAME).read_bytes()
        if _sha256(manifest_bytes) != dataset.identity:
            raise DatasetResolutionError("manifest identity changed after dataset resolution")
        manifest = json.loads(manifest_bytes)
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetResolutionError("dataset manifest cannot be reverified") from exc
    raw_sequence = manifest.get("sequence_continuity")
    persisted_sequence: SequenceContinuityResult | None = None
    if raw_sequence is not None:
        try:
            persisted_sequence = validate_sequence_continuity_metadata(raw_sequence)
        except (TypeError, ValueError) as exc:
            raise DatasetResolutionError("invalid persisted sequence continuity") from exc
    source_column = _KIND_SOURCE_COLUMN[dataset.event_kind]
    roll_coverage_rows: list[tuple[str, str, str]] = []
    sequence_rows: list[SequenceObservation] = []
    for entry in dataset.partitions:
        try:
            table = pq.read_table(dataset.root / entry.path)
        except (OSError, pa.ArrowException) as exc:
            raise DatasetResolutionError(f"partition unreadable: {entry.path}") from exc
        if not table.schema.equals(schema):
            raise DatasetResolutionError(
                f"partition schema differs from {dataset.event_kind}: {entry.path}"
            )
        if table.num_rows != entry.row_count:
            raise DatasetResolutionError(f"partition row count changed: {entry.path}")
        if partition_content_sha256(table) != entry.content_sha256:
            raise DatasetResolutionError(f"partition content hash mismatch: {entry.path}")
        if set(table.column("instrument_id").to_pylist()) != {dataset.instrument_id}:
            raise DatasetResolutionError(f"partition instrument mismatch: {entry.path}")
        if set(table.column(source_column).to_pylist()) != {dataset.source_id}:
            raise DatasetResolutionError(f"partition source mismatch: {entry.path}")
        if dataset.schema_id is not None and set(table.column("schema_id").to_pylist()) != {
            dataset.schema_id
        }:
            raise DatasetResolutionError(f"partition schema identity mismatch: {entry.path}")
        if dataset.venue is not None and set(table.column("venue").to_pylist()) != {dataset.venue}:
            raise DatasetResolutionError(f"partition venue mismatch: {entry.path}")
        event_validator = {
            "futures_trade": validate_futures_trades,
            "depth": validate_depth_events,
            "futures_bar": validate_futures_bars,
            "futures_roll_ledger": validate_futures_roll_ledger,
        }.get(dataset.event_kind)
        if event_validator is not None:
            problems = event_validator(table)
            if problems:
                raise DatasetResolutionError(
                    f"partition contains invalid {dataset.event_kind} events: {problems[0]}"
                )
        if dataset.event_kind == "futures_roll_ledger":
            roll_coverage_rows.extend(
                (row["session_date"], row["coverage_status"], row["source_scope"])
                for row in table.to_pylist()
            )
        elif persisted_sequence is not None and dataset.event_kind in {
            "futures_trade",
            "depth",
            "futures_bar",
        }:
            sequence_rows.extend(_sequence_observations(table, persisted_sequence.declaration))
        days = table.column("event_time").cast(pa.int64()).to_numpy() // _NS_PER_DAY
        if not np.all(days == np.datetime64(entry.date, "D").astype(np.int64)):
            raise DatasetResolutionError(f"event_time outside partition date: {entry.path}")
    if dataset.event_kind == "futures_roll_ledger":
        if dataset.session_coverage is None:
            raise DatasetResolutionError("roll-ledger dataset lacks session coverage receipt")
        roll_coverage_rows.sort()
        expected = list(dataset.session_coverage.session_status)
        actual = [(day, status) for day, status, _scope in roll_coverage_rows]
        scopes = {scope for _day, _status, scope in roll_coverage_rows}
        if actual != expected or scopes != {dataset.session_coverage.source_scope}:
            raise DatasetResolutionError("roll-ledger rows differ from coverage receipt")
    if persisted_sequence is not None:
        recomputed_sequence = reconcile_sequence_continuity(
            sequence_rows, persisted_sequence.declaration
        )
        if recomputed_sequence.to_metadata() != raw_sequence:
            raise DatasetResolutionError("sequence continuity digest differs from stored rows")
