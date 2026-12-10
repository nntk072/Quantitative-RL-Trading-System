"""Partitioned Parquet publish for normalized MT5 bars (DATA-INGESTION, offline part).

Partitions are ``source/instrument/event_kind/date`` (``date`` = UTC day of ``event_time``). The
dataset is staged in a temporary directory inside the store and published by one atomic rename.
Its identity is the SHA-256 of the canonical manifest, so reruns on identical input resolve to the
same directory. An interrupted publish leaves no published directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from artifacts.atomic import write_text_atomic
from market_data.arrow_schemas import (
    BAR_SCHEMA,
    QUOTE_SCHEMA,
    SCHEMA_VERSION,
    mt5_export_to_bars,
    validate_quotes,
)
from market_data.event_schemas import FEATURE_ROW_SCHEMA, validate_feature_rows

LAYOUT_VERSION = "partitioned-bars.v1"
MANIFEST_NAME = "_manifest.json"
_NS_PER_DAY = 86_400 * 1_000_000_000
_PARTITION_PATTERN = re.compile(
    r"source=(?P<source>[^/]+)/instrument=(?P<instrument>[^/]+)/event_kind=(?P<event_kind>[^/]+)"
    r"/date=(?P<date>\d{4}-\d{2}-\d{2})/part-0000\.parquet"
)
_KIND_SCHEMA: dict[str, pa.Schema] = {
    "bar": BAR_SCHEMA,
    "quote": QUOTE_SCHEMA,
    "feature": FEATURE_ROW_SCHEMA,
}
"""Physical schema each verifiable event kind must carry in every listed partition."""
_KIND_SOURCE_COLUMN: dict[str, str] = {
    "bar": "source_id",
    "quote": "source_id",
    "feature": "feature_set_id",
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
class ResolvedDataset:
    """A published dataset resolved through its manifest, never through directory listing."""

    root: Path
    identity: str
    source_id: str
    instrument_id: str
    event_kind: str
    row_count: int
    partitions: tuple[PartitionEntry, ...]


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
    table: pa.Table, source_id: str, instrument_id: str, event_kind: str
) -> list[tuple[str, pa.Table]]:
    """Split rows into (relative path, partition table) pairs ordered by UTC date.

    Args:
        table: Normalized bar table.
        source_id: Source identity.
        instrument_id: Instrument identity.
        event_kind: Event kind, for example bar.

    Returns:
        List of (relative path, partition table) pairs.
    """
    days = table.column("event_time").cast(pa.int64()).to_numpy() // _NS_PER_DAY
    parts: list[tuple[str, pa.Table]] = []
    for day in np.unique(days):
        date = np.datetime64(int(day), "D").astype(str)
        relative = (
            f"source={source_id}/instrument={instrument_id}/event_kind={event_kind}/date={date}"
            "/part-0000.parquet"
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
) -> str:
    """Build the canonical manifest JSON for a dataset.

    Args:
        source_sha256: SHA-256 of the source file.
        source_id: Source identity.
        instrument_id: Instrument identity.
        event_kind: Event kind.
        partitions: Partition pairs from _partitions.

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


def _publish_partitions(
    table: pa.Table,
    store: Path,
    *,
    source_sha256: str,
    source_id: str,
    instrument_id: str,
    event_kind: str,
) -> PublishedDataset:
    """Partition a validated table by UTC day and publish it under its manifest identity.

    Args:
        table: Validated table of one event kind.
        store: Root folder for published datasets.
        source_sha256: Hash of the source the table was built from.
        source_id: Source identity for the partition layout and manifest.
        instrument_id: Instrument identity for the partition layout and manifest.
        event_kind: Event kind for the partition layout and manifest.

    Returns:
        PublishedDataset with the identity and row count.
    """
    partitions = _partitions(table, source_id, instrument_id, event_kind)
    text = _canonical_manifest(
        source_sha256=source_sha256,
        source_id=source_id,
        instrument_id=instrument_id,
        event_kind=event_kind,
        partitions=partitions,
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
        os.rename(staging, final)
    except OSError:
        if not final.exists():
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return PublishedDataset(final, identity, table.num_rows)


def resolve_dataset(root: Path) -> ResolvedDataset:
    """Resolve a published dataset through its manifest.

    The directory name must equal the SHA-256 of the manifest bytes, the layout and schema must be
    the supported ones, and only the partitions the manifest lists are considered. Their paths must
    match the logical layout of the manifest, so unlisted or stray files are never read.

    Args:
        root: Published dataset directory, named by its identity.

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
    partitions: list[PartitionEntry] = []
    for entry in manifest["partitions"]:
        rel = str(entry["path"])
        match = _PARTITION_PATTERN.fullmatch(rel)
        if (
            match is None
            or match["source"] != source_id
            or match["instrument"] != instrument_id
            or match["event_kind"] != event_kind
        ):
            raise DatasetResolutionError(f"partition path outside the manifest layout: {rel}")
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
    return ResolvedDataset(
        root=root,
        identity=identity,
        source_id=source_id,
        instrument_id=instrument_id,
        event_kind=event_kind,
        row_count=listed_rows,
        partitions=tuple(partitions),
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
    if schema is None:
        raise DatasetResolutionError(f"no verifier for event_kind {dataset.event_kind!r}")
    source_column = _KIND_SOURCE_COLUMN[dataset.event_kind]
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
        days = table.column("event_time").cast(pa.int64()).to_numpy() // _NS_PER_DAY
        if not np.all(days == np.datetime64(entry.date, "D").astype(np.int64)):
            raise DatasetResolutionError(f"event_time outside partition date: {entry.path}")
