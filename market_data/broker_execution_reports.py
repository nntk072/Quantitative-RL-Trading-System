"""Import broker execution reports from a file or pasted text into a canonical, provenance-checked table.

A broker export or a copy of its rows is accepted in CSV form. Every row is validated strictly:
required columns must exist, the event time must be timezone-aware ISO 8601, prices and quantities
must be finite and positive, sides must be BUY or SELL, and execution identifiers must be unique.
Nothing is repaired or guessed; a bad input raises ``BrokerReportError`` and nothing is written.

A successful import writes one canonical CSV and a JSON manifest that records the source content
hash, the row count and the schema version, so the same input always yields the same identity.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

SCHEMA_VERSION = "broker-execution-report.v1"
REQUIRED_COLUMNS = (
    "execution_id",
    "order_id",
    "instrument_id",
    "side",
    "quantity",
    "price",
    "event_time",
    "status",
)
VALID_SIDES = frozenset({"BUY", "SELL"})


class BrokerReportError(ValueError):
    """Raised when a broker execution report fails validation; nothing is written."""


@dataclass(frozen=True)
class ImportResult:
    """The outcome of one successful import."""

    identity: str
    row_count: int
    canonical_path: Path
    manifest_path: Path


def _sha256(data: bytes) -> str:
    """Return the hex SHA-256 digest of ``data``.

    Args:
        data: Bytes to hash.

    Returns:
        The lowercase hexadecimal digest.
    """
    return hashlib.sha256(data).hexdigest()


def _read_table(text: str) -> pd.DataFrame:
    """Parse the CSV text and refuse a missing column or an empty report.

    Args:
        text: The report as CSV text.

    Returns:
        The report as a frame of string columns.
    """
    try:
        frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    except Exception as exc:  # pandas raises several parser types; all are refusals here
        raise BrokerReportError(f"report is not readable CSV: {exc}") from exc
    missing = [name for name in REQUIRED_COLUMNS if name not in frame.columns]
    if missing:
        raise BrokerReportError(f"report is missing required columns: {missing}")
    if frame.empty:
        raise BrokerReportError("report has no execution rows")
    return frame


def _validate(frame: pd.DataFrame) -> pd.DataFrame:
    """Refuse any row that breaks the report rules and return the canonical sorted table.

    Args:
        frame: The parsed report from ``_read_table``.

    Returns:
        The rows with normalized side, numeric prices and quantities, and ISO event times,
        sorted by event time and execution identifier.
    """
    if frame["execution_id"].duplicated().any():
        dup = frame.loc[frame["execution_id"].duplicated(), "execution_id"].iloc[0]
        raise BrokerReportError(f"duplicate execution_id: {dup!r}")
    for index, row in frame.iterrows():
        where = f"row {index}"
        side = str(row["side"]).strip().upper()
        if side not in VALID_SIDES:
            raise BrokerReportError(f"{where}: side must be BUY or SELL, got {row['side']!r}")
        for field in ("quantity", "price"):
            try:
                value = float(row[field])
            except ValueError as exc:
                raise BrokerReportError(f"{where}: {field} is not numeric: {row[field]!r}") from exc
            if not math.isfinite(value) or value <= 0.0:
                raise BrokerReportError(f"{where}: {field} must be finite and positive")
        stamp = str(row["event_time"]).strip()
        try:
            parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        except ValueError as exc:
            raise BrokerReportError(f"{where}: event_time is not ISO 8601: {stamp!r}") from exc
        if parsed.tzinfo is None:
            raise BrokerReportError(f"{where}: event_time must carry a timezone: {stamp!r}")
        if not str(row["execution_id"]).strip() or not str(row["order_id"]).strip():
            raise BrokerReportError(f"{where}: execution_id and order_id must be non-empty")
    out = frame.copy()
    out["side"] = out["side"].str.strip().str.upper()
    out["quantity"] = out["quantity"].astype(float)
    out["price"] = out["price"].astype(float)
    out["event_time"] = [
        datetime.fromisoformat(str(s).strip().replace("Z", "+00:00")).isoformat()
        for s in out["event_time"]
    ]
    return out.sort_values(["event_time", "execution_id"]).reset_index(drop=True)


def _publish(
    store: Path, identity: str, canonical: bytes, manifest: dict[str, object], row_count: int
) -> ImportResult:
    """Publish the canonical table and manifest under ``identity`` with one atomic rename.

    Args:
        store: Root folder for published reports.
        identity: Folder name, the SHA-256 of the canonical CSV.
        canonical: The canonical CSV bytes.
        manifest: The provenance manifest to write beside the table.
        row_count: Number of execution rows in the canonical table.

    Returns:
        The publication identity, row count and paths.
    """
    store.mkdir(parents=True, exist_ok=True)
    final = store / identity
    if final.exists():
        return ImportResult(
            identity=identity,
            row_count=row_count,
            canonical_path=final / "executions.csv",
            manifest_path=final / "manifest.json",
        )
    staging = Path(tempfile.mkdtemp(prefix=".stage-", dir=store))
    try:
        (staging / "executions.csv").write_bytes(canonical)
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.rename(staging, final)  # one atomic rename publishes the import
    except Exception:
        for child in staging.glob("*"):
            child.unlink()
        staging.rmdir()
        raise
    return ImportResult(
        identity=identity,
        row_count=row_count,
        canonical_path=final / "executions.csv",
        manifest_path=final / "manifest.json",
    )


def import_execution_report(text: str, store: Path, *, source_id: str) -> ImportResult:
    """Validate a broker execution report given as CSV text and publish it to ``store``.

    The identity is the SHA-256 of the canonical CSV, so the same rows always publish to the same
    folder. A repeated import is a no-op that returns the existing publication.

    Args:
        text: The report as CSV text (a file's contents or pasted rows).
        store: Root folder for published reports.
        source_id: A label for where the report came from, recorded in the manifest.

    Returns:
        The publication identity, row count and paths of the canonical table and manifest.

    Raises:
        BrokerReportError: When the report fails validation. Nothing is written in that case.
    """
    if not source_id.strip():
        raise BrokerReportError("source_id must be non-empty")
    frame = _validate(_read_table(text))
    canonical = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    identity = _sha256(canonical)
    manifest: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "source_id": source_id,
        "source_sha256": _sha256(text.encode("utf-8")),
        "canonical_sha256": identity,
        "row_count": int(len(frame)),
        "columns": list(frame.columns),
    }
    return _publish(store, identity, canonical, manifest, len(frame))


def import_execution_report_file(path: Path, store: Path) -> ImportResult:
    """Read a broker execution report from a file and publish it; see ``import_execution_report``.

    Args:
        path: CSV file holding the broker execution report.
        store: Root folder for published reports.

    Returns:
        The publication identity, row count and paths of the canonical table and manifest.
    """
    text = Path(path).read_text(encoding="utf-8")
    return import_execution_report(text, store, source_id=f"file:{Path(path).name}")
