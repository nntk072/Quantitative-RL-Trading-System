"""Load checksum-bound Rithmic Last M1 history into the futures-bar contract."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import pyarrow as pa

from market_data.arrow_schemas import FUTURES_BAR_SCHEMA_ID
from market_data.contracts import DatasetRef, MarketDataset
from market_data.event_schemas import FUTURES_BAR_SCHEMA, validate_futures_bars
from market_data.futures.specs import InstrumentMaster

_M1_KIND = "minutes"
_MINUTE_NS = 60_000_000_000
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class RithmicM1ArchiveReceipt:
    """Bind one local Rithmic Last M1 archive to a contract and half-open request.

    Attributes:
        root: Directory containing the raw-file hash manifest, run audit, and CSV partitions.
        provider_contract: Exact contract symbol recorded by the Rithmic CSV rows.
        instrument_id: Canonical futures instrument identity used by the project.
        cme_contract_code: Effective CME contract code expected from the instrument master.
        start: Inclusive timezone-aware start of the provider request.
        end: Exclusive timezone-aware end of the provider request.
        source_version: Pinned provider client or decoder version recorded in provenance.
    """

    root: Path
    provider_contract: str
    instrument_id: str
    cme_contract_code: str
    start: datetime
    end: datetime
    source_version: str

    def __post_init__(self) -> None:
        """Validate the immutable archive request identity."""
        for name in ("provider_contract", "instrument_id", "cme_contract_code", "source_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(f"{name} must be a non-empty canonical string")
        if not isinstance(self.root, Path):
            raise TypeError("root must be a pathlib.Path")
        if self.start.tzinfo is None or self.start.utcoffset() is None:
            raise ValueError("archive start must be timezone-aware")
        if self.end.tzinfo is None or self.end.utcoffset() is None:
            raise ValueError("archive end must be timezone-aware")
        if self.start.astimezone(UTC) >= self.end.astimezone(UTC):
            raise ValueError("archive start must precede end")


class RithmicM1HistorySource:
    """Resolve local Rithmic M1 CSV archives through the market dataset contract.

    The source verifies the attachment tool's file-hash list and latest-run audit before
    converting bars. It maps bar-end time to close availability and leaves provider sequence
    and receive time unset because the archive does not contain those values.
    """

    def __init__(
        self,
        *,
        archives: Mapping[str, RithmicM1ArchiveReceipt],
        instrument_master: InstrumentMaster,
    ) -> None:
        """Configure registered archives and effective instrument definitions.

        Args:
            archives: Dataset IDs mapped to local Rithmic archive receipts.
            instrument_master: Effective-dated definitions used to validate contract identity
                and convert prices to exact ticks.

        Raises:
            TypeError: If ``instrument_master`` is not an :class:`InstrumentMaster`.
            ValueError: If an archive registry entry has an empty ID or invalid receipt.
        """
        if not isinstance(instrument_master, InstrumentMaster):
            raise TypeError("instrument_master must be an InstrumentMaster")
        self._archives = dict(archives)
        self._instrument_master = instrument_master
        for dataset_id, receipt in self._archives.items():
            if not dataset_id or not isinstance(receipt, RithmicM1ArchiveReceipt):
                raise ValueError("archive registry entries require an id and Rithmic receipt")

    def provenance_id(self, receipt: RithmicM1ArchiveReceipt) -> str:
        """Hash the request identity together with its raw-file and audit manifests.

        Args:
            receipt: Local archive request whose manifest and audit are hashed.

        Returns:
            Lowercase SHA-256 identity for the request, archive manifest, and audit bytes.

        Raises:
            TypeError: If ``receipt`` is not a :class:`RithmicM1ArchiveReceipt`.
            OSError: If the receipt root or either identity file cannot be read.
            ValueError: If an identity file escapes the archive root or is not a file.
        """
        if not isinstance(receipt, RithmicM1ArchiveReceipt):
            raise TypeError("receipt must be a RithmicM1ArchiveReceipt")
        root = receipt.root.resolve(strict=True)
        manifest_digest = _file_digest(root / "raw-data-sha256.txt", root)
        audit_digest = _file_digest(root / "_audit_latest_run.csv", root)
        payload = {
            "schema": "rithmic-m1-archive.v1",
            "provider_contract": receipt.provider_contract,
            "instrument_id": receipt.instrument_id,
            "cme_contract_code": receipt.cme_contract_code,
            "start_ns": _datetime_ns(receipt.start),
            "end_ns": _datetime_ns(receipt.end),
            "source_version": receipt.source_version,
            "raw_manifest_sha256": manifest_digest,
            "audit_sha256": audit_digest,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def load(self, reference: DatasetRef) -> MarketDataset:
        """Verify and normalize Last M1 rows for one logical futures-bar request.

        Args:
            reference: Dataset identity, half-open UTC interval, schema, and expected provenance.

        Returns:
            Validated futures-bar events; source sequence and receive time remain unset when the
            archived CSV does not supply them.

        Raises:
            KeyError: If the dataset ID has no registered Rithmic archive.
            ValueError: If request identity, archive hashes, audit windows, mapping, timestamps,
                prices, volumes, or normalized bar rows are invalid.
        """
        try:
            receipt = self._archives[reference.dataset_id]
        except KeyError as exc:
            raise KeyError("dataset id is not registered with this Rithmic source") from exc
        if reference.instrument_id != receipt.instrument_id:
            raise ValueError("dataset instrument differs from the Rithmic archive")
        if (
            reference.schema.event_type != "futures_bar"
            or reference.schema.version != FUTURES_BAR_SCHEMA_ID
            or reference.schema.fields != tuple(FUTURES_BAR_SCHEMA.names)
            or reference.schema.time_field != "event_time"
        ):
            raise ValueError("dataset reference does not match the futures-bar schema")
        start_ns = _datetime_ns(reference.start)
        end_ns = _datetime_ns(reference.end)
        receipt_start_ns = _datetime_ns(receipt.start)
        receipt_end_ns = _datetime_ns(receipt.end)
        if start_ns < receipt_start_ns or end_ns > receipt_end_ns:
            raise ValueError("dataset reference is outside the Rithmic archive request")
        if reference.provenance_id != self.provenance_id(receipt):
            raise ValueError("dataset reference does not match Rithmic archive provenance")

        root = receipt.root.resolve(strict=True)
        m1_files = _verify_file_manifest(root, receipt.provider_contract)
        _verify_audit(root, receipt)
        events = _normalize_m1_files(
            m1_files,
            receipt=receipt,
            instrument_master=self._instrument_master,
            start_ns=start_ns,
            end_ns=end_ns,
        )
        table = pa.Table.from_pylist(events, schema=FUTURES_BAR_SCHEMA)
        problems = validate_futures_bars(table)
        if problems:
            raise ValueError(f"normalized Rithmic M1 bars failed validation: {problems[0].reason}")
        return MarketDataset(reference=reference, events=tuple(events))


def _verify_file_manifest(root: Path, contract: str) -> tuple[Path, ...]:
    """Verify every listed raw file and return the contract's Last M1 CSV paths.

    Args:
        root: Archive directory containing the hash manifest and raw responses.
        contract: Provider contract name used to select the Last M1 CSV files.

    Returns:
        Sorted paths for the hashed Last M1 CSV files belonging to ``contract``.

    Raises:
        ValueError: If the manifest is missing, malformed, incomplete, or mismatched.
    """
    manifest_path = root / "raw-data-sha256.txt"
    m1_files: list[Path] = []
    seen: set[Path] = set()
    try:
        lines = manifest_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError("Rithmic raw-data hash manifest is unavailable") from exc
    for line in lines:
        digest, separator, raw_relative = line.partition("  ")
        relative = Path(raw_relative)
        if (
            not separator
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            or relative.is_absolute()
            or ".." in relative.parts
        ):
            raise ValueError("Rithmic raw-data hash manifest is invalid")
        path = _confined_file(root, relative)
        if path in seen:
            raise ValueError("Rithmic raw-data hash manifest has duplicate paths")
        seen.add(path)
        if _file_digest(path, root) != digest:
            raise ValueError("Rithmic raw file checksum differs from its manifest")
        parts = relative.parts
        if (
            len(parts) >= 3
            and parts[0] == contract
            and parts[1] == "LastM1"
            and path.suffix == ".csv"
        ):
            m1_files.append(path)
    if not m1_files:
        raise ValueError("Rithmic archive has no hashed Last M1 CSV files")
    return tuple(sorted(m1_files))


def _verify_audit(root: Path, receipt: RithmicM1ArchiveReceipt) -> None:
    """Require verified or zero-row empty windows across the archive interval.

    Args:
        root: Archive directory containing ``_audit_latest_run.csv``.
        receipt: Archive bounds and provider contract used to filter audit rows.

    Raises:
        ValueError: If matching audit rows are malformed, incomplete, or unsafe.
    """
    path = root / "_audit_latest_run.csv"
    start_ns = _datetime_ns(receipt.start)
    end_ns = _datetime_ns(receipt.end)
    windows: list[tuple[int, int]] = []
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            rows = csv.DictReader(stream)
            for row in rows:
                if row.get("contract") != receipt.provider_contract or row.get("kind") != _M1_KIND:
                    continue
                status = row.get("status")
                if status not in {"verified", "expected_empty"}:
                    raise ValueError("Rithmic M1 audit contains a non-verified window")
                if int(row.get("duplicate_rows", "-1")) != 0:
                    raise ValueError("Rithmic M1 audit contains a non-verified or duplicate window")
                if status == "expected_empty" and (
                    int(row.get("fetched_rows", "-1")) != 0 or int(row.get("saved_rows", "-1")) != 0
                ):
                    raise ValueError("Rithmic M1 audit expected-empty window contains rows")
                if json.loads(row.get("warnings", "null")) != []:
                    raise ValueError("Rithmic M1 audit contains warnings")
                window_start = _parse_utc_ns(row.get("start_utc", ""))
                window_end = _parse_utc_ns(row.get("end_utc_exclusive", ""))
                if window_end <= window_start:
                    raise ValueError("Rithmic M1 audit window has invalid bounds")
                if window_start < end_ns and window_end > start_ns:
                    windows.append((window_start, window_end))
    except (OSError, csv.Error, json.JSONDecodeError, TypeError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("Rithmic M1 audit"):
            raise
        raise ValueError("Rithmic M1 audit is missing or malformed") from exc
    windows.sort()
    cursor = start_ns
    for window_start, window_end in windows:
        if window_start != cursor:
            raise ValueError("Rithmic M1 audit has a gap or overlap")
        if window_end > end_ns:
            raise ValueError("Rithmic M1 audit extends beyond the archive request")
        cursor = window_end
    if cursor != end_ns:
        raise ValueError("Rithmic M1 audit does not cover the archive request")


def _normalize_m1_files(
    paths: tuple[Path, ...],
    *,
    receipt: RithmicM1ArchiveReceipt,
    instrument_master: InstrumentMaster,
    start_ns: int,
    end_ns: int,
) -> list[dict[str, Any]]:
    """Convert verified Rithmic M1 rows to exact-tick futures-bar events.

    Args:
        paths: Manifest-verified Last M1 CSV paths for the provider contract.
        receipt: Archive request bounds and provider-to-CME contract mapping.
        instrument_master: Effective-dated CME specifications for exact tick conversion.
        start_ns: Inclusive requested event-time start in UTC nanoseconds.
        end_ns: Exclusive requested event-time end in UTC nanoseconds.

    Returns:
        Chronologically sorted futures-bar rows with exact integer price ticks.

    Raises:
        ValueError: If a row is malformed, outside archive bounds, duplicated,
            off-minute, or inconsistent with the instrument mapping.
    """
    events: list[dict[str, Any]] = []
    for path in paths:
        try:
            with path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    if row.get("contract") != receipt.provider_contract:
                        raise ValueError("Rithmic M1 row has a mismatched provider contract")
                    bar_end_ns = _parse_utc_ns(row.get("timestamp_utc", ""))
                    if bar_end_ns % _MINUTE_NS:
                        raise ValueError("Rithmic M1 bar-end time is not minute-aligned")
                    event_time_ns = bar_end_ns - _MINUTE_NS
                    if not (
                        _datetime_ns(receipt.start) <= event_time_ns < _datetime_ns(receipt.end)
                    ):
                        raise ValueError("Rithmic M1 row falls outside the archive interval")
                    if not (start_ns <= event_time_ns < end_ns):
                        continue
                    spec = instrument_master.resolve(receipt.instrument_id, event_time_ns)
                    if spec.contract_code != receipt.cme_contract_code or spec.venue != "CME":
                        raise ValueError(
                            "instrument definition differs from Rithmic contract mapping"
                        )
                    volume = _parse_volume(row.get("volume", ""))
                    events.append(
                        {
                            "event_time": event_time_ns,
                            "received_at": None,
                            "available_at": bar_end_ns,
                            "source_sequence": None,
                            "source_flags": None,
                            "event_index": len(events),
                            "instrument_id": receipt.instrument_id,
                            "venue": spec.venue,
                            "source_id": "rithmic-history",
                            "channel_id": None,
                            "schema_id": FUTURES_BAR_SCHEMA_ID,
                            "open_ticks": spec.price_to_ticks(row["open_price"]),
                            "high_ticks": spec.price_to_ticks(row["high_price"]),
                            "low_ticks": spec.price_to_ticks(row["low_price"]),
                            "close_ticks": spec.price_to_ticks(row["close_price"]),
                            "volume": volume,
                        }
                    )
        except (OSError, csv.Error, InvalidOperation, TypeError, KeyError) as exc:
            raise ValueError("Rithmic M1 CSV is malformed") from exc
    events.sort(key=lambda event: int(event["event_time"]))
    event_times = [int(event["event_time"]) for event in events]
    if not events:
        raise ValueError("Rithmic M1 archive contains no bars for the requested interval")
    if len(event_times) != len(set(event_times)):
        raise ValueError("Rithmic M1 archive contains duplicate bar times")
    for index, event in enumerate(events):
        event["event_index"] = index
    return events


def _parse_volume(raw: str) -> int:
    """Parse an exact nonnegative integer volume from a CSV decimal field.

    Args:
        raw: CSV volume text supplied by the Rithmic historical response.

    Returns:
        The volume as a Python integer.

    Raises:
        ValueError: If the field is nonnumeric, negative, non-finite, or fractional.
    """
    try:
        value = Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError("Rithmic M1 volume is not numeric") from exc
    if not value.is_finite() or value < 0 or value != value.to_integral_value():
        raise ValueError("Rithmic M1 volume must be a nonnegative integer")
    return int(value)


def _parse_utc_ns(raw: str) -> int:
    """Parse an offset-aware provider timestamp to exact UTC nanoseconds.

    Args:
        raw: ISO 8601 timestamp text with an explicit UTC offset.

    Returns:
        The timestamp converted to integer nanoseconds since the Unix epoch.

    Raises:
        ValueError: If the timestamp is invalid or has no timezone offset.
    """
    try:
        value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Rithmic M1 timestamp is invalid") from exc
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Rithmic M1 timestamp must include a timezone")
    return _datetime_ns(value)


def _datetime_ns(value: datetime) -> int:
    """Convert an aware timestamp to integer UTC nanoseconds without float rounding.

    Args:
        value: Timezone-aware timestamp to convert.

    Returns:
        Integer nanoseconds since the Unix epoch.

    Raises:
        ValueError: If ``value`` is not timezone-aware.
    """
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    delta = value.astimezone(UTC) - _EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


def _file_digest(path: Path, root: Path) -> str:
    """Hash one confined file without loading it fully into memory.

    Args:
        path: Archive file to hash.
        root: Archive root that must contain ``path`` after symlink resolution.

    Returns:
        Lowercase SHA-256 digest of the file contents.

    Raises:
        OSError: If the root or file cannot be resolved or read.
        ValueError: If the resolved file escapes the archive or is not a file.
    """
    root_resolved = root.resolve(strict=True)
    resolved = path.resolve(strict=True)
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError("Rithmic archive path escapes its root") from exc
    if not resolved.is_file():
        raise ValueError("Rithmic archive entry is not a file")
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _confined_file(root: Path, relative: Path) -> Path:
    """Resolve a manifest path and reject targets escaping the archive root.

    Args:
        root: Archive root directory.
        relative: Relative path read from the archive hash manifest.

    Returns:
        Resolved regular file under ``root``.

    Raises:
        OSError: If the root or target cannot be resolved.
        ValueError: If the target escapes the root or is not a regular file.
    """
    root_resolved = root.resolve(strict=True)
    resolved = (root_resolved / relative).resolve(strict=True)
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError("Rithmic archive path escapes its root") from exc
    if not resolved.is_file():
        raise ValueError("Rithmic archive entry is not a file")
    return resolved


__all__ = ["RithmicM1ArchiveReceipt", "RithmicM1HistorySource"]
