"""Append-only event log with per-record checksums and sequence numbers.

Each line is one canonical JSON record ``{"seq", "kind", "payload", "crc"}``, where ``crc`` is the
SHA-256 of the canonical JSON of the other three fields. Opening a log verifies every checksum and
the sequence contiguity; a corrupt, truncated or out-of-order record refuses the load, so the
runtime never restarts from a log it cannot trust. Records are flushed and fsynced on append.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class EventLogError(RuntimeError):
    """The event log cannot be trusted: corrupt, truncated, or not contiguous."""


def _canonical(value: dict[str, Any]) -> str:
    """Serialize a payload to canonical JSON so its checksum is stable.

    Args:
        value: JSON-serializable mapping to encode.

    Returns:
        Compact, key-sorted JSON text.

    Raises:
        TypeError: If ``value`` contains a value JSON cannot serialize.
        ValueError: If serialization encounters a non-finite number.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def payload_hash(payload: dict[str, Any]) -> str:
    """Return the hexadecimal SHA-256 digest of canonical JSON for ``payload``.

    Args:
        payload: JSON-serializable mapping to encode.

    Returns:
        Lowercase hexadecimal SHA-256 digest.

    Raises:
        TypeError: If ``payload`` contains a value JSON cannot serialize.
        ValueError: If serialization encounters a non-finite number.
    """
    return hashlib.sha256(_canonical(payload).encode()).hexdigest()


def _crc(seq: int, kind: str, payload: dict[str, Any]) -> str:
    """Return the SHA-256 checksum of a record's sequence number, kind and payload.

    Args:
        seq: Sequence number of the record.
        kind: Record kind, such as ``intent`` or ``sent``.
        payload: Record payload.

    Returns:
        Hex SHA-256 checksum.
    """
    return payload_hash({"seq": seq, "kind": kind, "payload": payload})


@dataclass(frozen=True, slots=True)
class EventRecord:
    """Represent one checksum-verified event log entry.

    Attributes:
        seq: Zero-based contiguous position in the log.
        kind: Event category recorded by the caller.
        payload: JSON-compatible event data.
    """

    seq: int
    kind: str
    payload: dict[str, Any]


class EventLog:
    """Maintain an append-only, checksum-verified JSONL event log.

    Attributes:
        path: Filesystem path used to load and append records.
        records: Verified records loaded at construction and appended in this instance.
    """

    def __init__(self, path: Path) -> None:
        """Open the log at ``path``, creating it if absent, and verify its contents.

        Args:
            path: File path of the log.

        Raises:
            EventLogError: If an existing log fails verification.
            OSError: If an existing log cannot be read.
        """
        self.path = path
        self.records: list[EventRecord] = self._load()
        self._next = self.records[-1].seq + 1 if self.records else 0

    def _load(self) -> list[EventRecord]:
        """Read and validate every record in the log file, refusing a truncated tail.

        Returns:
            Every record in the log, in sequence order.

        Raises:
            EventLogError: If the tail is truncated, a line is malformed, fields differ,
                sequence numbers are not contiguous, or a checksum fails.
            OSError: If the log exists but cannot be read.
        """
        if not self.path.exists():
            return []
        text = self.path.read_text(encoding="utf-8")
        if text and not text.endswith("\n"):
            raise EventLogError("the last record is truncated")
        records: list[EventRecord] = []
        for number, line in enumerate(text.splitlines()):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EventLogError(f"record {number} is not JSON") from exc
            if set(row) != {"seq", "kind", "payload", "crc"}:
                raise EventLogError(f"record {number} has unexpected fields")
            if row["seq"] != number:
                raise EventLogError(f"record {number} has sequence {row['seq']}")
            if row["crc"] != _crc(row["seq"], row["kind"], row["payload"]):
                raise EventLogError(f"record {number} fails its checksum")
            records.append(EventRecord(row["seq"], row["kind"], row["payload"]))
        return records

    def append(self, kind: str, payload: dict[str, Any]) -> EventRecord:
        """Append one record, flushed to disk before returning.

        Args:
            kind: Record type, for example ``intent`` or ``fill``.
            payload: JSON-compatible content.

        Returns:
            The appended record after its line has been flushed and fsynced.

        Raises:
            TypeError: If ``kind`` or ``payload`` cannot be serialized as JSON.
            ValueError: If serialization encounters a non-finite number.
            OSError: If directory creation, file writing, flushing, or fsync fails.
        """
        seq = self._next
        row = {"seq": seq, "kind": kind, "payload": payload, "crc": _crc(seq, kind, payload)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(_canonical(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        record = EventRecord(seq, kind, payload)
        self.records.append(record)
        self._next = seq + 1
        return record
