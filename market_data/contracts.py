"""Logical market dataset identity and source interface."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True, slots=True)
class FinalizedCaptureIdentity:
    """Generic identity for a closed capture and its exact raw payload.

    The value binds local file evidence and a canonical request digest. It does not
    authenticate a provider or establish sequence continuity or source coverage.
    """

    manifest_path: Path
    manifest_sha256: str
    raw_payload_path: str
    raw_sha256: str
    raw_size_bytes: int
    request_sha256: str

    @classmethod
    def from_manifest(cls, manifest_path: Path) -> FinalizedCaptureIdentity:
        """Load a provider-neutral finalized-capture envelope from a manifest.

        Args:
            manifest_path: Capture manifest containing a closed source identity envelope.

        Returns:
            Identity bound to the manifest bytes and declared raw payload.

        Raises:
            OSError: If the manifest cannot be read.
            ValueError: If the envelope is missing, malformed, or not closed.
        """
        path = manifest_path.resolve(strict=True)
        raw_bytes = path.read_bytes()
        manifest = json.loads(raw_bytes)
        envelope = manifest.get("source_capture_identity") if isinstance(manifest, dict) else None
        if not isinstance(envelope, dict):
            raise ValueError("capture manifest lacks source_capture_identity")
        if envelope.get("schema_version") != "source-capture-identity.v1":
            raise ValueError("unsupported source capture identity schema")
        if envelope.get("state") != "closed":
            raise ValueError("source capture is not closed")
        raw_path = envelope.get("raw_payload_path")
        raw_sha256 = envelope.get("raw_sha256")
        raw_size_bytes = envelope.get("raw_size_bytes")
        request_sha256 = envelope.get("request_sha256")
        if (
            not isinstance(raw_path, str)
            or not raw_path
            or Path(raw_path).is_absolute()
            or ".." in Path(raw_path).parts
        ):
            raise ValueError("raw payload path must be a confined relative path")
        if not isinstance(raw_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", raw_sha256) is None:
            raise ValueError("raw_sha256 must be a lowercase SHA-256 digest")
        if (
            not isinstance(request_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", request_sha256) is None
        ):
            raise ValueError("request_sha256 must be a lowercase SHA-256 digest")
        if type(raw_size_bytes) is not int or raw_size_bytes < 0:
            raise ValueError("raw_size_bytes must be a nonnegative integer")
        return cls(
            manifest_path=path,
            manifest_sha256=hashlib.sha256(raw_bytes).hexdigest(),
            raw_payload_path=raw_path,
            raw_sha256=raw_sha256,
            raw_size_bytes=raw_size_bytes,
            request_sha256=request_sha256,
        )

    def verify(self) -> None:
        """Re-read and validate manifest and raw payload bytes at use time."""
        current = type(self).from_manifest(self.manifest_path)
        if current != self:
            raise ValueError("finalized capture manifest changed after identity resolution")
        raw_path = (self.manifest_path.parent / self.raw_payload_path).resolve(strict=True)
        try:
            raw_path.relative_to(self.manifest_path.parent.resolve(strict=True))
        except ValueError as exc:
            raise ValueError("raw payload path escapes capture directory") from exc
        raw_size_bytes = 0
        raw_digest = hashlib.sha256()
        with raw_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                raw_size_bytes += len(chunk)
                raw_digest.update(chunk)
        if raw_size_bytes != self.raw_size_bytes:
            raise ValueError("finalized capture raw payload size mismatch")
        if raw_digest.hexdigest() != self.raw_sha256:
            raise ValueError("finalized capture raw payload digest mismatch")

    def to_metadata(self) -> dict[str, object]:
        """Return the provider-neutral immutable dataset-manifest record.

        Returns:
            Closed capture identity fields suitable for embedding in a dataset manifest.
        """
        return {
            "schema_version": "source-capture-identity.v1",
            "state": "closed",
            "raw_payload_path": self.raw_payload_path,
            "raw_sha256": self.raw_sha256,
            "raw_size_bytes": self.raw_size_bytes,
            "request_sha256": self.request_sha256,
            "capture_manifest_sha256": self.manifest_sha256,
        }

    @staticmethod
    def validate_metadata(value: object, *, raw_sha256: object, request_sha256: object) -> None:
        """Validate an embedded identity record without requiring source files.

        Args:
            value: Dataset-manifest identity record to validate.
            raw_sha256: Dataset raw-source digest expected by the caller.
            request_sha256: Dataset request digest expected by the caller.

        Raises:
            ValueError: If the record is malformed or its digests differ from the dataset.
        """
        if not isinstance(value, dict):
            raise ValueError("source capture identity must be an object")
        if (
            value.get("schema_version") != "source-capture-identity.v1"
            or value.get("state") != "closed"
            or not isinstance(value.get("raw_payload_path"), str)
            or not value.get("raw_payload_path")
            or Path(value["raw_payload_path"]).is_absolute()
            or ".." in Path(value["raw_payload_path"]).parts
        ):
            raise ValueError("invalid source capture identity fields")
        for name in ("raw_sha256", "request_sha256", "capture_manifest_sha256"):
            digest = value.get(name)
            if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError(f"source capture identity has invalid {name}")
        if type(value.get("raw_size_bytes")) is not int or value["raw_size_bytes"] < 0:
            raise ValueError("source capture identity has invalid raw_size_bytes")
        if value["raw_sha256"] != raw_sha256 or value["request_sha256"] != request_sha256:
            raise ValueError("source capture identity differs from dataset source hashes")


@dataclass(frozen=True, slots=True)
class MarketEventSchema:
    """Declared event semantics, independent of the physical file format."""

    event_type: str
    version: str
    fields: tuple[str, ...]
    time_field: str

    def __post_init__(self) -> None:
        """Validate and initialize MarketEventSchema after construction.

        Raises:
            ValueError: If the event type, version, or time field is empty, ``fields`` is empty or
                has
                duplicates, or ``time_field`` is not among ``fields``.
        """
        if not self.event_type or not self.version or not self.time_field:
            raise ValueError("event type, schema version, and time field are required")
        if not self.fields or len(set(self.fields)) != len(self.fields):
            raise ValueError("event schema fields must be nonempty and unique")
        if self.time_field not in self.fields:
            raise ValueError("event schema time field must be declared")


@dataclass(frozen=True, slots=True)
class DatasetRef:
    """Stable logical dataset request that contains no storage path semantics."""

    dataset_id: str
    instrument_id: str
    start: datetime
    end: datetime
    timezone: str
    schema: MarketEventSchema
    provenance_id: str

    def __post_init__(self) -> None:
        """Validate and initialize DatasetRef after construction.

        Raises:
            ValueError: If the dataset, instrument, or provenance identity is empty, ``start`` or
                ``end`` is timezone-naive, ``start`` is not before ``end``, or the timezone is
                empty.
        """
        if not self.dataset_id or not self.instrument_id or not self.provenance_id:
            raise ValueError("dataset, instrument, and provenance identities are required")
        if self.start.tzinfo is None or self.end.tzinfo is None:
            raise ValueError("dataset bounds must be timezone-aware")
        if self.start >= self.end:
            raise ValueError("dataset start must precede end")
        if not self.timezone:
            raise ValueError("dataset timezone is required")


@dataclass(frozen=True, slots=True)
class MarketDataset:
    """Rows returned for a logical dataset request."""

    reference: DatasetRef
    events: tuple[Mapping[str, object], ...]


class DatasetSource(Protocol):
    """Resolve a logical dataset reference through one source or storage backend."""

    def load(self, reference: DatasetRef) -> MarketDataset:
        """Load market events for a validated logical dataset request.

        Args:
            reference: Dataset identity, time bounds, schema, and provenance.

        Returns:
            Events and the resolved dataset reference.
        """
        ...


__all__ = [
    "DatasetRef",
    "DatasetSource",
    "FinalizedCaptureIdentity",
    "MarketDataset",
    "MarketEventSchema",
]
