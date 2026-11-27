"""Content-addressed storage of episode-ledger chunks through the artifacts BlobStore.

Each manifest and chunk file is stored once under its SHA-256, so ledgers that
share a chunk share its bytes. A small JSON index names the manifest, the chunks
and the logical fingerprint. The index is itself a blob, so one digest identifies
a whole ledger. Restoring a ledger re-verifies every blob, rebuilds the directory
layout, and checks that the restored identity and fingerprint match the index.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from artifacts.blobs import BlobStore
from artifacts.contracts import ArtifactRef
from artifacts.integrity import ArtifactIntegrityError

from .fingerprint import ledger_logical_fingerprint
from .reader import EpisodeLedger, open_episode_ledger
from .schema import LEDGER_TABLES, MANIFEST_NAME, EpisodeLedgerError
from .writer import new_ledger_directory

BLOB_INDEX_SCHEMA_VERSION: Final = "qrl.episode_ledger_blob_index.v1"
MANIFEST_MEDIA_TYPE: Final = "application/json"
CHUNK_MEDIA_TYPE: Final = "application/vnd.apache.parquet"
INDEX_MEDIA_TYPE: Final = "application/json"
_DIGEST: Final = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class BlobChunk:
    """One chunk entry of a blob index.

    Attributes:
        table: Logical table the chunk belongs to.
        relative_path: Chunk path relative to the ledger directory.
        sha256: Digest of the chunk bytes, which is also its blob name.
        rows: Row count declared for the chunk.
    """

    table: str
    relative_path: str
    sha256: str
    rows: int


@dataclass(frozen=True)
class LedgerBlobIndex:
    """Index that maps one committed ledger onto content-addressed blobs.

    Attributes:
        fingerprint: Logical fingerprint of the ledger.
        ledger_identity: SHA-256 of the manifest, which pins every chunk hash.
        manifest_sha256: Blob name of the manifest bytes.
        chunks: Chunk entries in table and chunk order.
    """

    fingerprint: str
    ledger_identity: str
    manifest_sha256: str
    chunks: tuple[BlobChunk, ...]

    def to_payload(self) -> dict[str, Any]:
        """Return the JSON-compatible form stored as the index blob.

        Returns:
            Mapping with the schema version and every index field.
        """
        return {
            "schema_version": BLOB_INDEX_SCHEMA_VERSION,
            "fingerprint": self.fingerprint,
            "ledger_identity": self.ledger_identity,
            "manifest_sha256": self.manifest_sha256,
            "chunks": [
                {"table": c.table, "path": c.relative_path, "sha256": c.sha256, "rows": c.rows}
                for c in self.chunks
            ],
        }


def store_ledger_blobs(directory: str | Path, store: BlobStore) -> ArtifactRef:
    """Store a committed ledger's manifest and chunks, and return its index reference.

    Each chunk is hashed while it is copied. A chunk whose bytes differ from the
    checksum declared by its manifest is refused, so nothing unverified is stored.

    Args:
        directory: Committed ledger directory.
        store: Blob store that receives the objects.

    Returns:
        Reference to the index blob. Its digest identifies the whole ledger.

    Raises:
        EpisodeLedgerError: If the ledger fails validation or a chunk changed.
    """
    ledger = open_episode_ledger(directory)
    fingerprint = ledger_logical_fingerprint(ledger)
    manifest_ref = store.put_file(ledger.directory / MANIFEST_NAME, media_type=MANIFEST_MEDIA_TYPE)
    if manifest_ref.sha256 != ledger.identity:
        raise EpisodeLedgerError("ledger manifest changed while it was being stored")
    chunks = _store_chunks(ledger, store)
    index = LedgerBlobIndex(
        fingerprint=fingerprint,
        ledger_identity=ledger.identity,
        manifest_sha256=manifest_ref.sha256,
        chunks=chunks,
    )
    payload = json.dumps(index.to_payload(), sort_keys=True, separators=(",", ":"))
    return store.put_bytes(payload.encode("utf-8"), media_type=INDEX_MEDIA_TYPE)


def read_ledger_blob_index(index_sha256: str, store: BlobStore) -> LedgerBlobIndex:
    """Load and validate the index blob of a stored ledger.

    Args:
        index_sha256: Digest of the index blob.
        store: Blob store that holds the index.

    Returns:
        The parsed index.

    Raises:
        EpisodeLedgerError: If the index is malformed or names an unknown table.
        ArtifactChecksumError: If the stored index bytes do not match their digest.
    """
    try:
        payload = json.loads(store.read_bytes(index_sha256).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EpisodeLedgerError(f"blob index is not valid JSON: sha256:{index_sha256}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != BLOB_INDEX_SCHEMA_VERSION:
        raise EpisodeLedgerError("blob index has an unsupported schema")
    chunks = tuple(_parse_chunk(entry) for entry in _list_field(payload, "chunks"))
    return LedgerBlobIndex(
        fingerprint=_digest_field(payload, "fingerprint"),
        ledger_identity=_digest_field(payload, "ledger_identity"),
        manifest_sha256=_digest_field(payload, "manifest_sha256"),
        chunks=chunks,
    )


def restore_ledger_from_blobs(
    index_sha256: str, store: BlobStore, destination: str | Path
) -> EpisodeLedger:
    """Rebuild a committed ledger directory from its blobs and verify it.

    The restored manifest must hash to the indexed identity, and the restored
    ledger must have the indexed logical fingerprint. If either check fails, the
    new directory is removed.

    Args:
        index_sha256: Digest of the index blob.
        store: Blob store that holds the ledger objects.
        destination: New or empty directory to create.

    Returns:
        The opened, verified restored ledger.

    Raises:
        EpisodeLedgerError: If the destination is not new, an index entry is unsafe,
            or the restored ledger does not match its index.
    """
    index = read_ledger_blob_index(index_sha256, store)
    root = new_ledger_directory(destination)
    try:
        shutil.copyfile(store.verified_path(index.manifest_sha256), root / MANIFEST_NAME)
        for chunk in index.chunks:
            target = _safe_target(root, chunk.relative_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(store.verified_path(chunk.sha256), target)
        restored = open_episode_ledger(root)
        if restored.identity != index.ledger_identity:
            raise EpisodeLedgerError("restored manifest does not match the indexed identity")
        if ledger_logical_fingerprint(restored) != index.fingerprint:
            raise EpisodeLedgerError("restored ledger does not match the indexed fingerprint")
    except (EpisodeLedgerError, ArtifactIntegrityError, OSError):
        shutil.rmtree(root, ignore_errors=True)
        raise
    return restored


def _store_chunks(ledger: EpisodeLedger, store: BlobStore) -> tuple[BlobChunk, ...]:
    """Store every chunk of a ledger in table order.

    Args:
        ledger: Opened ledger.
        store: Blob store that receives the chunk bytes.

    Returns:
        One entry per chunk, in table and chunk order.

    Raises:
        EpisodeLedgerError: If a chunk's bytes differ from its declared checksum.
    """
    entries: list[BlobChunk] = []
    for name in LEDGER_TABLES:
        for chunk in ledger.table_chunks[name]:
            ref = store.put_file(ledger.resolve_chunk(chunk), media_type=CHUNK_MEDIA_TYPE)
            if ref.sha256 != chunk.sha256:
                raise EpisodeLedgerError(f"chunk checksum mismatch: {chunk.relative_path}")
            entries.append(
                BlobChunk(
                    table=name,
                    relative_path=chunk.relative_path,
                    sha256=ref.sha256,
                    rows=chunk.rows,
                )
            )
    return tuple(entries)


def _parse_chunk(entry: Any) -> BlobChunk:
    """Validate one chunk entry of a blob index.

    Args:
        entry: Parsed JSON value of the entry.

    Returns:
        The typed chunk entry.

    Raises:
        EpisodeLedgerError: If the entry is malformed or names an unknown table.
    """
    if not isinstance(entry, dict):
        raise EpisodeLedgerError("blob index chunk entry must be an object")
    table = _str_field(entry, "table")
    if table not in LEDGER_TABLES:
        raise EpisodeLedgerError(f"blob index names an unknown table: {table}")
    rows = entry.get("rows")
    if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
        raise EpisodeLedgerError("blob index chunk rows must be a positive integer")
    relative = _str_field(entry, "path")
    _relative_chunk_path(relative)
    return BlobChunk(
        table=table,
        relative_path=relative,
        sha256=_digest_field(entry, "sha256"),
        rows=rows,
    )


def _str_field(payload: Mapping[str, Any], key: str) -> str:
    """Return a required string field of an index object.

    Args:
        payload: Parsed JSON object.
        key: Required key.

    Returns:
        The string value.

    Raises:
        EpisodeLedgerError: If the key is absent or not a string.
    """
    value = payload.get(key)
    if not isinstance(value, str):
        raise EpisodeLedgerError(f"blob index field must be a string: {key}")
    return value


def _digest_field(payload: Mapping[str, Any], key: str) -> str:
    """Return a required SHA-256 digest field of an index object.

    Args:
        payload: Parsed JSON object.
        key: Required key.

    Returns:
        The lowercase hexadecimal digest.

    Raises:
        EpisodeLedgerError: If the value is not a 64-character lowercase hexadecimal digest.
    """
    value = _str_field(payload, key)
    if not _DIGEST.fullmatch(value):
        raise EpisodeLedgerError(f"blob index field must be a SHA-256 digest: {key}")
    return value


def _list_field(payload: Mapping[str, Any], key: str) -> list[Any]:
    """Return a required list field of an index object.

    Args:
        payload: Parsed JSON object.
        key: Required key.

    Returns:
        The list value.

    Raises:
        EpisodeLedgerError: If the key is absent or not a list.
    """
    value = payload.get(key)
    if not isinstance(value, list):
        raise EpisodeLedgerError(f"blob index field must be a list: {key}")
    return value


def _relative_chunk_path(relative: str) -> Path:
    """Validate a relative chunk path from an index.

    Args:
        relative: Relative chunk path.

    Returns:
        The path as a :class:`Path`.

    Raises:
        EpisodeLedgerError: If the path is empty, absolute, or contains a parent reference.
    """
    path = Path(relative)
    if not relative or path.is_absolute() or ".." in path.parts:
        raise EpisodeLedgerError(f"blob index chunk path escapes the ledger: {relative}")
    return path


def _safe_target(root: Path, relative: str) -> Path:
    """Resolve a restore target inside the ledger directory.

    Args:
        root: Ledger directory being restored.
        relative: Relative chunk path from the index.

    Returns:
        Absolute target path inside ``root``.
    """
    return root / _relative_chunk_path(relative)


__all__ = [
    "BLOB_INDEX_SCHEMA_VERSION",
    "BlobChunk",
    "LedgerBlobIndex",
    "read_ledger_blob_index",
    "restore_ledger_from_blobs",
    "store_ledger_blobs",
]
