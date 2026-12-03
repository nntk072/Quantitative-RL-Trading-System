"""Storage backend contract for content-addressed bytes.

:class:`BlobStore` is the local filesystem backend. Any other backend must satisfy this protocol:
it stores bytes under their SHA-256 digest, refuses bytes whose digest differs from the name, and
returns the same reference for identical bytes. No second backend exists yet; this is the contract
a future one must meet, not a plug-in mechanism.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .contracts import ArtifactRef


@runtime_checkable
class BlobBackend(Protocol):
    """Write-once, digest-addressed byte storage."""

    def put_bytes(self, payload: bytes, *, media_type: str) -> ArtifactRef:
        """Store bytes and return their reference.

        Args:
            payload: Bytes to store.
            media_type: Media type recorded with the reference.

        Returns:
            The reference; identical bytes return the same reference.
        """
        ...

    def read_bytes(self, sha256: str) -> bytes:
        """Return the stored bytes, refusing any copy whose digest no longer matches.

        Args:
            sha256: Digest the bytes are stored under.

        Returns:
            The stored bytes.
        """
        ...


__all__ = ["BlobBackend"]
