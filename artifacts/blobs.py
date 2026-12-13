"""Immutable content-addressed storage for opaque artifact bytes.

A blob is stored under the SHA-256 digest of its bytes and is write-once.
Publishing identical bytes again returns the same reference without rewriting
the object, and an existing object whose bytes no longer match its name is
refused rather than trusted. Publication stages a temporary file in the target
shard, flushes it, verifies its digest, and links it into place without
clobbering, so a crash or a concurrent identical publish never exposes a
partial object.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

from .atomic import fsync_directory
from .contracts import ArtifactRef
from .identity import file_sha256
from .integrity import ArtifactChecksumError, ArtifactFileMissingError, ArtifactIntegrityError

_DIGEST = re.compile(r"[0-9a-f]{64}")
_COPY_CHUNK = 8 * 1024 * 1024
_READ_ONLY_MODE = 0o444
_WriteBlob = Callable[[BinaryIO], None]


def _validate_digest(sha256: str) -> str:
    """Accept only a lowercase 64-character hexadecimal SHA-256 digest.

    Args:
        sha256: Candidate digest used to name a blob.

    Returns:
        The validated digest.

    Raises:
        ValueError: The value cannot name a blob, including any path-like text.
    """
    if not isinstance(sha256, str) or not _DIGEST.fullmatch(sha256):
        raise ValueError(f"blob digest must be 64 lowercase hex characters: {sha256!r}")
    return sha256


def _reference(digest: str, media_type: str) -> ArtifactRef:
    """Build the logical reference for a stored blob.

    Args:
        digest: SHA-256 digest of the blob bytes.
        media_type: Media type recorded with the reference.

    Returns:
        A location-independent reference keyed by the digest.
    """
    return ArtifactRef(key=f"sha256:{digest}", media_type=media_type, sha256=digest)


class BlobStore:
    """Write-once local blob directory keyed by SHA-256 of the stored bytes.

    Objects live at ``<root>/sha256/<first two hex digits>/<digest>``.
    """

    def __init__(self, root: str | Path) -> None:
        """Bind the store to a root directory without creating it.

        Args:
            root: Directory that holds the blob shards.
        """
        self._root = Path(root)

    @property
    def root(self) -> Path:
        """Return the directory that holds the blob shards.

        Returns:
            The configured store root.
        """
        return self._root

    def path_for(self, sha256: str) -> Path:
        """Resolve the object path for a digest without touching the filesystem.

        Args:
            sha256: Lowercase hexadecimal SHA-256 digest.

        Returns:
            The sharded object path for that digest.
        """
        digest = _validate_digest(sha256)
        return self._root / "sha256" / digest[:2] / digest

    def put_bytes(self, payload: bytes, *, media_type: str) -> ArtifactRef:
        """Store in-memory bytes and return a reference to their digest.

        Args:
            payload: Complete object bytes.
            media_type: Non-empty media type recorded with the reference.

        Returns:
            Reference to the stored object.
        """
        digest = hashlib.sha256(payload).hexdigest()

        def write(handle: BinaryIO) -> None:
            """Write the in-memory payload into the staged file.

            Args:
                handle: Staging file opened for binary writing.
            """
            handle.write(payload)

        return self._publish(digest, media_type, write)

    def put_file(self, source: str | Path, *, media_type: str) -> ArtifactRef:
        """Copy a regular file into the store and return a reference to its digest.

        The copy is verified against the digest computed from the source. If the
        source changes while it is copied, nothing is published.

        Args:
            source: Regular file to store.
            media_type: Non-empty media type recorded with the reference.

        Returns:
            Reference to the stored object.

        Raises:
            ValueError: The source is not a regular file.
        """
        path = Path(source)
        if not path.is_file():
            raise ValueError(f"blob source must be a regular file: {path}")
        digest = file_sha256(path)

        def copy(handle: BinaryIO) -> None:
            """Stream the source file into the staged file in bounded chunks.

            Args:
                handle: Staging file opened for binary writing.
            """
            with path.open("rb") as stream:
                shutil.copyfileobj(stream, handle, _COPY_CHUNK)

        return self._publish(digest, media_type, copy)

    def verified_path(self, sha256: str) -> Path:
        """Return the object path after re-hashing its bytes.

        Args:
            sha256: Digest of the object to check.

        Returns:
            The object path, whose contents match ``sha256``.

        Raises:
            ArtifactFileMissingError: No object is stored under the digest.
            ArtifactIntegrityError: The stored entry is not a regular file.
            ArtifactChecksumError: The stored bytes do not match the digest.
        """
        path = self._existing(sha256)
        self._check_stored(path, sha256)
        return path

    def read_bytes(self, sha256: str) -> bytes:
        """Read an object and verify its bytes against the digest before returning them.

        Args:
            sha256: Digest of the object to read.

        Returns:
            The object bytes.

        Raises:
            ArtifactFileMissingError: No object is stored under the digest.
            ArtifactIntegrityError: The stored entry is not a regular file.
            ArtifactChecksumError: The stored bytes do not match the digest.
        """
        path = self._existing(sha256)
        self._require_regular_file(path, sha256)
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != sha256:
            raise ArtifactChecksumError(f"stored blob does not match its digest: sha256:{sha256}")
        return payload

    def _existing(self, sha256: str) -> Path:
        """Locate a stored object that must already exist.

        Args:
            sha256: Digest of the object to locate.

        Returns:
            The object path.

        Raises:
            ArtifactFileMissingError: No entry exists under the digest.
        """
        path = self.path_for(sha256)
        if not path.exists() and not path.is_symlink():
            raise ArtifactFileMissingError(f"blob is missing: sha256:{sha256}")
        return path

    @staticmethod
    def _require_regular_file(path: Path, digest: str) -> None:
        """Refuse a stored entry that is a symbolic link or not a regular file.

        Args:
            path: Stored object path.
            digest: Digest named by the object path.

        Raises:
            ArtifactIntegrityError: The entry is a symbolic link or not a regular file.
        """
        if path.is_symlink() or not path.is_file():
            raise ArtifactIntegrityError(f"stored blob is not a regular file: sha256:{digest}")

    @classmethod
    def _check_stored(cls, path: Path, digest: str) -> None:
        """Refuse a stored entry that is not a regular file with matching bytes.

        Args:
            path: Stored object path.
            digest: Digest the object must match.

        Raises:
            ArtifactIntegrityError: The entry is a symbolic link or not a regular file.
            ArtifactChecksumError: The bytes do not hash to ``digest``.
        """
        cls._require_regular_file(path, digest)
        if file_sha256(path) != digest:
            raise ArtifactChecksumError(f"stored blob does not match its digest: sha256:{digest}")

    def _publish(self, digest: str, media_type: str, write: _WriteBlob) -> ArtifactRef:
        """Stage, verify, and no-clobber link one object into the store.

        Args:
            digest: Expected SHA-256 digest of the bytes ``write`` produces.
            media_type: Non-empty media type recorded with the reference.
            write: Callable that writes the complete object into a handle.

        Returns:
            Reference to the stored object.

        Raises:
            ValueError: The media type is empty.
            ArtifactChecksumError: Staged bytes differ from the expected digest.
        """
        if not isinstance(media_type, str) or not media_type.strip():
            raise ValueError("blob media_type must be a non-empty string")
        final = self.path_for(digest)
        if final.exists() or final.is_symlink():
            self._check_stored(final, digest)
            return _reference(digest, media_type)

        shard = final.parent
        shard.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".partial-", dir=shard)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                write(handle)
                handle.flush()
                os.fsync(handle.fileno())
            if file_sha256(tmp) != digest:
                raise ArtifactChecksumError(f"blob bytes changed while staging: sha256:{digest}")
            os.chmod(tmp, _READ_ONLY_MODE)
            try:
                os.link(tmp, final)
            except FileExistsError:
                # A concurrent identical publish won the no-clobber link; keep its object.
                self._check_stored(final, digest)
            fsync_directory(shard)
        finally:
            tmp.unlink(missing_ok=True)
        return _reference(digest, media_type)
