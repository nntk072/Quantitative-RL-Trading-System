"""Storage backend contract, retention deletion rule, and durable checkpoint validation."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pytest

from artifacts.backend import BlobBackend
from artifacts.blobs import BlobStore
from artifacts.checkpoint_durability import validate_durable_checkpoint
from artifacts.contracts import ArtifactRef
from artifacts.integrity import ArtifactChecksumError, ArtifactFileMissingError
from artifacts.retention import RetentionClass, removable


class _MemoryBackend:
    """A second, in-memory backend used only to prove the contract is backend-neutral."""

    def __init__(self) -> None:
        self._objects: dict[str, bytes] = {}

    def put_bytes(self, payload: bytes, *, media_type: str) -> ArtifactRef:
        digest = hashlib.sha256(payload).hexdigest()
        self._objects.setdefault(digest, payload)
        return ArtifactRef(key=f"sha256:{digest}", media_type=media_type, sha256=digest)

    def read_bytes(self, sha256: str) -> bytes:
        payload = self._objects[sha256]
        if hashlib.sha256(payload).hexdigest() != sha256:
            raise ArtifactChecksumError("stored object does not match its digest")
        return payload


def test_local_and_memory_backends_both_satisfy_the_contract(tmp_path: Path) -> None:
    local = BlobStore(tmp_path / "blobs")
    memory = _MemoryBackend()
    assert isinstance(local, BlobBackend)
    assert isinstance(memory, BlobBackend)

    for backend in (local, memory):
        first = backend.put_bytes(b"payload", media_type="application/octet-stream")
        again = backend.put_bytes(b"payload", media_type="application/octet-stream")
        assert first.sha256 == again.sha256 == hashlib.sha256(b"payload").hexdigest()
        assert backend.read_bytes(first.sha256) == b"payload"


@pytest.mark.parametrize(
    ("retention", "referenced", "expected"),
    [
        (RetentionClass.DISPOSABLE, False, True),
        (RetentionClass.DISPOSABLE, True, False),
        (RetentionClass.RUN_RETAINED, False, False),
        (RetentionClass.EVIDENCE_RETAINED, False, False),
        (RetentionClass.BASELINE_PROMOTABLE, False, False),
    ],
)
def test_only_an_unreferenced_disposable_artifact_is_removable(
    retention: RetentionClass, referenced: bool, expected: bool
) -> None:
    assert removable(retention, referenced=referenced) is expected


def _zip_checkpoint(path: Path) -> str:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("policy.pth", b"weights" * 100)
        archive.writestr("data", b"{}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_complete_zip_checkpoint_with_its_declared_digest_passes(tmp_path: Path) -> None:
    path = tmp_path / "ckpt.zip"
    sha = _zip_checkpoint(path)
    validate_durable_checkpoint(path, expected_sha256=sha)


def test_a_missing_checkpoint_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ArtifactFileMissingError):
        validate_durable_checkpoint(tmp_path / "absent.zip", expected_sha256="0" * 64)


def test_a_checkpoint_with_a_different_digest_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "ckpt.zip"
    _zip_checkpoint(path)
    with pytest.raises(ArtifactChecksumError, match="does not match"):
        validate_durable_checkpoint(path, expected_sha256="0" * 64)


def test_a_truncated_zip_is_refused_even_when_the_digest_is_recomputed(tmp_path: Path) -> None:
    path = tmp_path / "ckpt.zip"
    _zip_checkpoint(path)
    truncated = path.read_bytes()[:-30]
    path.write_bytes(truncated)
    sha = hashlib.sha256(truncated).hexdigest()
    with pytest.raises(ArtifactChecksumError, match="not a readable zip"):
        validate_durable_checkpoint(path, expected_sha256=sha)
