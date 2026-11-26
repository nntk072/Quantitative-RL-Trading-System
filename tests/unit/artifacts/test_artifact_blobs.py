from __future__ import annotations

import errno
import hashlib
import io
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from artifacts.blobs import BlobStore
from artifacts.contracts import ArtifactRef
from artifacts.integrity import (
    ArtifactChecksumError,
    ArtifactFileMissingError,
    ArtifactIntegrityError,
)

PAYLOAD = b'{"net_return": 0.12}\n'
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()
MEDIA = "application/json"


class _FullDisk(io.BytesIO):
    def write(self, data: bytes) -> int:  # type: ignore[override]
        raise OSError(errno.ENOSPC, "No space left on device")


def _shard_entries(root: Path) -> list[str]:
    """Return every entry under the store, including staging debris."""
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))


def test_put_bytes_returns_digest_reference_and_stores_read_only_object(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")

    ref = store.put_bytes(PAYLOAD, media_type=MEDIA)

    assert ref == ArtifactRef(key=f"sha256:{DIGEST}", media_type=MEDIA, sha256=DIGEST)
    stored = store.path_for(DIGEST)
    assert stored == tmp_path / "blobs" / "sha256" / DIGEST[:2] / DIGEST
    assert stored.read_bytes() == PAYLOAD
    assert stat_mode(stored) == 0o444
    assert store.read_bytes(DIGEST) == PAYLOAD
    assert store.verified_path(DIGEST) == stored


def test_put_file_stores_source_bytes_under_their_digest(tmp_path: Path) -> None:
    source = tmp_path / "metrics.json"
    source.write_bytes(PAYLOAD)
    store = BlobStore(tmp_path / "blobs")

    ref = store.put_file(source, media_type=MEDIA)

    assert ref.sha256 == DIGEST
    assert store.read_bytes(DIGEST) == PAYLOAD
    assert source.read_bytes() == PAYLOAD


def test_duplicate_publish_returns_same_reference_without_rewriting(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    first = store.put_bytes(PAYLOAD, media_type=MEDIA)
    stored = store.path_for(DIGEST)
    inode = stored.stat().st_ino

    second = store.put_bytes(PAYLOAD, media_type=MEDIA)

    assert second == first
    assert stored.stat().st_ino == inode
    assert _shard_entries(tmp_path / "blobs") == sorted(
        ["sha256", f"sha256/{DIGEST[:2]}", f"sha256/{DIGEST[:2]}/{DIGEST}"]
    )


def test_concurrent_identical_publishes_leave_one_object_and_no_staging(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    barrier = threading.Barrier(4, timeout=10)

    def publish() -> ArtifactRef:
        barrier.wait()
        return store.put_bytes(PAYLOAD, media_type=MEDIA)

    with ThreadPoolExecutor(max_workers=4) as pool:
        refs = [future.result() for future in [pool.submit(publish) for _ in range(4)]]

    assert set(refs) == {ArtifactRef(f"sha256:{DIGEST}", MEDIA, DIGEST)}
    shard = tmp_path / "blobs" / "sha256" / DIGEST[:2]
    assert sorted(path.name for path in shard.iterdir()) == [DIGEST]


def test_losing_link_race_accepts_the_identical_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = BlobStore(tmp_path / "blobs")
    winner = store.path_for(DIGEST)
    real_fsync = os.fsync

    def racing_fsync(fd: int) -> None:
        # An identical concurrent publish links its object after our existence check
        # and before our no-clobber link, so our link must lose.
        if not winner.exists():
            winner.parent.mkdir(parents=True, exist_ok=True)
            winner.write_bytes(PAYLOAD)
        real_fsync(fd)

    monkeypatch.setattr("artifacts.blobs.os.fsync", racing_fsync)

    ref = store.put_bytes(PAYLOAD, media_type=MEDIA)

    assert ref.sha256 == DIGEST
    assert winner.read_bytes() == PAYLOAD
    assert sorted(path.name for path in winner.parent.iterdir()) == [DIGEST]


def test_losing_link_race_refuses_a_corrupt_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = BlobStore(tmp_path / "blobs")
    winner = store.path_for(DIGEST)
    real_fsync = os.fsync

    def racing_fsync(fd: int) -> None:
        if not winner.exists():
            winner.parent.mkdir(parents=True, exist_ok=True)
            winner.write_bytes(b"not the same bytes\n")
        real_fsync(fd)

    monkeypatch.setattr("artifacts.blobs.os.fsync", racing_fsync)

    with pytest.raises(ArtifactChecksumError, match=DIGEST):
        store.put_bytes(PAYLOAD, media_type=MEDIA)
    assert winner.read_bytes() == b"not the same bytes\n"


def test_disk_full_during_put_publishes_nothing_and_removes_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = BlobStore(tmp_path / "blobs")

    def full_disk_fdopen(fd: int, mode: str = "rb") -> _FullDisk:
        os.close(fd)
        return _FullDisk()

    monkeypatch.setattr("artifacts.blobs.os.fdopen", full_disk_fdopen)

    with pytest.raises(OSError) as info:
        store.put_bytes(PAYLOAD, media_type=MEDIA)

    assert info.value.errno == errno.ENOSPC
    assert not store.path_for(DIGEST).exists()
    assert [path for path in (tmp_path / "blobs").rglob("*") if path.is_file()] == []


def test_interrupted_put_before_link_publishes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = BlobStore(tmp_path / "blobs")

    def interrupt(_fd: int) -> None:
        raise KeyboardInterrupt("simulated kill during fsync")

    monkeypatch.setattr("artifacts.blobs.os.fsync", interrupt)

    with pytest.raises(KeyboardInterrupt):
        store.put_bytes(PAYLOAD, media_type=MEDIA)

    assert not store.path_for(DIGEST).exists()
    assert [path for path in (tmp_path / "blobs").rglob("*") if path.is_file()] == []


def test_source_changed_during_copy_is_refused_without_publishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "metrics.json"
    source.write_bytes(PAYLOAD)
    store = BlobStore(tmp_path / "blobs")

    def tampered_copy(_src: object, dst: io.BufferedIOBase, *args: object) -> None:
        dst.write(b'{"net_return": -9.0}\n')

    monkeypatch.setattr("artifacts.blobs.shutil.copyfileobj", tampered_copy)

    with pytest.raises(ArtifactChecksumError, match="changed while staging"):
        store.put_file(source, media_type=MEDIA)

    assert not store.path_for(DIGEST).exists()


def test_corrupted_stored_blob_is_refused_by_read_and_duplicate_publish(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    store.put_bytes(PAYLOAD, media_type=MEDIA)
    stored = store.path_for(DIGEST)
    stored.chmod(0o644)
    corrupted = bytearray(PAYLOAD)
    corrupted[0] ^= 0x01
    stored.write_bytes(bytes(corrupted))

    with pytest.raises(ArtifactChecksumError, match=DIGEST):
        store.read_bytes(DIGEST)
    with pytest.raises(ArtifactChecksumError, match=DIGEST):
        store.verified_path(DIGEST)
    with pytest.raises(ArtifactChecksumError, match=DIGEST):
        store.put_bytes(PAYLOAD, media_type=MEDIA)
    assert stored.read_bytes() == bytes(corrupted)


def test_symbolic_link_under_digest_is_refused(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    stored = store.path_for(DIGEST)
    stored.parent.mkdir(parents=True)
    target = tmp_path / "elsewhere.bin"
    target.write_bytes(PAYLOAD)
    stored.symlink_to(target)

    with pytest.raises(ArtifactIntegrityError, match="not a regular file"):
        store.read_bytes(DIGEST)


def test_missing_blob_is_reported_with_typed_error(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")

    with pytest.raises(ArtifactFileMissingError, match=DIGEST):
        store.read_bytes(DIGEST)


@pytest.mark.parametrize(
    "bad_digest",
    ["../../etc/passwd", DIGEST.upper(), DIGEST[:63], "g" * 64, ""],
)
def test_digest_must_be_lowercase_sha256_hex(tmp_path: Path, bad_digest: str) -> None:
    store = BlobStore(tmp_path / "blobs")

    with pytest.raises(ValueError, match="64 lowercase hex"):
        store.path_for(bad_digest)


@pytest.mark.parametrize("media_type", ["", "   "])
def test_media_type_must_be_non_empty(tmp_path: Path, media_type: str) -> None:
    store = BlobStore(tmp_path / "blobs")

    with pytest.raises(ValueError, match="media_type"):
        store.put_bytes(PAYLOAD, media_type=media_type)


def test_put_file_rejects_directories(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")

    with pytest.raises(ValueError, match="regular file"):
        store.put_file(tmp_path, media_type=MEDIA)


def stat_mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


def test_put_file_from_another_filesystem_links_the_object_on_the_store_device(
    tmp_path: Path,
) -> None:
    other = Path("/dev/shm")
    if not other.is_dir() or other.stat().st_dev == tmp_path.stat().st_dev:
        pytest.skip("host has no second filesystem to act as the local staging device")
    store = BlobStore(tmp_path / "blobs")
    with tempfile.TemporaryDirectory(dir=other, prefix="blob-local-") as local_root:
        source = Path(local_root) / "metrics.json"
        source.write_bytes(PAYLOAD)
        assert source.stat().st_dev != tmp_path.stat().st_dev

        ref = store.put_file(source, media_type=MEDIA)

    assert ref.sha256 == DIGEST
    assert store.path_for(DIGEST).stat().st_dev == tmp_path.stat().st_dev
    assert store.read_bytes(DIGEST) == PAYLOAD
