"""Coverage of artifacts.stage_verify: verify staged outputs, then publish them atomically."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from artifacts.stage_verify import StagingError, _sha256, stage_then_publish


def _write(path: Path, data: bytes) -> Path:
    """Write bytes to a path, creating the parent directory first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _digest(data: bytes) -> str:
    """Return the SHA-256 hex digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def test_sha256_matches_hashlib_for_a_small_file(tmp_path: Path) -> None:
    """The streamed digest equals hashlib's digest of the same bytes."""
    path = _write(tmp_path / "small.bin", b"abc")
    assert _sha256(path) == _digest(b"abc")


def test_sha256_streams_files_longer_than_one_chunk(tmp_path: Path) -> None:
    """A file longer than the 1 MiB read chunk is hashed in full."""
    data = b"q" * ((1 << 20) + 5)
    assert _sha256(_write(tmp_path / "large.bin", data)) == _digest(data)


def test_verified_outputs_are_staged_and_published(tmp_path: Path) -> None:
    """Each verified output is staged, then published under its logical name."""
    source = _write(tmp_path / "src" / "model.bin", b"weights")
    stage_dir = tmp_path / "stage"
    publish_dir = tmp_path / "publish"

    published = stage_then_publish(
        {"model": source}, {"model": _digest(b"weights")}, stage_dir, publish_dir
    )

    assert published == {"model": publish_dir / "model"}
    assert (stage_dir / "model").read_bytes() == b"weights"
    assert (publish_dir / "model").read_bytes() == b"weights"
    assert sorted(p.name for p in publish_dir.iterdir()) == ["model"]


def test_publish_replaces_an_existing_published_file(tmp_path: Path) -> None:
    """The atomic rename replaces an earlier published file with the verified bytes."""
    source = _write(tmp_path / "src" / "report.txt", b"new")
    publish_dir = tmp_path / "publish"
    _write(publish_dir / "report", b"old")

    stage_then_publish(
        {"report": source}, {"report": _digest(b"new")}, tmp_path / "stage", publish_dir
    )

    assert (publish_dir / "report").read_bytes() == b"new"


def test_no_outputs_publishes_nothing(tmp_path: Path) -> None:
    """An empty output mapping stages and publishes no files and returns an empty mapping."""
    assert stage_then_publish({}, {}, tmp_path / "stage", tmp_path / "publish") == {}


def test_missing_manifest_digest_is_refused_before_anything_is_staged(tmp_path: Path) -> None:
    """An output without a recorded digest stops the call before any directory is created."""
    source = _write(tmp_path / "src" / "a.bin", b"a")

    with pytest.raises(StagingError, match=r"outputs without a manifest digest: \['b'\]"):
        stage_then_publish(
            {"a": source, "b": source},
            {"a": _digest(b"a")},
            tmp_path / "stage",
            tmp_path / "publish",
        )

    assert not (tmp_path / "stage").exists()
    assert not (tmp_path / "publish").exists()


def test_missing_output_file_removes_earlier_staged_copies(tmp_path: Path) -> None:
    """A missing output raises, removes the copies already staged, and publishes nothing."""
    good = _write(tmp_path / "src" / "a.bin", b"a")
    absent = tmp_path / "src" / "b.bin"
    manifest = {"a": _digest(b"a"), "b": _digest(b"b")}

    with pytest.raises(StagingError, match="output b is missing"):
        stage_then_publish(
            {"a": good, "b": absent}, manifest, tmp_path / "stage", tmp_path / "publish"
        )

    assert not (tmp_path / "stage" / "a").exists()
    assert list((tmp_path / "publish").iterdir()) == []


def test_digest_mismatch_removes_the_staged_copy_and_publishes_nothing(tmp_path: Path) -> None:
    """A staged file whose digest differs from the manifest is removed and never published."""
    source = _write(tmp_path / "src" / "a.bin", b"a")

    with pytest.raises(StagingError, match="differs from the manifest"):
        stage_then_publish({"a": source}, {"a": "0" * 64}, tmp_path / "stage", tmp_path / "publish")

    assert not (tmp_path / "stage" / "a").exists()
    assert list((tmp_path / "publish").iterdir()) == []


def test_one_bad_digest_discards_every_staged_copy(tmp_path: Path) -> None:
    """A single mismatch removes the good staged copies too, so nothing is published partially."""
    good = _write(tmp_path / "src" / "a.bin", b"a")
    bad = _write(tmp_path / "src" / "b.bin", b"b")
    manifest = {"a": _digest(b"a"), "b": "f" * 64}

    with pytest.raises(StagingError, match="output b digest"):
        stage_then_publish(
            {"a": good, "b": bad}, manifest, tmp_path / "stage", tmp_path / "publish"
        )

    assert not (tmp_path / "stage" / "a").exists()
    assert not (tmp_path / "stage" / "b").exists()
    assert list((tmp_path / "publish").iterdir()) == []
