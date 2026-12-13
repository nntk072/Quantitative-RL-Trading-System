from __future__ import annotations

import errno
import json
import os
import tempfile
from pathlib import Path
from shutil import copytree

import pytest

from artifacts import mirror_verified_tree
from artifacts.integrity import (
    INDEX_NAME,
    ArtifactChecksumError,
    ArtifactIntegrityError,
    verify_file_index,
)

PAYLOAD = b'{"net_return": 0.12}\n'


def _source(root: Path) -> Path:
    source = root / "run_attempt"
    (source / "checkpoints").mkdir(parents=True)
    (source / "metrics.json").write_bytes(PAYLOAD)
    (source / "checkpoints" / "ppo_final.zip").write_bytes(b"weights")
    return source


def _siblings(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


def test_mirror_copies_tree_and_publishes_only_a_verified_indexed_copy(tmp_path: Path) -> None:
    source = _source(tmp_path)
    destination = tmp_path / "durable" / "run_attempt"

    result = mirror_verified_tree(source, destination)

    assert result == destination.resolve()
    assert (destination / "metrics.json").read_bytes() == PAYLOAD
    assert (destination / "checkpoints" / "ppo_final.zip").read_bytes() == b"weights"
    resolved = verify_file_index(destination)
    assert set(resolved) == {"metrics.json", "checkpoints/ppo_final.zip"}
    index = json.loads((destination / INDEX_NAME).read_text(encoding="utf-8"))
    assert set(index["files"]) == {"metrics.json", "checkpoints/ppo_final.zip"}
    assert not (source / INDEX_NAME).exists()
    assert _siblings(tmp_path / "durable") == ["run_attempt"]


def test_existing_destination_is_refused_and_left_untouched(tmp_path: Path) -> None:
    source = _source(tmp_path)
    destination = tmp_path / "durable" / "run_attempt"
    destination.mkdir(parents=True)
    (destination / "keep.txt").write_text("evidence\n", encoding="utf-8")

    with pytest.raises(FileExistsError):
        mirror_verified_tree(source, destination)

    assert (destination / "keep.txt").read_text(encoding="utf-8") == "evidence\n"
    assert _siblings(destination) == ["keep.txt"]


def test_source_must_be_a_directory(tmp_path: Path) -> None:
    file_source = tmp_path / "metrics.json"
    file_source.write_bytes(PAYLOAD)

    with pytest.raises(ValueError, match="must be a directory"):
        mirror_verified_tree(file_source, tmp_path / "durable" / "metrics")

    assert not (tmp_path / "durable").exists()


def test_symbolic_link_in_source_is_refused_before_any_copy(tmp_path: Path) -> None:
    source = _source(tmp_path)
    os.symlink(source / "metrics.json", source / "alias.json")
    durable = tmp_path / "durable"
    durable.mkdir()

    with pytest.raises(ArtifactIntegrityError, match="symbolic link"):
        mirror_verified_tree(source, durable / "run_attempt")

    assert _siblings(durable) == []


def test_corrupted_copy_is_refused_and_no_destination_is_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source(tmp_path)
    durable = tmp_path / "durable"
    destination = durable / "run_attempt"
    real_copytree = copytree

    def copy_then_flip_byte(src: object, dst: Path, *args: object, **kwargs: object) -> Path:
        result = real_copytree(src, dst)  # type: ignore[arg-type]
        target = dst / "metrics.json"
        corrupted = bytearray(target.read_bytes())
        corrupted[0] ^= 0x01
        target.write_bytes(bytes(corrupted))
        return result

    monkeypatch.setattr("artifacts.mirror.copytree", copy_then_flip_byte)

    with pytest.raises(ArtifactChecksumError, match="metrics.json"):
        mirror_verified_tree(source, destination)

    assert not destination.exists()
    assert _siblings(durable) == []


def test_source_growing_during_copy_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source(tmp_path)
    durable = tmp_path / "durable"
    destination = durable / "run_attempt"
    real_copytree = copytree

    def copy_then_add_file(src: object, dst: Path, *args: object, **kwargs: object) -> Path:
        result = real_copytree(src, dst)  # type: ignore[arg-type]
        (dst / "late.json").write_text("{}\n", encoding="utf-8")
        return result

    monkeypatch.setattr("artifacts.mirror.copytree", copy_then_add_file)

    with pytest.raises(ArtifactIntegrityError, match="unlisted"):
        mirror_verified_tree(source, destination)

    assert not destination.exists()
    assert _siblings(durable) == []


def test_disk_full_during_copy_publishes_nothing_and_removes_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source(tmp_path)
    durable = tmp_path / "durable"
    destination = durable / "run_attempt"

    def full_disk_copytree(src: object, dst: Path, *args: object, **kwargs: object) -> Path:
        dst.mkdir()
        (dst / "metrics.json").write_bytes(PAYLOAD[:4])
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("artifacts.mirror.copytree", full_disk_copytree)

    with pytest.raises(OSError) as info:
        mirror_verified_tree(source, destination)

    assert info.value.errno == errno.ENOSPC
    assert not destination.exists()
    assert _siblings(durable) == []
    assert (source / "metrics.json").read_bytes() == PAYLOAD


def test_copy_is_staged_on_the_destination_filesystem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source(tmp_path)
    durable = tmp_path / "durable"
    destination = durable / "run_attempt"
    observed: dict[str, object] = {}
    real_copytree = copytree

    def record_copy(src: object, dst: Path, *args: object, **kwargs: object) -> Path:
        staged = Path(dst).resolve()
        observed["parent_name"] = staged.parent.name
        observed["grandparent"] = staged.parent.parent
        observed["staging_dev"] = staged.parent.stat().st_dev
        return real_copytree(src, dst)  # type: ignore[arg-type]

    monkeypatch.setattr("artifacts.mirror.copytree", record_copy)

    mirror_verified_tree(source, destination)

    assert str(observed["parent_name"]).startswith(".run_attempt.")
    assert observed["grandparent"] == durable.resolve()
    assert observed["staging_dev"] == durable.stat().st_dev


@pytest.mark.parametrize(
    ("rename_errno", "raised_errno", "is_exists"),
    [(errno.ENOTEMPTY, errno.EEXIST, True), (errno.EXDEV, errno.EXDEV, False)],
)
def test_rename_failure_maps_concurrent_publish_and_propagates_others(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rename_errno: int,
    raised_errno: int,
    is_exists: bool,
) -> None:
    source = _source(tmp_path)
    durable = tmp_path / "durable"
    destination = durable / "run_attempt"

    def failing_rename(_src: object, _dst: object, *args: object, **kwargs: object) -> None:
        raise OSError(rename_errno, os.strerror(rename_errno))

    monkeypatch.setattr("os.rename", failing_rename)

    with pytest.raises(OSError) as info:
        mirror_verified_tree(source, destination)

    assert info.value.errno == raised_errno
    assert isinstance(info.value, FileExistsError) is is_exists
    assert not destination.exists()
    assert _siblings(durable) == []


def _other_filesystem(destination: Path) -> Path | None:
    """Return a directory on a different device than ``destination``, if the host has one."""
    shm = Path("/dev/shm")
    if not shm.is_dir() or shm.stat().st_dev == destination.stat().st_dev:
        return None
    return shm


def test_mirror_from_another_filesystem_publishes_a_verified_copy_on_destination_device(
    tmp_path: Path,
) -> None:
    other = _other_filesystem(tmp_path)
    if other is None:
        pytest.skip("host has no second filesystem to act as the local staging device")
    durable = tmp_path / "durable"
    destination = durable / "run_attempt"
    with tempfile.TemporaryDirectory(dir=other, prefix="artifact-local-") as local_root:
        source = _source(Path(local_root))
        assert source.stat().st_dev != tmp_path.stat().st_dev

        mirror_verified_tree(source, destination)

        assert destination.stat().st_dev == tmp_path.stat().st_dev
        assert (destination / "metrics.json").read_bytes() == PAYLOAD
        assert set(verify_file_index(destination)) == {
            "metrics.json",
            "checkpoints/ppo_final.zip",
        }
    assert _siblings(durable) == ["run_attempt"]
