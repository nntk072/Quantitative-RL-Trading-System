"""Portable file-lock and pinned checkpoint publication contracts."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from artifacts import atomic
from artifacts.checkpoint_resume import copy_checkpoint_artifact, write_fit_stop_latch


def test_windows_lock_initializes_empty_binary_file_and_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[int, int, int]] = []
    windows = SimpleNamespace(
        LK_NBLCK=1,
        LK_LOCK=2,
        LK_UNLCK=3,
        locking=lambda fd, mode, size: calls.append((fd, mode, size)),
    )
    monkeypatch.setattr(atomic, "_is_windows", lambda: True)
    monkeypatch.setattr(atomic, "importlib", SimpleNamespace(import_module=lambda _: windows))
    path = tmp_path / "lock"
    with path.open("a+b") as handle:
        atomic.lock_file_handle(handle, non_blocking=True)
        atomic.unlock_file_handle(handle)
        assert calls == [(handle.fileno(), 1, 1), (handle.fileno(), 3, 1)]
    assert path.read_bytes() == b"\0"


def test_windows_nonblocking_lock_reports_contention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def busy(_fd: int, _mode: int, _size: int) -> None:
        raise OSError("busy")

    windows = SimpleNamespace(LK_NBLCK=1, LK_LOCK=2, locking=busy)
    monkeypatch.setattr(atomic, "_is_windows", lambda: True)
    monkeypatch.setattr(atomic, "importlib", SimpleNamespace(import_module=lambda _: windows))
    with (tmp_path / "lock").open("a+b") as handle:
        with pytest.raises(BlockingIOError, match="another process"):
            atomic.lock_file_handle(handle, non_blocking=True)
        with pytest.raises(OSError, match="busy"):
            atomic.lock_file_handle(handle)


def test_checkpoint_copy_rejects_changed_bytes_without_publishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, destination = tmp_path / "source", tmp_path / "published"
    source.write_bytes(b"pinned")
    destination.write_bytes(b"previous")
    digest = hashlib.sha256(b"pinned").hexdigest()
    monkeypatch.setattr(shutil, "copyfile", lambda _src, dst: Path(dst).write_bytes(b"changed"))

    with pytest.raises(ValueError, match="changed during copy"):
        copy_checkpoint_artifact(source, destination, digest)

    assert destination.read_bytes() == b"previous"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["published", "source"]


def test_checkpoint_copy_requires_pinned_identity_and_publishes_verified_bytes(
    tmp_path: Path,
) -> None:
    source, destination = tmp_path / "source", tmp_path / "nested" / "published"
    source.write_bytes(b"pinned")
    digest = hashlib.sha256(b"pinned").hexdigest()
    with pytest.raises(ValueError, match="pinned identity"):
        copy_checkpoint_artifact(source, destination, "0" * 64)
    assert not destination.exists()
    copy_checkpoint_artifact(source, destination, digest)
    assert source.read_bytes() == destination.read_bytes() == b"pinned"


def test_fit_stop_latch_keeps_first_terminal_state(tmp_path: Path) -> None:
    import json

    path = tmp_path / "latch.json"
    write_fit_stop_latch(path, reason="budget", timestep=12)
    write_fit_stop_latch(path, reason="later", timestep=13)
    assert json.loads(path.read_text()) == {
        "schema": "fit-stop-latch-v1",
        "reason": "budget",
        "timestep": 12,
    }
