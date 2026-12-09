"""Atomic cache writes and cache reads in market_data.native_abi (error and success branches)."""

from __future__ import annotations

from pathlib import Path

import pytest

from market_data.native_abi import read_cache, write_cache_atomic


def test_write_cache_atomic_creates_parent_and_writes_exact_bytes(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "cache" / "container.bin"

    write_cache_atomic(target, b"\x00container-bytes\xff")

    assert target.read_bytes() == b"\x00container-bytes\xff"
    assert sorted(path.name for path in target.parent.iterdir()) == ["container.bin"]


def test_write_cache_atomic_replaces_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "container.bin"
    target.write_bytes(b"old")

    write_cache_atomic(target, b"new")

    assert target.read_bytes() == b"new"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["container.bin"]


def test_write_cache_atomic_failure_leaves_no_partial_or_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "cache" / "container.bin"

    def refuse_fsync(fd: int) -> None:
        raise OSError("disk full during fsync")

    monkeypatch.setattr("market_data.native_abi.os.fsync", refuse_fsync)

    with pytest.raises(OSError, match="disk full during fsync"):
        write_cache_atomic(target, b"payload")

    assert not target.exists()
    assert list(target.parent.iterdir()) == []


def test_write_cache_atomic_failure_keeps_previous_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "container.bin"
    target.write_bytes(b"previous")

    def refuse_replace(src: str, dst: str) -> None:
        raise OSError("rename refused")

    monkeypatch.setattr("market_data.native_abi.os.replace", refuse_replace)

    with pytest.raises(OSError, match="rename refused"):
        write_cache_atomic(target, b"replacement")

    assert target.read_bytes() == b"previous"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["container.bin"]


def test_read_cache_returns_raw_container_bytes(tmp_path: Path) -> None:
    target = tmp_path / "container.bin"
    target.write_bytes(b"RAW\x00BYTES")

    assert read_cache(target) == b"RAW\x00BYTES"


def test_read_cache_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_cache(tmp_path / "absent.bin")
