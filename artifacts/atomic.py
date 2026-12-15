from __future__ import annotations

import json
import os
import stat
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any


def fsync_directory(path: str | Path) -> None:
    """Flush a directory's entries (created, renamed, or linked names) to stable storage.

    Args:
        path: Directory whose entry changes must survive a crash.
    """
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_tree(root: str | Path) -> None:
    """Flush every regular file and directory under ``root`` before it is published.

    Symbolic links are skipped because ``os.open`` would follow them. Directories
    are flushed bottom-up so each entry list is durable before its parent.

    Args:
        root: Staged directory tree to flush.
    """
    for current, _dirnames, filenames in os.walk(root, followlinks=False, topdown=False):
        for name in filenames:
            path = Path(current, name)
            if path.is_symlink():
                continue
            fd = os.open(path, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        fsync_directory(current)


def _atomic_replace(path: Path, payload: bytes, *, new_file_mode: int | None = None) -> Path:
    """Write ``payload`` to a sibling temp file, fsync it, and atomically replace ``path``.

    Creates missing parent directories. An existing destination keeps its
    permission bits; a new one gets ``new_file_mode`` when provided. The temp
    file is removed on failure so ``path`` is never left partially written.

    Args:
        path: Destination file to create or replace.
        payload: Raw bytes flushed to disk before the replace.
        new_file_mode: POSIX mode bits applied only when ``path`` does not yet exist.

    Returns:
        The destination ``path`` after the replace succeeds.
    """
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else new_file_mode
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            # Flush to disk before the rename so a crash cannot publish an empty or partial file.
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
        fsync_directory(path.parent)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def write_text_atomic(
    path: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
    new_file_mode: int | None = None,
) -> Path:
    """Write text by replacing the destination atomically.

    Args:
        path: Destination file.
        text: Complete text to write.
        encoding: Text encoding used for the temporary and destination files.
        new_file_mode: Optional permissions for a newly created destination.

    Returns:
        The destination path after the atomic replace succeeds.
    """
    return _atomic_replace(Path(path), text.encode(encoding), new_file_mode=new_file_mode)


def write_bytes_atomic(path: str | Path, payload: bytes) -> Path:
    """Atomically write opaque bytes while preserving the destination on failure.

    Args:
        path: Destination file to create or replace.
        payload: Raw bytes to write.

    Returns:
        The destination path after the atomic replace succeeds.
    """
    return _atomic_replace(Path(path), payload)


def write_json_atomic(
    path: str | Path,
    value: Any,
    *,
    default: Callable[[Any], Any] | None = str,
    new_file_mode: int | None = None,
) -> Path:
    """Atomically serialize JSON using the repository's canonical formatting.

    Pass ``default=None`` for strict JSON validation; the normal default keeps
    the historical string fallback used by metadata writers.

    Args:
        path: Destination file to create or replace.
        value: JSON-serializable object, written with sorted keys, two-space indent, and a trailing newline.
        default: ``json.dumps`` fallback for unserializable objects; ``None`` raises ``TypeError`` instead.
        new_file_mode: POSIX mode bits applied only when ``path`` does not yet exist.

    Returns:
        The destination path after the atomic replace succeeds.
    """
    return write_text_atomic(
        path,
        json.dumps(value, indent=2, sort_keys=True, default=default) + "\n",
        new_file_mode=new_file_mode,
    )
