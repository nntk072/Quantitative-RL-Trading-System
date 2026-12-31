from __future__ import annotations

import importlib
import json
import os
import stat
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any


def _is_windows() -> bool:
    """Return whether the current host runtime uses Windows OS semantics.

    Returns:
        ``True`` on Windows (``os.name == "nt"``), else ``False``.
    """
    return os.name == "nt"


def fsync_directory(path: str | Path) -> None:
    """Flush a directory's entries (created, renamed, or linked names) to stable storage.

    On Windows (``os.name == "nt"``), ``os.open`` cannot open a directory for
    ``fsync``; NTFS commits directory entry updates synchronously during file
    replacement, so this function is a safe no-op on Windows.

    Args:
        path: Directory whose entry changes must survive a crash.
    """
    if _is_windows():
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_tree(root: str | Path) -> None:
    """Flush every regular file and directory under ``root`` before it is published.

    Symbolic links are skipped because ``os.open`` would follow them. Directories
    are flushed bottom-up so each entry list is durable before its parent. On
    Windows (``os.name == "nt"``), directory ``fsync`` and read-only file
    descriptor ``fsync`` are unsupported and skipped.

    Args:
        root: Staged directory tree to flush.
    """
    if _is_windows():
        return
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


def lock_file_handle(handle: IO[Any], *, non_blocking: bool = False) -> None:
    """Acquire an advisory exclusive lock on an open file handle across POSIX and Windows.

    Args:
        handle: Open writable file object supporting ``fileno()``.
        non_blocking: When ``True``, raise ``BlockingIOError`` immediately if
            another holder owns the lock.

    Raises:
        BlockingIOError: If ``non_blocking`` is ``True`` and the lock is busy.
    """
    fd = handle.fileno()
    if _is_windows():
        msvcrt = importlib.import_module("msvcrt")
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0" if "b" in getattr(handle, "mode", "") else "\0")
            handle.flush()
        handle.seek(0)
        mode = msvcrt.LK_NBLCK if non_blocking else msvcrt.LK_LOCK
        try:
            msvcrt.locking(fd, mode, 1)
        except OSError as exc:
            if non_blocking:
                raise BlockingIOError("file lock is held by another process") from exc
            raise
    else:
        fcntl = importlib.import_module("fcntl")
        flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if non_blocking else 0)
        fcntl.flock(fd, flags)


def unlock_file_handle(handle: IO[Any]) -> None:
    """Release an advisory exclusive lock previously acquired on ``handle``.

    Args:
        handle: Open locked file object supporting ``fileno()``.
    """
    fd = handle.fileno()
    if _is_windows():
        msvcrt = importlib.import_module("msvcrt")
        handle.seek(0)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        fcntl = importlib.import_module("fcntl")
        fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def exclusive_file_lock(path: str | Path, *, non_blocking: bool = False) -> Iterator[None]:
    """Acquire an advisory exclusive lock on ``path`` across POSIX and Windows.

    Creates missing parent directories and opens ``path`` in binary append/read
    mode. Uses ``fcntl.flock`` on POSIX and ``msvcrt.locking`` on Windows so
    callers share one portable contract without importing POSIX-only modules at
    module load time.

    Args:
        path: Lock file path.
        non_blocking: When ``True``, fail immediately with ``BlockingIOError``
            if another holder owns the lock.

    Yields:
        Control while the exclusive lock is held.

    Raises:
        BlockingIOError: If ``non_blocking`` is ``True`` and the lock is busy.
    """
    lock_path = Path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        lock_file_handle(handle, non_blocking=non_blocking)
        try:
            yield
        finally:
            unlock_file_handle(handle)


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
