"""Verified mirror of a local artifact tree onto durable storage.

A local run tree is copied beside the destination, so the final rename stays on
the destination filesystem. The source digests are recorded before the copy,
written as the copy's file index, flushed, and then checked against the bytes
actually present in the copy. Only a copy that verifies is renamed into place.
A failed copy, a changed source, or a concurrent publish leaves no destination
directory behind.
"""

from __future__ import annotations

import errno
import tempfile
from pathlib import Path
from shutil import copytree

from .atomic import fsync_directory, fsync_tree
from .integrity import file_index_entries, verify_file_index, write_index_entries


def mirror_verified_tree(source: str | Path, destination: str | Path) -> Path:
    """Copy a directory tree to ``destination`` and verify the durable copy before publishing.

    The destination receives a file index that lists exactly the files copied,
    so it can be checked later with :func:`artifacts.integrity.verify_file_index`.
    The source is not modified.

    Args:
        source: Local directory tree to mirror.
        destination: Path that must not exist yet; its parent must be writable.

    Returns:
        The resolved destination path.

    Raises:
        ValueError: The source is not a directory.
        FileExistsError: The destination already exists or was published concurrently.
        ArtifactIntegrityError: The source holds symbolic links or unsafe entries.
        ArtifactChecksumError: The copy does not match the recorded source digests.
    """
    src, dst = Path(source).resolve(), Path(destination).resolve()
    if not src.is_dir():
        raise ValueError(f"mirror source must be a directory: {src}")
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    expected = file_index_entries(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{dst.name}.", dir=dst.parent) as temp_dir:
        staged = Path(temp_dir) / "mirror"
        copytree(src, staged)
        write_index_entries(staged, expected)
        fsync_tree(staged)
        # Re-hash the staged bytes against the digests recorded before the copy.
        verify_file_index(staged)
        try:
            staged.rename(dst)
        except OSError as exc:
            if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
                message = "mirror destination already published"
                raise FileExistsError(errno.EEXIST, message, str(dst)) from exc
            raise
        fsync_directory(dst.parent)
    return dst
