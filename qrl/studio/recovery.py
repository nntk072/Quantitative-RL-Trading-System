"""Offline, verified backups of Studio state into new directories."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast

from artifacts.atomic import exclusive_file_lock, write_json_atomic

_SCHEMA = "studio-backup-v2"


def _hash(path: Path) -> str:
    """Compute the SHA-256 digest of a backup file.

    Args:
        path: Path to the input or output artifact.

    Returns:
        Hexadecimal SHA-256 of the file contents.
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _files(studio: Path) -> list[Path]:
    """Enumerate Studio state files eligible for offline backup.

    Args:
        studio: Studio state directory to inspect.

    Returns:
        Eligible state files under the Studio directory.
    """
    result = []
    for path in studio.rglob("*"):
        if path.is_symlink():
            raise ValueError("aliased Studio state")
        if not path.is_file():
            if not path.is_dir():
                raise ValueError("unsupported Studio state")
            continue
        if path.stat().st_nlink != 1:
            raise ValueError("aliased Studio state")
        if path.name.endswith(("-wal", "-shm", ".wal")):
            raise ValueError("database has an active journal; stop Studio cleanly")
        if not path.name.endswith(".lock"):
            result.append(path)
    return sorted(result)


def backup_studio(root: Path, destination: Path, *, offline: bool) -> dict[str, Any]:
    """Copy stopped Studio state to a new directory without changing the source.

    Args:
        root: Repository root containing the registered artifacts.
        destination: New destination for the copied or restored artifacts.
        offline: Explicit assertion that the Studio is stopped.

    Returns:
        Backup manifest and copied file identities.
    """
    if not offline:
        raise ValueError("stop Studio before backing up")
    studio = root.resolve() / "logs/studio"
    destination = destination.resolve()
    if (
        studio.resolve() != studio
        or not studio.is_dir()
        or destination.exists()
        or destination.is_relative_to(studio)
    ):
        raise ValueError("backup destination must be new and outside Studio state")
    with ExitStack() as stack:
        for lock in (
            "paper/control.lock",
            "paper/configured.lock",
            "assistant/threads/threads.lock",
            "assistant/editor/editor.lock",
            "assistant/reference-index.lock",
        ):
            if (studio / lock).exists():
                stack.enter_context(exclusive_file_lock(studio / lock, non_blocking=True))
        db = studio / "research.duckdb"
        if db.exists():
            import duckdb

            stack.enter_context(duckdb.connect(str(db), read_only=True))
        if (studio / "research.duckdb.wal").exists() or (studio / "alerts.sqlite3-wal").exists():
            raise ValueError("database has an active journal; stop Studio cleanly")
        files = _files(studio)
        size = sum(path.stat().st_size for path in files)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(destination.parent).free < size * 2 + 1024**2:
            raise OSError("insufficient backup space")
        destination.mkdir(mode=0o700)
        entries = {}
        original = {path: _hash(path) for path in files}
        for path in files:
            relative = path.relative_to(studio).as_posix()
            target = destination / "logs/studio" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if path == studio / "alerts.sqlite3":
                with (
                    sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True) as source,
                    sqlite3.connect(target) as copy,
                ):
                    source.backup(copy)
            else:
                shutil.copyfile(path, target)
            entries[relative] = _hash(target)
            if path != studio / "alerts.sqlite3" and entries[relative] != original[path]:
                raise ValueError("Studio state changed during backup")
            target.chmod(0o600)
        if _files(studio) != files or any(
            _hash(path) != digest for path, digest in original.items()
        ):
            raise ValueError("Studio state changed during backup")
        manifest = {"schema": _SCHEMA, "files": entries}
        write_json_atomic(destination / "backup-manifest.json", manifest, default=None)
        return cast(dict[str, Any], manifest)


def restore_studio(backup: Path, destination: Path) -> dict[str, Any]:
    """Verify a backup and restore into a new workspace without overwriting state.

    Args:
        backup: Directory containing the verified Studio backup.
        destination: New destination for the copied or restored artifacts.

    Returns:
        Restoration summary for the new workspace.
    """
    backup, destination = backup.resolve(), destination.resolve()
    if destination.exists() or destination.is_relative_to(backup):
        raise ValueError("restore destination must be new")
    manifest_path = backup / "backup-manifest.json"
    if (
        manifest_path.is_symlink()
        or not manifest_path.is_file()
        or manifest_path.stat().st_nlink != 1
        or manifest_path.stat().st_size > 32 * 1024**2
    ):
        raise ValueError("invalid backup manifest")
    manifest = json.loads(manifest_path.read_bytes())
    if (
        manifest.get("schema") != _SCHEMA
        or not isinstance(manifest.get("files"), dict)
        or len(manifest["files"]) > 100_000
    ):
        raise ValueError("invalid backup manifest")
    verified = {}
    for relative, digest in manifest["files"].items():
        path = Path(relative)
        if (
            path.is_absolute()
            or ".." in path.parts
            or not path.parts
            or path.name.endswith((".lock", "-wal", "-shm", ".wal"))
        ):
            raise ValueError("invalid backup member")
        source = backup / "logs/studio" / path
        if (
            source.resolve() != source
            or not source.is_file()
            or source.stat().st_nlink != 1
            or _hash(source) != digest
        ):
            raise ValueError("backup member identity differs")
        verified[relative] = digest
    destination.mkdir(parents=True, mode=0o700)
    for relative, digest in verified.items():
        target = destination / "logs/studio" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(backup / "logs/studio" / relative, target)
        target.chmod(0o600)
        if _hash(target) != digest:
            raise ValueError("restored member identity differs")
    write_json_atomic(destination / "backup-manifest.json", manifest, default=None)
    return cast(dict[str, Any], manifest)


def main() -> None:
    """Run an explicit offline backup or restore."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("backup", "restore"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    result = (
        backup_studio(args.source, args.destination, offline=args.offline)
        if args.action == "backup"
        else restore_studio(args.source, args.destination)
    )
    print(json.dumps({"files": len(result["files"]), "schema": result["schema"]}))


if __name__ == "__main__":
    main()
