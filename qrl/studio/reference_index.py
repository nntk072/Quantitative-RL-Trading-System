"""Rebuildable local index of run manifest metadata."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from artifacts.atomic import exclusive_file_lock

from .disk_browser import _is_private_path


class RunReferenceIndex:
    """Search indexed run names without reading datasets or opening checkpoints."""

    def __init__(self, root: Path):
        """Bind the local reference index to the repository root.

        Args:
            root: Repository root containing the registered artifacts.
        """
        self.root = root.resolve()
        self.path = self.root / "logs/studio/assistant/reference-index.sqlite3"

    def rebuild(self) -> dict[str, Any]:
        """Build a replacement index and publish it only after a complete scan.

        Returns:
            Published index metadata.
        """
        base = self.root / "outputs"
        if not base.is_dir() or base.is_symlink():
            raise ValueError("outputs directory unavailable")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with exclusive_file_lock(self.path.with_suffix(".lock"), non_blocking=True):
            temporary = self.path.with_name(f"index-{uuid.uuid4().hex}.sqlite3")
            count = visited = 0
            total_bytes = 0
            deadline = time.monotonic() + 30
            try:
                with sqlite3.connect(temporary) as db:
                    db.execute(
                        "CREATE TABLE runs (path TEXT PRIMARY KEY, sha TEXT, size INTEGER, as_of TEXT)"
                    )
                    for parent, dirs, files in os.walk(base, followlinks=False):
                        visited += len(dirs) + len(files)
                        if visited > 100_000 or time.monotonic() > deadline:
                            raise ValueError("run index exceeds traversal budget")
                        dirs[:] = [
                            d
                            for d in dirs
                            if not (Path(parent) / d).is_symlink()
                            and not _is_private_path(self.root, Path(parent) / d)
                        ]
                        if "run_manifest.json" not in files:
                            continue
                        manifest = Path(parent) / "run_manifest.json"
                        if (
                            manifest.is_symlink()
                            or manifest.stat().st_nlink != 1
                            or manifest.stat().st_size > 2 * 1024**2
                        ):
                            continue
                        raw = manifest.read_bytes()
                        total_bytes += len(raw)
                        if total_bytes > 256 * 1024**2:
                            raise ValueError("run index exceeds byte budget")
                        stamp = datetime.fromtimestamp(manifest.stat().st_mtime, UTC).isoformat()
                        db.execute(
                            "INSERT INTO runs VALUES (?, ?, ?, ?)",
                            (
                                Path(parent).relative_to(self.root).as_posix(),
                                hashlib.sha256(raw).hexdigest(),
                                len(raw),
                                stamp,
                            ),
                        )
                        count += 1
                os.replace(temporary, self.path)
            finally:
                if temporary.exists():
                    temporary.unlink()
        return {"count": count, "kind": "metadata_index"}

    def search(self, query: str) -> list[dict[str, Any]]:
        """Return at most 100 indexed references. Opening revalidates the manifest.

        Args:
            query: Search or request parameters supplied by the interface.

        Returns:
            At most 100 matching indexed references.
        """
        if not self.path.is_file():
            return []
        with sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True) as db:
            rows = db.execute(
                "SELECT path, sha, size, as_of FROM runs WHERE instr(lower(path), ?) > 0 ORDER BY path LIMIT 100",
                (query.lower()[:120],),
            ).fetchall()
        return [
            {
                "kind": "run",
                "id": path,
                "sha256": sha,
                "size_bytes": size,
                "as_of": stamp,
                "scope": "indexed manifest metadata",
            }
            for path, sha, size, stamp in rows
        ]
