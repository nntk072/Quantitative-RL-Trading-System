"""Read-only inventory of stored artifact trees for retention review.

The inventory records, for every entry below a root, its kind, numeric owner,
size, SHA-256, symbolic-link target, and whether that link dangles or escapes
the root. For each directory it also reports the state of the file index and
of the manifest, and the retention class the manifest declares. It never
deletes, moves, or rewrites anything. Retention decisions stay with the owner
of each artifact.

This lives outside ``retention.py`` because ``manifest.py`` imports that module
for the retention enum, and the inventory needs the manifest reader.
"""

from __future__ import annotations

import os
import stat
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .identity import file_sha256
from .integrity import INDEX_NAME, verify_file_index
from .manifest import ArtifactManifest

_MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True, slots=True)
class InventoryEntry:
    """Observed state of one file, directory, or symbolic link under an inventoried root.

    Attributes:
        path: Relative POSIX path below the root, or ``.`` for the root itself.
        kind: One of ``file``, ``directory``, ``symlink``, or ``other``.
        owner_uid: Numeric owner of the entry, read without following links.
        owner_gid: Numeric group of the entry, read without following links.
        size: Byte size of a regular file, or None for other kinds.
        sha256: Digest of a regular file when hashing was requested, else None.
        symlink_target: Raw target text of a symbolic link, else None.
        dangling: True when a symbolic link's target does not exist.
        escapes_root: True when a symbolic link resolves outside the inventoried root.
        index_state: Verification state of a directory's file index, else None.
        manifest_state: Parse state of a directory's manifest, else None.
        retention: Retention class declared by a valid manifest, else None.
    """

    path: str
    kind: str
    owner_uid: int
    owner_gid: int
    size: int | None
    sha256: str | None
    symlink_target: str | None
    dangling: bool
    escapes_root: bool
    index_state: str | None
    manifest_state: str | None
    retention: str | None

    @property
    def is_problem(self) -> bool:
        """Report whether this entry needs review before any retention decision.

        Returns:
            True for a dangling or escaping link, or a directory whose index or manifest is invalid.
        """
        invalid_index = self.index_state is not None and self.index_state.startswith("invalid")
        invalid_manifest = self.manifest_state is not None and self.manifest_state.startswith(
            "invalid"
        )
        return self.dangling or self.escapes_root or invalid_index or invalid_manifest


@dataclass(frozen=True, slots=True)
class RetentionInventory:
    """Inventory of every entry under one root, sorted by relative path.

    Attributes:
        root: Absolute resolved root that was inventoried.
        entries: Observed entries, including the root as ``.``.
    """

    root: str
    entries: tuple[InventoryEntry, ...]

    def problems(self) -> tuple[InventoryEntry, ...]:
        """Return the entries that need review.

        Returns:
            Entries flagged by :attr:`InventoryEntry.is_problem`, in path order.
        """
        return tuple(entry for entry in self.entries if entry.is_problem)

    def to_dict(self) -> dict[str, Any]:
        """Return the inventory as a JSON-compatible mapping.

        Returns:
            Mapping with the root and a list of entry mappings.
        """
        return {"root": self.root, "entries": [asdict(entry) for entry in self.entries]}


def _kind(info: os.stat_result) -> str:
    """Classify a non-followed stat result.

    Args:
        info: Result of ``os.lstat`` for the entry.

    Returns:
        ``file``, ``directory``, ``symlink``, or ``other``.
    """
    if stat.S_ISLNK(info.st_mode):
        return "symlink"
    if stat.S_ISDIR(info.st_mode):
        return "directory"
    if stat.S_ISREG(info.st_mode):
        return "file"
    return "other"


def _index_state(path: Path, *, verify: bool) -> str | None:
    """Describe a directory's file index without modifying it.

    Args:
        path: Directory that may hold an index.
        verify: Whether to re-hash listed files; when False the index is only noted.

    Returns:
        None when no index exists, else ``valid``, ``not-verified``, or an ``invalid`` message.
    """
    index = path / INDEX_NAME
    if not index.is_file() or index.is_symlink():
        return None
    if not verify:
        return "not-verified"
    try:
        verify_file_index(path)
    except (OSError, ValueError) as exc:
        return f"invalid: {type(exc).__name__}: {exc}"
    return "valid"


def _manifest_state(path: Path) -> tuple[str | None, str | None]:
    """Parse a directory's manifest without modifying it.

    Args:
        path: Directory that may hold a manifest.

    Returns:
        Pair of ``(manifest_state, retention)``; both None when no manifest exists.
    """
    manifest = path / _MANIFEST_NAME
    if not manifest.is_file() or manifest.is_symlink():
        return None, None
    try:
        parsed = ArtifactManifest.read(manifest)
    except (OSError, ValueError) as exc:
        return f"invalid: {type(exc).__name__}: {exc}", None
    return "valid", str(parsed.retention)


def _describe(path: Path, relative: str, root: Path, *, verify: bool) -> InventoryEntry:
    """Observe one entry without following symbolic links.

    Args:
        path: Absolute path of the entry.
        relative: Relative POSIX path of the entry below ``root``.
        root: Resolved inventory root used to decide whether a link escapes.
        verify: Whether to hash files and re-verify indexes.

    Returns:
        The observed entry.
    """
    info = os.lstat(path)
    kind = _kind(info)
    target: str | None = None
    dangling = False
    escapes = False
    sha256: str | None = None
    size: int | None = None
    index_state: str | None = None
    manifest_state: str | None = None
    retention: str | None = None
    if kind == "symlink":
        target = os.readlink(path)
        dangling = not path.exists()
        escapes = not Path(os.path.realpath(path)).is_relative_to(root)
    elif kind == "file":
        size = info.st_size
        if verify:
            sha256 = file_sha256(path)
    elif kind == "directory":
        index_state = _index_state(path, verify=verify)
        manifest_state, retention = _manifest_state(path)
    return InventoryEntry(
        path=relative,
        kind=kind,
        owner_uid=info.st_uid,
        owner_gid=info.st_gid,
        size=size,
        sha256=sha256,
        symlink_target=target,
        dangling=dangling,
        escapes_root=escapes,
        index_state=index_state,
        manifest_state=manifest_state,
        retention=retention,
    )


def inventory_tree(root: str | Path, *, verify: bool = True) -> RetentionInventory:
    """Inventory every entry below ``root`` without changing anything on disk.

    Symbolic-linked directories are recorded as links and are not descended.
    With ``verify`` False, file hashes and index verification are skipped to keep
    the scan cheap, and the index is reported as ``not-verified``.

    Args:
        root: Directory to inventory. It is resolved before the scan.
        verify: Whether to hash regular files and re-verify file indexes.

    Returns:
        Inventory of the root and every entry below it.

    Raises:
        NotADirectoryError: ``root`` is not a directory.
    """
    base = Path(root).resolve()
    if not base.is_dir():
        raise NotADirectoryError(str(base))
    entries = [_describe(base, ".", base, verify=verify)]
    for current, dirnames, filenames in os.walk(base, followlinks=False):
        current_path = Path(current)
        for name in (*dirnames, *filenames):
            child = current_path / name
            relative = child.relative_to(base).as_posix()
            entries.append(_describe(child, relative, base, verify=verify))
    entries.sort(key=lambda entry: entry.path)
    return RetentionInventory(root=str(base), entries=tuple(entries))
