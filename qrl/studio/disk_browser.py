"""Safe read-only Linux disk usage summary, workspace browser, and text file previewer."""

from __future__ import annotations

import base64
import hashlib
import os
import shutil
import subprocess
import time
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from typing import Any

from artifacts.invariants import InvariantViolationError, require

_ALLOWED_FS_TYPES = frozenset(
    {"ext4", "ext3", "xfs", "btrfs", "zfs", "lustre", "nfs", "nfs4", "gpfs", "overlay", "tmpfs"}
)
_INTERESTING_MOUNTS = frozenset({"/", "/home", "/scratch", "/tmp", "/work"})
_SECRET_SUBSTRINGS = ("secret", "credential", "token", "passwd", "shadow", "id_rsa", "id_ed25519")
_SECRET_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx", ".jks", ".kdbx"})
_PROTECTED_WRITE_NAMES = frozenset({"uv.lock", "cargo.lock", "pyproject.toml"})
_PROTECTED_TOP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "qrl",
        "tests",
        "docs",
        "config",
        "artifacts",
        "rust",
        ".agents",
        "tools",
        "scripts",
        "deploy",
        "native",
        "training",
        "models",
        "features",
        "simulation",
        "integrations",
        "live",
        "experiments",
        "evaluation",
        "trading",
        "market_data",
        "decisioning",
        "outputs",
        "logs",
        "data",
        "checkpoints",
        ".github",
    }
)
_PRIVATE_PARTS = frozenset(
    {".git", ".ssh", ".aws", ".azure", ".codex", ".venv", ".venv-x86", ".venv-arm"}
)
_MAX_WRITE_BYTES = 2 * 1024 * 1024
_MAX_UPLOAD_BYTES = 25 * 1024 * 1024
_MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024
_DISK_SUMMARY_TTL_SEC = 15.0
_DISK_SUMMARY_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_TEXT_SUFFIXES = frozenset(
    {".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".py", ".ts", ".tsx", ".css", ".log", ".csv"}
)


def _is_secret_path(path: Path) -> bool:
    """Return ``True`` when a path appears to contain credentials, keys, or secrets.

    Args:
        path: Filesystem path to inspect.

    Returns:
        Boolean indicating whether reading/previewing must be refused.
    """
    name = path.name.lower()
    if name == ".env" or name.startswith(".env."):
        return True
    if path.suffix.lower() in _SECRET_SUFFIXES:
        return True
    return any(tok in name for tok in _SECRET_SUBSTRINGS)


def _resolve_root_scope(repo_root: Path, root_scope: str) -> Path:
    """Resolve an allowed read-only browse root from ``workspace`` or ``scratch_root``.

    Args:
        repo_root: Active repository root directory.
        root_scope: Either ``workspace`` or ``scratch_root``.

    Returns:
        Resolved absolute directory path.
    """
    require(root_scope.strip().lower() == "workspace", "only workspace scope is available")
    return repo_root.resolve()


def _is_private_path(base: Path, target: Path) -> bool:
    """Reject paths outside the repository or inside private directories.

    Args:
        base: Repository root used to constrain filesystem access.
        target: Target path, replay index, or take-profit price as applicable.

    Returns:
        Whether the target lies outside the public browser scope.
    """
    try:
        parts = target.relative_to(base).parts
    except ValueError:
        return True
    return any(part.lower() in _PRIVATE_PARTS or _is_secret_path(Path(part)) for part in parts)


def _is_browser_private(base: Path, target: Path) -> bool:
    """Keep Studio state behind its scoped APIs, including private drafts.

    Args:
        base: Repository root used to constrain filesystem access.
        target: Target path, replay index, or take-profit price as applicable.

    Returns:
        Whether the target is reserved for scoped Studio APIs.
    """
    notes = base / "logs/studio/notes"
    return _is_private_path(base, target) or (
        target.is_relative_to(base / "logs/studio") and not target.is_relative_to(notes)
    )


def _browser_target(base: Path, relative: str) -> Path:
    """Resolve a generic browser request without following aliases into state.

    Args:
        base: Repository root used to constrain filesystem access.
        relative: Path relative to the permitted workspace root.

    Returns:
        Resolved public browser path.
    """
    path = Path(relative)
    require(not path.is_absolute() and ".." not in path.parts, "invalid browser path")
    target = base
    for part in path.parts:
        target /= part
        require(not target.is_symlink(), "aliased browser path")
        if target.is_file():
            require(target.stat().st_nlink == 1, "hardlinked browser file")
    require(not _is_browser_private(base, target), "refusing to access private Studio state")
    return target


def _classify_file_kind(path: Path) -> str:
    """Classify a file extension into a Studio-friendly category tag.

    Args:
        path: Target file path.

    Returns:
        Kind tag string (``csv_bars``, ``checkpoint``, ``duckdb``, ``text``, or ``other``).
    """
    sfx = path.suffix.lower()
    if sfx == ".csv":
        return "csv_bars"
    if sfx in {".zip", ".pt", ".pth", ".onnx", ".safetensors"}:
        return "checkpoint"
    if sfx == ".duckdb":
        return "duckdb"
    if sfx in _TEXT_SUFFIXES:
        return "text"
    return "other"


def _bounded_dir_size(path: Path, max_files: int = 400) -> tuple[int, int, bool]:
    """Sum file sizes inside ``path`` up to ``max_files`` to keep API responses fast.

    Args:
        path: Directory to measure.
        max_files: Maximum number of regular files scanned.

    Returns:
        Tuple of ``(total_bytes, file_count, truncated)``.
    """
    total = 0
    count = 0
    truncated = False
    if not path.is_dir():
        return 0, 0, False
    visited = 0
    for parent, directories, files in os.walk(path, followlinks=False):
        visited += len(directories) + len(files)
        if visited > max_files:
            truncated = True
            break
        for name in files:
            item = Path(parent) / name
            try:
                if item.is_file() and not item.is_symlink():
                    total += item.stat().st_size
                    count += 1
            except OSError:
                continue
    return total, count, truncated


def get_linux_disk_summary(repo_root: Path) -> dict[str, Any]:
    """Collect Linux mount disk usage and top-level workspace folder breakdown.

    Args:
        repo_root: Resolved repository root directory.

    Returns:
        Dictionary with ``mounts``, ``workspace_folders``, and ``workspace_root``.
    """
    ws = repo_root.resolve()
    cache_key = str(ws)
    now = time.monotonic()
    cached = _DISK_SUMMARY_CACHE.get(cache_key)
    if cached is not None and (now - cached[0]) < _DISK_SUMMARY_TTL_SEC:
        return cached[1]

    mounts: list[dict[str, Any]] = []
    seen_targets: set[str] = set()
    proc_mounts = Path("/proc/mounts")
    candidate_paths: list[tuple[str, str]] = []
    if proc_mounts.is_file():
        try:
            for line in proc_mounts.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) < 3:
                    continue
                target, fstype = parts[1], parts[2]
                if fstype not in _ALLOWED_FS_TYPES:
                    continue
                if (
                    target in _INTERESTING_MOUNTS or target.startswith("/scratch")
                ) and target not in seen_targets:
                    seen_targets.add(target)
                    candidate_paths.append((target, fstype))
        except OSError:
            pass

    if not candidate_paths:
        candidate_paths.append((str(repo_root.resolve()), "local"))

    seen_usage: set[tuple[int, int]] = set()
    for target, fstype in candidate_paths:
        try:
            usage = shutil.disk_usage(target)
            key = (usage.total, usage.used)
            if key in seen_usage and target != "/":
                continue
            seen_usage.add(key)
            gib = 1024**3
            total_gb = round(usage.total / gib, 2)
            used_gb = round(usage.used / gib, 2)
            free_gb = round(usage.free / gib, 2)
            used_pct = round((usage.used / usage.total * 100.0) if usage.total else 0.0, 1)
            mounts.append(
                {
                    "mount": target,
                    "fstype": fstype,
                    "total_gb": total_gb,
                    "used_gb": used_gb,
                    "free_gb": free_gb,
                    "used_pct": used_pct,
                }
            )
        except OSError:
            continue

    ws = repo_root.resolve()
    folders: list[dict[str, Any]] = []
    for name in ("data", "logs", "qrl", "docs", "tests"):
        sub = ws / name
        if sub.is_symlink() or not sub.is_dir():
            continue
        size_b, file_cnt, truncated = _bounded_dir_size(sub)
        folders.append(
            {
                "name": name,
                "size_mb": round(size_b / (1024**2), 2),
                "file_count": file_cnt,
                "truncated": truncated,
            }
        )

    result = {
        "workspace_root": str(ws),
        "mounts": mounts,
        "workspace_folders": folders,
    }
    _DISK_SUMMARY_CACHE[cache_key] = (now, result)
    return result


def list_disk_directory(
    repo_root: Path,
    rel_path: str = "",
    *,
    root_scope: str = "workspace",
) -> dict[str, Any]:
    """List files and folders inside an allowed read-only Linux directory scope.

    Args:
        repo_root: Active repository root directory.
        rel_path: Relative path beneath the chosen root scope.
        root_scope: ``workspace`` or ``scratch_root``.

    Returns:
        Dictionary with ``scope``, ``current_path``, ``parent_path``, and ``entries``.

    Raises:
        InvariantViolationError: If the target path escapes the allowed root or does not exist.
    """
    base = _resolve_root_scope(repo_root, root_scope)
    clean_rel = rel_path.strip()
    require(not Path(clean_rel).is_absolute(), "absolute paths are not allowed")
    target = _browser_target(base, clean_rel)
    require(target.is_relative_to(base), "disk path escapes allowed root scope")
    require(not _is_private_path(base, target), "refusing to list private path")
    require(target.is_dir(), "requested path is not a directory")

    entries: list[dict[str, Any]] = []
    try:
        children = list(islice(target.iterdir(), 1000))
    except OSError as exc:
        raise InvariantViolationError(f"cannot read directory: {exc}") from exc

    for child in sorted(children, key=lambda p: (not p.is_dir(), p.name.lower()))[:200]:
        try:
            st = child.stat()
            is_dir = child.is_dir()
            resolved = child.resolve()
            if (
                child.is_symlink()
                or not resolved.is_relative_to(base)
                or _is_browser_private(base, resolved)
                or (not is_dir and st.st_nlink != 1)
            ):
                continue
            secret = _is_secret_path(child)
            rel = resolved.relative_to(base).as_posix()
            entries.append(
                {
                    "name": child.name,
                    "rel_path": rel,
                    "is_dir": is_dir,
                    "size_bytes": 0 if is_dir else int(st.st_size),
                    "modified_utc": datetime.fromtimestamp(st.st_mtime, tz=UTC).strftime(
                        "%Y-%m-%d %H:%M"
                    ),
                    "kind": "folder" if is_dir else _classify_file_kind(child),
                    "is_secret": secret,
                }
            )
        except (OSError, ValueError):
            continue

    curr_rel = "" if target == base else target.relative_to(base).as_posix()
    parent_rel = (
        ""
        if target == base
        else ("" if target.parent == base else target.parent.relative_to(base).as_posix())
    )
    return {
        "scope": "scratch_root" if root_scope.strip().lower() == "scratch_root" else "workspace",
        "root_path": str(base),
        "current_path": curr_rel,
        "parent_path": parent_rel,
        "entries": entries,
    }


def preview_disk_file(
    repo_root: Path,
    rel_path: str,
    *,
    root_scope: str = "workspace",
    max_bytes: int = 32768,
) -> dict[str, Any]:
    """Return a bounded read-only UTF-8 text preview of a non-secret file.

    Args:
        repo_root: Active repository root directory.
        rel_path: Relative file path beneath the root scope.
        root_scope: ``workspace`` or ``scratch_root``.
        max_bytes: Maximum number of bytes read from the file.

    Returns:
        Dictionary with ``rel_path``, ``size_bytes``, ``truncated``, and ``content``.

    Raises:
        InvariantViolationError: If the path escapes root, is missing, or is a secret file.
    """
    base = _resolve_root_scope(repo_root, root_scope)
    clean_rel = rel_path.strip()
    require(bool(clean_rel), "rel_path must be non-empty")
    require(not Path(clean_rel).is_absolute(), "absolute paths are not allowed")
    target = _browser_target(base, clean_rel)
    require(target.is_relative_to(base), "preview path escapes allowed root scope")
    require(target.is_file(), "target path is not a regular file")
    require(not _is_private_path(base, target), "refusing to preview secret or credential file")

    size = int(target.stat().st_size)
    limit = max(256, min(int(max_bytes), 131072))
    with target.open("rb") as fh:
        raw = fh.read(limit)
    content = raw.decode("utf-8", errors="replace")
    return {
        "rel_path": target.relative_to(base).as_posix(),
        "size_bytes": size,
        "truncated": size > limit,
        "content": content,
    }


_NOTES_ROOT = Path("logs/studio/notes")


def _safe_notes_path(
    base: Path, relative: str, *, tree: bool = False, workspace: bool = False
) -> Path:
    """Resolve a mutation inside Studio notes without following filesystem aliases.

    Args:
        base: Repository root used to constrain filesystem access.
        relative: Path relative to the permitted workspace root.
        tree: Notes subtree in which the mutation is permitted.
        workspace: Account workspace that owns the private draft.

    Returns:
        Resolved path inside the permitted notes subtree.
    """
    path = Path(relative)
    require(not path.is_absolute() and ".." not in path.parts, "invalid notes path")
    require(path.is_relative_to(_NOTES_ROOT), "only Studio notes may be modified")
    require(
        workspace or not path.is_relative_to(_NOTES_ROOT / "accounts"),
        "private notes require workspace approval",
    )
    target = base / path
    current = base
    for part in path.parts:
        current = current / part
        require(not current.is_symlink(), "symlink paths are protected")
        if current.exists() and current.is_file():
            require(current.stat().st_nlink == 1, "hardlinked files are protected")
    require(not _is_private_path(base, target), "private paths are protected")
    require(target.name.lower() not in _PROTECTED_WRITE_NAMES, "protected filename")
    if (base / ".git").exists():
        try:
            tracked = subprocess.run(
                ["git", "ls-files", "--cached", "--", f":(literal){path.as_posix()}"],
                cwd=base,
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            ).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            raise InvariantViolationError("tracked notes status is unverified") from exc
        require(not tracked, "tracked files are protected")
    if tree and target.is_dir():
        count = 0
        for parent, directories, files in os.walk(target, followlinks=False):
            for name in (*directories, *files):
                count += 1
                child = Path(parent) / name
                require(
                    count <= 5000 and not child.is_symlink() and not _is_private_path(base, child),
                    "protected directory contents",
                )
                if child.is_file():
                    require(child.stat().st_nlink == 1, "hardlinked files are protected")
    return target


def _is_protected_write_path(repo_root: Path, target: Path) -> bool:
    """Return whether a resolved path is outside the dedicated notes area.

    Args:
        repo_root: Root of the repository containing the protected files.
        target: Target path, replay index, or take-profit price as applicable.

    Returns:
        Whether the target is outside the writable notes area.
    """
    try:
        _safe_notes_path(repo_root.resolve(), target.relative_to(repo_root.resolve()).as_posix())
    except (ValueError, OSError, InvariantViolationError):
        return True
    return False


def create_workspace_folder(repo_root: Path, rel_path: str) -> dict[str, Any]:
    """Create a directory safely inside ``repo_root``.

    Args:
        repo_root: Active repository root directory.
        rel_path: Relative folder path to create.

    Returns:
        Dictionary with the normalized ``rel_path`` and ``created`` flag.

    Raises:
        InvariantViolationError: If the path escapes root or targets protected/secret locations.
    """
    base = repo_root.resolve()
    clean_rel = rel_path.strip()
    require(bool(clean_rel), "folder path must be non-empty")
    require(not Path(clean_rel).is_absolute(), "absolute paths are not allowed")
    target = _safe_notes_path(base, clean_rel)
    require(target.is_relative_to(base), "folder path escapes repository root")
    require(target != base, "workspace root is protected")
    require(not _is_protected_write_path(base, target), "refusing to create protected folder")
    target.mkdir(parents=True, exist_ok=True)
    return {"rel_path": target.relative_to(base).as_posix(), "created": True}


def write_workspace_file(repo_root: Path, rel_path: str, content: str) -> dict[str, Any]:
    """Create or overwrite a UTF-8 text/code/config file safely inside ``repo_root``.

    Args:
        repo_root: Active repository root directory.
        rel_path: Relative file path inside ``repo_root``.
        content: UTF-8 text content (maximum 2 MB).

    Returns:
        Dictionary with ``rel_path``, ``size_bytes``, and ``sha256``.

    Raises:
        InvariantViolationError: If the path escapes root, is protected/secret, or exceeds limit.
    """
    base = repo_root.resolve()
    clean_rel = rel_path.strip()
    require(bool(clean_rel), "file path must be non-empty")
    require(not Path(clean_rel).is_absolute(), "absolute paths are not allowed")
    raw = content.encode("utf-8")
    require(len(raw) <= _MAX_WRITE_BYTES, "file content exceeds 2 MB editor limit")
    target = _safe_notes_path(base, clean_rel)
    require(target.is_relative_to(base), "file path escapes repository root")
    require(not _is_protected_write_path(base, target), "refusing to write protected/secret file")
    require(not target.is_dir(), "target path is a directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    return {
        "rel_path": target.relative_to(base).as_posix(),
        "size_bytes": len(raw),
        "sha256": digest,
    }


def upload_workspace_file(
    repo_root: Path,
    dest_dir: str,
    filename: str,
    content_base64: str,
) -> dict[str, Any]:
    """Upload a base64-encoded file from the browser into ``repo_root``.

    Args:
        repo_root: Active repository root directory.
        dest_dir: Relative destination directory inside ``repo_root`` (empty string = root).
        filename: Original client filename (sanitized strictly to basename).
        content_base64: Base64-encoded raw file bytes (maximum 25 MB decoded).

    Returns:
        Dictionary with ``rel_path``, ``size_bytes``, and ``sha256``.

    Raises:
        InvariantViolationError: If filename/path is invalid, protected, secret, or oversized.
    """
    base = repo_root.resolve()
    safe_name = Path(filename.strip().replace("\\", "/")).name
    require(bool(safe_name) and safe_name not in {".", ".."}, "invalid upload filename")
    clean_dir = dest_dir.strip()
    require(not Path(clean_dir).is_absolute(), "absolute paths are not allowed")
    folder = base / clean_dir if clean_dir else base
    target = _safe_notes_path(base, (folder / safe_name).relative_to(base).as_posix())
    require(target.is_relative_to(base), "upload target escapes repository root")
    require(not _is_protected_write_path(base, target), "refusing to upload protected/secret file")
    require(
        len(content_base64) <= ((_MAX_UPLOAD_BYTES + 2) // 3) * 4,
        "uploaded file exceeds 25 MB limit",
    )
    try:
        raw = base64.b64decode(content_base64.strip(), validate=True)
    except ValueError as exc:
        raise InvariantViolationError("invalid base64 upload payload") from exc
    require(len(raw) <= _MAX_UPLOAD_BYTES, "uploaded file exceeds 25 MB limit")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    return {
        "rel_path": target.relative_to(base).as_posix(),
        "size_bytes": len(raw),
        "sha256": digest,
    }


def read_workspace_download(
    repo_root: Path,
    rel_path: str,
    *,
    root_scope: str = "workspace",
) -> tuple[str, bytes]:
    """Read a non-secret file for safe browser download (maximum 50 MB).

    Args:
        repo_root: Active repository root directory.
        rel_path: Relative file path beneath the chosen root scope.
        root_scope: ``workspace`` or ``scratch_root``.

    Returns:
        Tuple of ``(filename, raw_bytes)``.

    Raises:
        InvariantViolationError: If the path escapes root, is missing, is secret, or exceeds limit.
    """
    base = _resolve_root_scope(repo_root, root_scope)
    clean_rel = rel_path.strip()
    require(bool(clean_rel), "rel_path must be non-empty")
    require(not Path(clean_rel).is_absolute(), "absolute paths are not allowed")
    target = _browser_target(base, clean_rel)
    require(target.is_relative_to(base), "download path escapes allowed root scope")
    require(target.is_file(), "target path is not a regular file")
    require(not _is_private_path(base, target), "refusing to download secret or credential file")
    size = int(target.stat().st_size)
    require(size <= _MAX_DOWNLOAD_BYTES, "file exceeds 50 MB browser download limit")
    return target.name, target.read_bytes()


def _is_protected_delete_path(repo_root: Path, target: Path) -> bool:
    """Allow deletion only below the dedicated notes root.

    Args:
        repo_root: Root of the repository containing the protected files.
        target: Target path, replay index, or take-profit price as applicable.

    Returns:
        Whether deletion is forbidden for the target.
    """
    base = repo_root.resolve()
    try:
        relative = target.relative_to(base).as_posix()
        safe = _safe_notes_path(base, relative, tree=True)
    except (ValueError, OSError, InvariantViolationError):
        return True
    return safe == base / _NOTES_ROOT


def _contains_private_entries(base: Path, target: Path) -> bool:
    """Check whether a directory contains protected browser entries.

    Args:
        base: Repository root used to constrain filesystem access.
        target: Target path, replay index, or take-profit price as applicable.

    Returns:
        Whether the directory contains protected entries.
    """
    if not target.is_dir():
        return False
    count = 0
    for parent, directories, files in os.walk(target, followlinks=False):
        for name in (*directories, *files):
            count += 1
            child = Path(parent) / name
            if count > 5000 or child.is_symlink() or _is_private_path(base, child):
                return True
    return False


def delete_workspace_paths(repo_root: Path, rel_paths: list[str]) -> dict[str, Any]:
    """Delete one or more files/folders safely inside ``repo_root``.

    Args:
        repo_root: Active repository root directory.
        rel_paths: Non-empty list of relative file or directory paths to delete.

    Returns:
        Dictionary containing ``deleted``, ``deleted_count``, and per-item ``errors``.

    Raises:
        InvariantViolationError: If ``rel_paths`` is empty or no item could be deleted.
    """
    base = repo_root.resolve()
    require(bool(rel_paths), "at least one path is required for deletion")
    deleted: list[str] = []
    errors: list[dict[str, str]] = []
    for raw in rel_paths:
        clean_rel = str(raw).strip()
        if not clean_rel:
            errors.append({"path": str(raw), "error": "empty path"})
            continue
        if Path(clean_rel).is_absolute():
            errors.append({"path": "", "error": "absolute paths are not allowed"})
            continue
        try:
            target = _safe_notes_path(base, clean_rel, tree=True)
        except (ValueError, OSError, InvariantViolationError) as exc:
            errors.append({"path": clean_rel, "error": str(exc)})
            continue
        if target == base / _NOTES_ROOT:
            errors.append({"path": clean_rel, "error": "notes root is protected"})
            continue
        if not target.is_relative_to(base):
            errors.append({"path": clean_rel, "error": "path escapes repository root"})
            continue
        if _is_protected_delete_path(base, target):
            errors.append({"path": clean_rel, "error": "refusing to delete protected path"})
            continue
        if _contains_private_entries(base, target):
            errors.append({"path": clean_rel, "error": "directory contains protected entries"})
            continue
        if not target.exists() and not target.is_symlink():
            errors.append({"path": clean_rel, "error": "path does not exist"})
            continue
        try:
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink()
            deleted.append(target.relative_to(base).as_posix())
        except OSError as exc:
            errors.append({"path": clean_rel, "error": str(exc)})
    _DISK_SUMMARY_CACHE.clear()
    if not deleted and errors:
        raise InvariantViolationError(f"delete failed: {errors[0]['error']}")
    return {"deleted": deleted, "deleted_count": len(deleted), "errors": errors}


def rename_workspace_path(repo_root: Path, rel_path: str, new_name: str) -> dict[str, Any]:
    """Rename a file or folder inside its current parent directory in ``repo_root``.

    Args:
        repo_root: Active repository root directory.
        rel_path: Existing relative file or directory path.
        new_name: New basename (must not contain path separators or ``..``).

    Returns:
        Dictionary with ``old_path`` and ``new_path``.

    Raises:
        InvariantViolationError: If source/destination is invalid, protected, or already exists.
    """
    base = repo_root.resolve()
    clean_rel = rel_path.strip()
    clean_name = new_name.strip()
    require(bool(clean_rel), "source path must be non-empty")
    require(
        bool(clean_name)
        and clean_name not in {".", ".."}
        and "/" not in clean_name
        and "\\" not in clean_name,
        "new_name must be a valid single filename",
    )
    src = _safe_notes_path(base, clean_rel, tree=True)
    require(src != base / _NOTES_ROOT, "notes root is protected")
    require(src.is_relative_to(base), "source path escapes repository root")
    require(src.exists(), "source path does not exist")
    require(not _is_protected_delete_path(base, src), "refusing to rename protected path")
    dst = _safe_notes_path(base, (src.parent / clean_name).relative_to(base).as_posix())
    require(dst.is_relative_to(base), "destination path escapes repository root")
    require(not _is_protected_delete_path(base, dst), "refusing to rename to protected path")
    require(not dst.exists(), "destination already exists")
    src.rename(dst)
    _DISK_SUMMARY_CACHE.clear()
    return {
        "old_path": src.relative_to(base).as_posix(),
        "new_path": dst.relative_to(base).as_posix(),
    }
