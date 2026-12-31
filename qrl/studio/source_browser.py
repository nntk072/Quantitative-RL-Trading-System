"""Read-only source references for the Studio workspace editor."""

from __future__ import annotations

import ast
import hashlib
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .disk_browser import _is_private_path
from .workspace_tools import NotesEditor, account_notes_prefix

_ROOTS = (
    "qrl",
    "features",
    "training",
    "live",
    "decisioning",
    "market_data",
    "learning",
    "models",
    "simulation",
    "trading",
    "evaluation",
    "experiments",
    "artifacts",
    "configuration",
    "integrations",
    "tests",
    "native",
)
_SUFFIXES = frozenset({".py", ".ts", ".tsx", ".css", ".rs"})
_SKIP = frozenset(
    {
        "node_modules",
        "__pycache__",
        "dist",
        "build",
        "target",
        "data",
        "outputs",
        "checkpoints",
        ".git",
    }
)
_LIMIT = 256 * 1024


class SourceBrowser:
    """Expose bounded source text for inspection and separate note drafts."""

    def __init__(self, root: Path):
        """Bind source browsing and draft operations to one workspace.

        Args:
            root: Workspace containing the supported source packages.
        """
        self.root = root.resolve()

    @staticmethod
    def _supported(path: Path) -> bool:
        """Check the lexical package boundary before resolving a source path.

        Args:
            path: Workspace-relative path to check.

        Returns:
            Whether the path belongs to an allowed package and avoids excluded parts.
        """
        return (
            not path.is_absolute()
            and all(part not in _SKIP and not part.startswith(".") for part in path.parts)
            and any(path.is_relative_to(Path(base)) for base in _ROOTS)
        )

    def _directory(self, relative: str) -> Path:
        """Resolve an existing source directory without following links.

        Args:
            relative: Workspace-relative directory name.

        Returns:
            Absolute path to the supported directory.
        """
        path = Path(relative)
        if ".." in path.parts or not self._supported(path):
            raise ValueError("directory outside supported packages")
        target = self.root
        for part in path.parts:
            target /= part
            if target.is_symlink() or _is_private_path(self.root, target):
                raise ValueError("protected source directory")
        if not target.is_dir():
            raise ValueError("source directory unavailable")
        return target

    def directory(self, relative: str = "") -> dict[str, Any]:
        """List one level of supported source packages.

        Args:
            relative: Package directory, or an empty string for the package roots.

        Returns:
            Directory and parent identifiers, child directories and source metadata.
        """
        if not relative:
            directories = []
            for base in _ROOTS:
                try:
                    self._directory(base)
                except ValueError:
                    continue
                directories.append(base)
            return {"directory": "", "parent": None, "directories": directories, "sources": []}
        target = self._directory(relative)
        directories, sources = [], []
        for child in sorted(target.iterdir(), key=lambda p: p.name.casefold()):
            if child.name.startswith(".") or child.name == "__pycache__":
                continue
            path = child.relative_to(self.root).as_posix()
            try:
                if child.is_dir():
                    self._directory(path)
                    directories.append(path)
                elif child.suffix in _SUFFIXES:
                    file = self._path(path)
                    sources.append(
                        {
                            "kind": "file",
                            "id": path,
                            "size_bytes": file.stat().st_size,
                            "scope": "read-only source",
                        }
                    )
            except (OSError, ValueError):
                continue
            if len(directories) + len(sources) >= 500:
                break
        parent = "" if relative in _ROOTS else Path(relative).parent.as_posix()
        return {
            "directory": relative,
            "parent": parent,
            "directories": directories,
            "sources": sources,
        }

    def _path(self, relative: str) -> Path:
        """Resolve a supported source file within the size and link limits.

        Args:
            relative: Workspace-relative source filename.

        Returns:
            Absolute path to the source file.
        """
        path = Path(relative)
        if ".." in path.parts or path.suffix not in _SUFFIXES or not self._supported(path):
            raise ValueError("invalid source reference")
        target = self.root
        for part in path.parts:
            target /= part
            if target.is_symlink() or _is_private_path(self.root, target):
                raise ValueError("protected source")
        if not target.is_file() or target.stat().st_nlink != 1 or target.stat().st_size > _LIMIT:
            raise ValueError("source unavailable")
        return target

    def read(self, relative: str) -> dict[str, Any]:
        """Read a source file and its static symbols without executing it.

        Args:
            relative: Workspace-relative source filename.

        Returns:
            Text, content digest, Python symbols and syntax diagnostics for the file.
        """
        raw = self._path(relative).read_bytes()
        if len(raw) > _LIMIT:
            raise ValueError("source exceeds limit")
        content = raw.decode()
        try:
            if Path(relative).suffix != ".py":
                return {
                    "path": relative,
                    "content": content,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "symbols": [],
                    "diagnostics": [],
                    "read_only": True,
                }
            tree = ast.parse(content)
            symbols = sorted(
                [
                    {"name": n.name, "line": n.lineno}
                    for n in ast.walk(tree)
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                ],
                key=lambda symbol: (symbol["line"], symbol["name"]),
            )
            diagnostics = []
        except SyntaxError as exc:
            symbols = []
            diagnostics = [{"line": exc.lineno, "message": exc.msg}]
        return {
            "path": relative,
            "content": content,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "symbols": symbols,
            "diagnostics": diagnostics,
            "read_only": True,
        }

    def _files(self) -> Iterator[tuple[str, Path]]:
        """Walk supported source packages within the directory and file limits.

        Yields:
            Workspace-relative name and absolute path for each eligible file.
        """
        visited = 0
        for base in _ROOTS:
            root = self.root / base
            if not root.is_dir() or root.is_symlink():
                continue
            for parent, dirs, files in os.walk(root, followlinks=False):
                visited += len(dirs) + len(files)
                if visited > 5000:
                    return
                dirs[:] = sorted(
                    d
                    for d in dirs
                    if d not in _SKIP
                    and not d.startswith(".")
                    and not (Path(parent) / d).is_symlink()
                )
                for name in sorted(files):
                    path = (Path(parent) / name).relative_to(self.root).as_posix()
                    if Path(name).suffix not in _SUFFIXES:
                        continue
                    try:
                        file = self._path(path)
                    except (ValueError, OSError):
                        continue
                    yield path, file

    def search(self, query: str = "") -> list[dict[str, Any]]:
        """Find files by path or Python symbols with a bounded source scan.

        Args:
            query: Path fragment or ``symbol:`` followed by a Python symbol fragment.

        Returns:
            Up to 100 file references with content digests and any matching symbols.
        """
        symbol_query = query[7:].strip().casefold() if query.startswith("symbol:") else None
        if symbol_query == "":
            return []
        rows = []
        inspected = 0
        for path, file in self._files():
            if symbol_query is not None:
                if Path(path).suffix != ".py":
                    continue
                if inspected >= 1000:
                    break
                inspected += 1
                try:
                    source = self.read(path)
                except (OSError, UnicodeError, ValueError):
                    continue
                matches = [
                    symbol
                    for symbol in source["symbols"]
                    if symbol_query in symbol["name"].casefold()
                ]
                if not matches:
                    continue
                rows.append(
                    {
                        "kind": "file",
                        "id": path,
                        "sha256": source["sha256"],
                        "size_bytes": file.stat().st_size,
                        "scope": "read-only source",
                        "matches": matches[:100],
                    }
                )
            elif query.casefold() in path.casefold():
                try:
                    rows.append(
                        {
                            "kind": "file",
                            "id": path,
                            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                            "size_bytes": file.stat().st_size,
                            "scope": "read-only source",
                        }
                    )
                except OSError:
                    continue
            if len(rows) >= 100:
                break
        return rows

    def draft(self, relative: str, expected: str, account: str) -> dict[str, Any]:
        """Copy verified source into an editable, untracked Studio note.

        Args:
            relative: Workspace-relative source filename.
            expected: Source digest shown when the file was inspected.
            account: Workspace account that owns the new draft.

        Returns:
            New draft contents and metadata, including the original source path.
        """
        import uuid

        from artifacts.atomic import write_text_atomic

        from .source_edits import SourceEdits

        source = self.read(relative)
        if source["sha256"] != expected:
            raise ValueError("source changed")
        target = (
            f"{account_notes_prefix(account)}/{Path(relative).stem}-"
            f"{uuid.uuid4().hex[:8]}{Path(relative).suffix}"
        )
        editor = NotesEditor(self.root)
        path = editor._path(target)
        write_text_atomic(path, source["content"])
        SourceEdits(self.root).link(target, relative, source["sha256"], account)
        return {**editor.read(target), "source_path": relative}
