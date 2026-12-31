"""Bounded, local workspace editing and read-only snapshot queries."""

from __future__ import annotations

import ast
import csv
import difflib
import hashlib
import io
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, cast

from artifacts.atomic import exclusive_file_lock, write_json_atomic, write_text_atomic
from artifacts.invariants import InvariantViolationError

from .disk_browser import _is_private_path, _safe_notes_path

_MAX_BYTES = 8 * 1024 * 1024
_MAX_ROWS = 100_000
_MAX_NOTE = 256 * 1024


def _digest(raw: bytes) -> str:
    """Hash the exact stored bytes for revision comparisons.

    Args:
        raw: Original file or encoded note contents.

    Returns:
        Hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(raw).hexdigest()


def _identifier(value: str) -> str:
    """Validate the hexadecimal identifier used for editor revisions.

    Args:
        value: Candidate revision identifier.

    Returns:
        The validated identifier.
    """
    if not re.fullmatch(r"[a-f0-9]{32}", value):
        raise ValueError("invalid workspace revision")
    return value


def account_notes_prefix(account: str) -> str:
    """Return the private draft area for an account.

    Args:
        account: Workspace account identifier.

    Returns:
        Workspace-relative path derived from the account digest.
    """
    return "logs/studio/notes/accounts/" + _digest(account.encode())


def authorize_note(relative: str, account: str) -> None:
    """Reject access to another account's private draft area.

    Args:
        relative: Workspace-relative note path.
        account: Account requesting the note.
    """
    path = Path(relative)
    if path.is_relative_to("logs/studio/notes/accounts") and not path.is_relative_to(
        account_notes_prefix(account)
    ):
        raise ValueError("note belongs to another workspace")


class WorkspaceDraftConflict(ValueError):
    """A draft was changed by another workspace window."""


class WorkspaceDrafts:
    """Persist private editor and notebook drafts with revision checks."""

    def __init__(self, root: Path):
        """Bind private draft storage to the workspace root.

        Args:
            root: Workspace containing the Studio draft directory.
        """
        self.root = root.resolve()

    def _path(self, account: str, kind: str) -> Path:
        """Resolve an account's editor or notebook draft without following links.

        Args:
            account: Workspace account identifier.
            kind: Draft type, either ``editor`` or ``notebook``.

        Returns:
            Private JSON path for the requested draft.
        """
        if not account or kind not in {"editor", "notebook"}:
            raise ValueError("invalid workspace draft")
        path = (
            self.root / "logs/studio/assistant/drafts" / _digest(account.encode()) / f"{kind}.json"
        )
        for parent in (path, *path.parents):
            if parent == self.root:
                break
            if parent.is_symlink() or (parent.is_file() and parent.stat().st_nlink != 1):
                raise ValueError("aliased workspace draft")
        return path

    def read(self, account: str, kind: str) -> dict[str, Any]:
        """Read a draft without executing or applying its contents.

        Args:
            account: Workspace account that owns the draft.
            kind: Editor or notebook draft type.

        Returns:
            Draft value and revision, or null fields when no draft exists.
        """
        path = self._path(account, kind)
        if not path.exists():
            return {"revision": None, "value": None}
        return cast(dict[str, Any], json.loads(path.read_bytes()))

    def save(self, account: str, kind: str, value: Any, revision: str | None) -> dict[str, Any]:
        """Reject concurrent edits from another window.

        Args:
            account: Workspace account that owns the draft.
            kind: Editor or notebook draft type.
            value: JSON object to store within the draft size limit.
            revision: Revision last read by the caller, or ``None`` for a new draft.

        Returns:
            Saved value and its newly assigned revision.
        """
        if not isinstance(value, dict) or len(json.dumps(value).encode()) > 48 * 1024:
            raise ValueError("workspace draft exceeds limit")
        path = self._path(account, kind)
        with exclusive_file_lock(path.with_suffix(".lock")):
            if self.read(account, kind)["revision"] != revision:
                raise WorkspaceDraftConflict("Workspace draft changed in another window.")
            record = {"revision": uuid.uuid4().hex, "value": value}
            write_json_atomic(path, record, default=None, new_file_mode=0o600)
            return record


class NotesEditor:
    """Preview and apply versioned edits only to untracked Studio notes."""

    def __init__(self, root: Path):
        """Bind note edits and proposal storage to one workspace.

        Args:
            root: Workspace containing editable Studio notes.
        """
        self.root = root.resolve()
        self.store = self.root / "logs/studio/assistant/editor"

    def _path(self, relative: str) -> Path:
        """Resolve a supported editable note within Studio storage.

        Args:
            relative: Workspace-relative note filename.

        Returns:
            Absolute path to the permitted note.
        """
        try:
            path = _safe_notes_path(self.root, relative, workspace=True)
        except InvariantViolationError as exc:
            raise ValueError("protected notes path") from exc
        if path.suffix.lower() not in {
            ".md",
            ".txt",
            ".py",
            ".ts",
            ".tsx",
            ".css",
            ".rs",
            ".json",
            ".yaml",
            ".yml",
        }:
            raise ValueError("unsupported notes format")
        return path

    def read(self, relative: str) -> dict[str, Any]:
        """Read a bounded note and its version.

        Args:
            relative: Workspace-relative note filename.

        Returns:
            Note path, decoded contents and SHA-256 digest.
        """
        path = self._path(relative)
        if not path.is_file() or path.stat().st_size > _MAX_NOTE:
            raise ValueError("note unavailable or too large")
        raw = path.read_bytes()
        if len(raw) > _MAX_NOTE:
            raise ValueError("note too large")
        return {"path": relative, "content": raw.decode(), "sha256": _digest(raw)}

    def preview(
        self, relative: str, expected: str, content: str, *, actor: str = ""
    ) -> dict[str, Any]:
        """Save a proposed change without modifying its source.

        Args:
            relative: Workspace-relative note filename.
            expected: Digest of the version the caller inspected.
            content: Proposed replacement text within the note size limit.
            actor: Workspace account that owns the proposal.

        Returns:
            Proposal ID, unified diff, changed hunks and syntax diagnostics.
        """
        old = self.read(relative)
        if old["sha256"] != expected or len(content.encode()) > _MAX_NOTE:
            raise ValueError("note changed or proposed content too large")
        identity = uuid.uuid4().hex
        diff = "".join(
            difflib.unified_diff(
                old["content"].splitlines(keepends=True),
                content.splitlines(keepends=True),
                fromfile=relative,
                tofile=relative,
            )
        )
        record = {
            "id": identity,
            "path": relative,
            "before": old["content"],
            "expected": expected,
            "after": content,
            "actor": actor,
            "expires": time.time() + 600,
        }
        write_json_atomic(self.store / f"{identity}.json", record)
        changes = [
            list(op)
            for op in difflib.SequenceMatcher(
                None, old["content"].splitlines(keepends=True), content.splitlines(keepends=True)
            ).get_opcodes()
            if op[0] != "equal"
        ]
        diagnostics = []
        if Path(relative).suffix.lower() == ".py":
            try:
                ast.parse(content, filename=relative)
            except SyntaxError as exc:
                diagnostics.append({"line": exc.lineno, "message": exc.msg})
        return {
            "id": identity,
            "path": relative,
            "diff": diff,
            "expected": expected,
            "hunks": changes,
            "diagnostics": diagnostics,
        }

    def apply(
        self, identity: str, *, actor: str = "", hunks: list[int] | None = None
    ) -> dict[str, Any]:
        """Apply a saved proposal if the source version still matches.

        Args:
            identity: Proposal ID returned by preview.
            actor: Workspace account that owns the proposal.
            hunks: Changed-hunk indices to apply, or ``None`` to apply all.

        Returns:
            Applied revision ID and digest of the resulting note.
        """
        import json

        identity = _identifier(identity)
        with exclusive_file_lock(self.store / "editor.lock"):
            record = json.loads((self.store / f"{identity}.json").read_bytes())
            if record["actor"] != actor or time.time() > record["expires"]:
                raise ValueError("edit approval expired or belongs to another workspace")
            old = self.read(record["path"])
            if old["sha256"] != record["expected"]:
                raise ValueError("note changed since preview")
            if hunks is not None:
                before = record["before"].splitlines(keepends=True)
                after = record["after"].splitlines(keepends=True)
                ops = difflib.SequenceMatcher(None, before, after).get_opcodes()
                count = sum(tag != "equal" for tag, *_ in ops)
                if not hunks or any(type(i) is not int or i < 0 or i >= count for i in hunks):
                    raise ValueError("invalid selected hunks")
                selected, result, index = set(hunks), [], 0
                for tag, a, b, c, d in ops:
                    result.extend(
                        after[c:d] if tag != "equal" and index in selected else before[a:b]
                    )
                    index += tag != "equal"
                record["after"] = "".join(result)
            revision = uuid.uuid4().hex
            record["applied_sha256"] = _digest(record["after"].encode())
            write_json_atomic(self.store / f"{revision}.json", record)
            write_text_atomic(self._path(record["path"]), record["after"])
            return {"revision": revision, "sha256": record["applied_sha256"]}

    def undo(self, revision: str, *, actor: str = "") -> None:
        """Restore only the edit owned by this revision if still current.

        Args:
            revision: Applied revision ID returned by the editor.
            actor: Workspace account that owns the revision.
        """
        import json

        revision = _identifier(revision)
        with exclusive_file_lock(self.store / "editor.lock"):
            record = json.loads((self.store / f"{revision}.json").read_bytes())
            if record["actor"] != actor or "applied_sha256" not in record:
                raise ValueError("revision does not belong to this workspace")
            old = self.read(record["path"])
            if old["sha256"] != record["applied_sha256"]:
                raise ValueError("note changed since apply")
            write_text_atomic(self._path(record["path"]), record["before"])


class SnapshotExplorer:
    """Read CSV snapshots under data without executing user code or SQL."""

    def __init__(self, root: Path):
        """Bind read-only snapshot queries to the workspace data directory.

        Args:
            root: Workspace containing the data directory.
        """
        self.root = root.resolve()

    def _file(self, relative: str) -> Path:
        """Resolve an eligible CSV snapshot within the workspace data directory.

        Args:
            relative: Workspace-relative CSV filename.

        Returns:
            Absolute path to the bounded snapshot file.
        """
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or not path.is_relative_to("data"):
            raise ValueError("dataset must be inside data")
        target = self.root
        for part in path.parts:
            target /= part
            if target.is_symlink() or _is_private_path(self.root, target):
                raise ValueError("protected dataset")
        if target.suffix.lower() != ".csv" or not target.is_file():
            raise ValueError("CSV snapshot unavailable")
        if target.stat().st_size > _MAX_BYTES or target.stat().st_nlink != 1:
            raise ValueError("dataset too large or aliased")
        return target

    def _bytes(self, relative: str) -> bytes:
        """Read snapshot bytes with the configured file-size bound.

        Args:
            relative: Workspace-relative CSV filename.

        Returns:
            Original CSV bytes used for querying and revision checks.
        """
        with self._file(relative).open("rb") as handle:
            raw = handle.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValueError("dataset too large")
        return raw

    def query(
        self,
        relative: str,
        columns: list[str],
        *,
        limit: int = 100,
        filters: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Project and filter a bounded snapshot using exact string comparisons.

        Args:
            relative: Workspace-relative CSV filename.
            columns: Ordered CSV columns to include in each result row.
            limit: Maximum matching rows, between 1 and 1,000.
            filters: Column names and exact string values required for a match.

        Returns:
            Query parameters, source digest and matching rows. The view is not
            an approved research artifact.
        """
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1000:
            raise ValueError("row limit must be between 1 and 1000")
        if not isinstance(columns, list) or not 1 <= len(columns) <= 64:
            raise ValueError("select between 1 and 64 columns")
        filters = filters or {}
        if not isinstance(filters, dict) or len(filters) > 16:
            raise ValueError("invalid filters")
        raw = self._bytes(relative)
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or any(c not in fields for c in [*columns, *filters]):
            raise ValueError("unknown or duplicate CSV column")
        deadline = time.monotonic() + 2
        rows = []
        for index, row in enumerate(reader):
            if index >= _MAX_ROWS or time.monotonic() > deadline:
                raise ValueError("snapshot query budget exceeded")
            if all(row.get(key) == value for key, value in filters.items()):
                rows.append({col: row.get(col) for col in columns})
                if len(rows) == limit:
                    break
        query = {"path": relative, "columns": columns, "limit": limit, "filters": filters}
        return {
            "query": query,
            "revision": _digest(raw),
            "rows": rows,
            "kind": "snapshot_view",
            "evidence": False,
        }

    def is_stale(self, view: dict[str, Any]) -> bool:
        """Return whether the upstream snapshot changed or disappeared.

        Args:
            view: Query result containing the original path and source digest.

        Returns:
            Whether the stored snapshot no longer matches the view.
        """
        try:
            return bool(_digest(self._bytes(view["query"]["path"])) != view["revision"])
        except (OSError, ValueError, KeyError):
            return True
