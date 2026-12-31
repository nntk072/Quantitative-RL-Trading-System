"""Local notebook documents with explicit, bounded snapshot execution."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, cast

from artifacts.atomic import exclusive_file_lock, write_json_atomic

from .workspace_tools import SnapshotExplorer


def _hash(value: Any) -> str:
    """Hash the canonical JSON notebook document for revision comparisons.

    Args:
        value: JSON-serializable document without non-finite numbers.

    Returns:
        Hexadecimal SHA-256 digest of the canonical encoding.
    """
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class StudioNotebook:
    """Store account-scoped cells and run only explicitly selected queries."""

    def __init__(self, root: Path):
        """Bind notebook storage and snapshot queries to a workspace.

        Args:
            root: Workspace containing the Studio logs and available snapshots.
        """
        self.directory = root.resolve() / "logs/studio/assistant/notebooks"
        self.explorer = SnapshotExplorer(root)

    def _path(self, account: str, name: str) -> Path:
        """Resolve an account-scoped notebook filename.

        Args:
            account: Workspace account used to separate notebook storage.
            name: Notebook identifier of up to 80 letters, digits, underscores or hyphens.

        Returns:
            JSON document path under the account's notebook directory.
        """
        if not account or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", name):
            raise ValueError("invalid notebook")
        return self.directory / hashlib.sha256(account.encode()).hexdigest() / f"{name}.json"

    def read(self, account: str, name: str) -> dict[str, Any]:
        """Read a notebook without executing any cell.

        Args:
            account: Workspace account that owns the notebook.
            name: Notebook identifier.

        Returns:
            Stored document, or an empty notebook with no revision when absent.
        """
        path = self._path(account, name)
        if not path.exists():
            return {"name": name, "cells": [], "revision": None}
        return cast(dict[str, Any], json.loads(path.read_bytes()))

    def save(
        self, account: str, name: str, cells: list[dict[str, Any]], revision: str | None
    ) -> dict[str, Any]:
        """Save validated cells using optimistic concurrency.

        Args:
            account: Workspace account that owns the notebook.
            name: Notebook identifier.
            cells: Ordered cells whose dependencies refer to earlier cell IDs.
            revision: Revision last read by the caller, or ``None`` for a new notebook.

        Returns:
            Saved document including its new revision digest.

        Raises:
            ValueError: Cells exceed the limits, have invalid dependencies, or the
                stored revision has changed.
        """
        if not isinstance(cells, list) or len(cells) > 50 or len(json.dumps(cells)) > 65536:
            raise ValueError("notebook exceeds budget")
        seen: set[str] = set()
        for cell in cells:
            if not isinstance(cell, dict):
                raise ValueError("invalid cell")
            identity = cell.get("id")
            if (
                not isinstance(identity, str)
                or not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", identity)
                or identity in seen
                or cell.get("type") not in {"markdown", "query", "chart"}
                or not isinstance(cell.get("depends", []), list)
                or not all(isinstance(dep, str) for dep in cell.get("depends", []))
                or not set(cell.get("depends", [])) <= seen
            ):
                raise ValueError("invalid cell or dependency")
            seen.add(identity)
        path = self._path(account, name)
        with exclusive_file_lock(path.with_suffix(".lock")):
            current = self.read(account, name)
            if current["revision"] != revision:
                raise ValueError("notebook changed")
            document = {"name": name, "cells": cells}
            document["revision"] = _hash(document)
            write_json_atomic(path, document, default=None, new_file_mode=0o600)
            return document

    def run(self, account: str, name: str, revision: str, cell_id: str) -> dict[str, Any]:
        """Execute a query cell on demand. Charts reference a query result.

        Args:
            account: Workspace account that owns the notebook.
            name: Notebook identifier.
            revision: Saved revision the caller intends to inspect.
            cell_id: Identifier of the selected cell.

        Returns:
            Markdown text or a bounded snapshot query result, tagged with the revision.

        Raises:
            ValueError: The revision changed or the requested cell or dependency is invalid.
        """
        document = self.read(account, name)
        if not revision or document["revision"] != revision:
            raise ValueError("notebook revision changed")
        cell = next((c for c in document["cells"] if c["id"] == cell_id), None)
        if not cell:
            raise ValueError("unknown notebook cell")
        if cell["type"] == "markdown":
            return {"revision": revision, "text": str(cell.get("text", ""))[:8192]}
        if cell["type"] == "chart":
            dependencies = cell.get("depends", [])
            if len(dependencies) != 1:
                raise ValueError("chart requires one query dependency")
            cell = next(c for c in document["cells"] if c["id"] == dependencies[0])
        if cell["type"] != "query":
            raise ValueError("query dependency required")
        query = cell.get("query", {})
        result = self.explorer.query(
            str(query.get("path", "")),
            query.get("columns", []),
            limit=query.get("limit", 100),
            filters=query.get("filters"),
        )
        return {
            "revision": revision,
            "cell_id": cell_id,
            "result": result,
            "kind": "snapshot_view",
            "evidence": False,
        }
