"""Append-only local study drafts. Workspace revisions never grant run admission."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from artifacts.atomic import write_text_atomic
from artifacts.invariants import require

_FIELDS = frozenset(
    {
        "question",
        "prerequisites",
        "scope",
        "factors",
        "cost",
        "seeds",
        "metric",
        "stop_rule",
        "data_permissions",
    }
)


def _digest(value: dict[str, Any]) -> str:
    """Hash a canonical study workspace revision.

    Args:
        value: Input value to parse, hash, or redact.

    Returns:
        Hexadecimal SHA-256 of the study document.
    """
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class StudyWorkspace:
    """Store immutable, content-addressed workspace revisions outside the catalog."""

    def __init__(self, root: Path) -> None:
        """Resolve the private directory for immutable study revisions.

        Args:
            root: Repository root containing the registered artifacts.
        """
        self.directory = root.resolve() / "logs/studio/study-workspace"

    def read(self, revision: str) -> dict[str, Any]:
        """Read a study revision and verify its content digest.

        Args:
            revision: Content digest identifying the immutable revision.

        Returns:
            Verified study revision and its content.
        """
        require(bool(re.fullmatch(r"[a-f0-9]{64}", revision)), "invalid study revision")
        document = json.loads((self.directory / f"{revision}.json").read_text())
        require(_digest(document) == revision, "study revision content changed")
        return {"revision": revision, **document}

    def save(
        self, *, study_id: str, design: dict[str, Any], stage: str, parent: str | None = None
    ) -> dict[str, Any]:
        """Validate and persist a new content-addressed study revision.

        Args:
            study_id: Identifier of the registered study.
            design: Study design fields to save.
            stage: Current stage or progress event.
            parent: Previous immutable study revision, when present.

        Returns:
            New immutable study revision and its identity.
        """
        require(bool(re.fullmatch(r"[a-zA-Z0-9_.-]{1,120}", study_id)), "invalid study ID")
        require(stage in {"draft", "registered", "frozen"}, "invalid workspace stage")
        require(isinstance(design, dict) and set(design) <= _FIELDS, "invalid study design fields")
        if parent:
            previous = self.read(parent)
            require(previous["study_id"] == study_id, "parent belongs to another study")
        else:
            previous = None
        if stage != "draft":
            require(
                all(design.get(key) is not None and design.get(key) != "" for key in _FIELDS),
                "registration requires a complete design",
            )
            require(
                isinstance(design["seeds"], list)
                and bool(design["seeds"])
                and all(type(seed) is int for seed in design["seeds"])
                and len(set(design["seeds"])) == len(design["seeds"]),
                "invalid seeds",
            )
        if stage == "registered":
            require(
                previous is not None
                and previous["stage"] == "draft"
                and previous["design"] == design,
                "register the validated draft revision",
            )
        if stage == "frozen":
            require(
                previous is not None
                and previous["stage"] == "registered"
                and previous["design"] == design,
                "freeze the registered revision",
            )
        document = {
            "schema": 1,
            "study_id": study_id,
            "stage": stage,
            "parent": parent,
            "design": design,
            "admission_granted": False,
        }
        revision = _digest(document)
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / f"{revision}.json"
        if target.exists():
            return self.read(revision)
        write_text_atomic(target, json.dumps(document, sort_keys=True, indent=2))
        return {"revision": revision, **document}

    def list(self) -> list[dict[str, Any]]:
        """List up to 500 verified study workspace revisions.

        Returns:
            Verified study revisions, limited to 500.
        """
        if not self.directory.is_dir():
            return []
        return [self.read(path.stem) for path in sorted(self.directory.glob("*.json"))[:500]]
