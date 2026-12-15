"""Distinguish intended analyzer scope from inventory reported by the analyzer."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from tools.quality.coverage_report import PRODUCT_PACKAGES
from tools.quality.local_checks.run_evidence import ROOT

PYTHON_SCANS = {"ruff", "mypy", "bandit", "semgrep", "vulture", "radon", "xenon"}


def _report_path(name: str, root: Path) -> str:
    """Normalize a report path without inventing a repository location."""
    path = Path(name)
    if path.is_absolute() and path.is_relative_to(root):
        path = path.relative_to(root)
    return path.as_posix()


def _radon_has_complexity_blocks(name: str, root: Path) -> bool:
    """Return whether a valid Python module contains a function or class Radon can score."""
    try:
        tree = ast.parse((root / name).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeError):
        return True
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for node in ast.walk(tree)
    )


def analyzer_scope(
    tool: str, files: list[str], raw: Any = None, *, root: Path = ROOT
) -> dict[str, Any]:
    """Report exact scope only when native evidence identifies the assessed inventory.

    Args:
        tool: Analyzer name, such as ``bandit``, ``semgrep``, ``radon``, ``shellcheck``,
            ``hadolint``, ``sqlfluff``, ``actionlint``, ``osv-scanner``, or ``pip-audit``.
            It selects the file types the analyzer is expected to cover.
        files: Repository file paths considered for the inventory.
        raw: Parsed native analyzer report. It is read only for the Python scanners (bandit,
            semgrep, radon) to determine which files were actually assessed. ``None`` leaves
            the assessed set unknown.
        root: Repository root used to normalize report paths.

    Returns:
        Scope dictionary with the inventory ``kind``, an ``inventory_status`` of
        ``"not_applicable"``, ``"unverified"`` (no native evidence of assessment),
        ``"partial"`` (some intended files unassessed), or ``"complete"``, the sorted
        ``intended``, ``assessed``, ``unassessed``, and ``additional`` path lists (``None``
        where the evidence does not establish them), their counts, and ``not_applicable``
        for Python files that the analyzer reports as having no scorable blocks.
    """
    intended: set[str] | None = None
    assessed: set[str] | None = None
    not_applicable: set[str] | None = None
    kind = "repository"
    if tool in PYTHON_SCANS:
        kind = "product_python"
        intended = {p for p in files if p.endswith(".py") and p.split("/")[0] in PRODUCT_PACKAGES}
        if isinstance(raw, dict):
            if tool == "bandit" and isinstance(raw.get("metrics"), dict):
                assessed = {_report_path(p, root) for p in raw["metrics"] if p != "_totals"}
            elif tool == "semgrep" and isinstance(raw.get("paths", {}).get("scanned"), list):
                assessed = {_report_path(p, root) for p in raw["paths"]["scanned"]}
            elif tool == "radon":
                assessed = {
                    _report_path(p, root) for p, rows in raw.items() if isinstance(rows, list)
                }
                not_applicable = {
                    path
                    for path in intended - assessed
                    if not _radon_has_complexity_blocks(path, root)
                }
    elif tool == "shellcheck":
        kind = "shell"
        intended = {p for p in files if p.endswith(".sh") or p in {"tools/check", "tools/crgraph"}}
    elif tool == "hadolint":
        kind = "dockerfile"
        intended = {p for p in files if Path(p).name == "Dockerfile"}
    elif tool == "sqlfluff":
        kind = "sql"
        intended = {p for p in files if p.endswith(".sql")}
    elif tool == "actionlint":
        kind = "workflow"
        intended = {
            p
            for p in files
            if p.startswith(".github/workflows/") and Path(p).suffix in {".yaml", ".yml"}
        }
    elif tool == "osv-scanner":
        kind = "lockfile"
        intended = {"uv.lock"} if "uv.lock" in files else set()
    elif tool == "pip-audit":
        kind = "installed_distributions"
    missing = (
        intended - assessed - (not_applicable or set())
        if intended is not None and assessed is not None
        else None
    )
    extra = assessed - intended if intended is not None and assessed is not None else None
    return {
        "kind": kind,
        "inventory_status": (
            "not_applicable"
            if intended == set()
            else "unverified"
            if missing is None
            else "partial"
            if missing
            else "complete"
        ),
        "intended": sorted(intended) if intended is not None else None,
        "assessed": sorted(assessed) if assessed is not None else None,
        "unassessed": sorted(missing) if missing is not None else None,
        "additional": sorted(extra) if extra is not None else None,
        "intended_count": len(intended) if intended is not None else None,
        "assessed_count": len(assessed) if assessed is not None else None,
        "unassessed_count": len(missing) if missing is not None else None,
        "not_applicable": sorted(not_applicable) if not_applicable is not None else None,
        "not_applicable_count": len(not_applicable) if not_applicable is not None else None,
    }
