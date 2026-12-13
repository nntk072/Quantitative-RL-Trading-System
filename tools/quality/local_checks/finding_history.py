"""Compare verified normalized findings without interpreting skipped scope as remediation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from tools.quality.local_checks.run_evidence import read_quality_json, verify_quality_manifest


def _finding_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Reject legacy identities and ambiguous duplicate findings for exact comparisons.

    Raises:
        ValueError: If a finding identity is legacy or ambiguous.
    """
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        fingerprint = row["fingerprint"]
        if row.get("fingerprint_version") != 2 or fingerprint in indexed:
            raise ValueError("Legacy or ambiguous finding identity")
        indexed[fingerprint] = row
    return indexed


def compare_finding_rows(
    before: list[dict[str, Any]], after: list[dict[str, Any]]
) -> dict[str, Any]:
    """Classify new, existing, resolved, moved and severity-changed findings."""
    old, new = _finding_index(before), _finding_index(after)
    common = old.keys() & new.keys()
    return {
        "new": sorted(new.keys() - old.keys()),
        "resolved": sorted(old.keys() - new.keys()),
        "existing": sorted(common),
        "moved": sorted(k for k in common if old[k].get("line") != new[k].get("line")),
        "severity_changed": sorted(
            k for k in common if old[k].get("severity") != new[k].get("severity")
        ),
    }


def comparable_scan(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """Require equal verified scope, actual tool version and scanner configuration."""
    if any(row.get("status") not in {"ok", "findings"} for row in (before, after)):
        return False
    if any(
        not before.get(key) or before[key] != after.get(key)
        for key in ("version_sha256", "config_sha256")
    ):
        return False
    a, b = before.get("scope", {}), after.get("scope", {})
    return (
        a.get("inventory_status") == b.get("inventory_status") == "complete"
        and isinstance(a.get("assessed"), list)
        and bool(a["assessed"])
        and a["assessed"] == b.get("assessed")
        and a.get("intended") == b.get("intended")
    )


def compare_finding_manifests(before: Path, after: Path) -> dict[str, Any]:
    """Validate source-identified scan artifacts and compare only comparable tools.

    Raises:
        ValueError: If the manifests are not source-identified static analysis manifests, the
            analyzer identifier is invalid, or the normalized findings artifact is missing.
    """
    for path in (before, after):
        verify_quality_manifest(path)
    old, new = read_quality_json(before), read_quality_json(after)
    for row in (old, new):
        if row.get("action") != "static" or not row.get("source_commit"):
            raise ValueError("Expected source-identified static analysis manifests")
    old_tools, new_tools = old["result"]["tools"], new["result"]["tools"]
    reports: dict[str, Any] = {}
    for tool in sorted(old_tools.keys() | new_tools.keys()):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", tool):
            raise ValueError("Invalid analyzer identifier")
        if not comparable_scan(old_tools.get(tool, {}), new_tools.get(tool, {})):
            reports[tool] = {"status": "incomparable", "reason": "scope_or_tool_identity"}
            continue
        name = f"{tool}-findings.json"
        if name not in old["artifacts"] or name not in new["artifacts"]:
            raise ValueError("Missing normalized findings artifact")
        try:
            changes = compare_finding_rows(
                read_quality_json(before.parent / name), read_quality_json(after.parent / name)
            )
        except ValueError:
            reports[tool] = {"status": "incomparable", "reason": "finding_identity"}
            continue
        reports[tool] = {
            "status": "compared",
            "counts": {key: len(values) for key, values in changes.items()},
            "changes": changes,
        }
    limited = not reports or any(row["status"] != "compared" for row in reports.values())
    return {
        "status": "scope_limited"
        if limited
        else "findings"
        if any(row["counts"]["new"] for row in reports.values())
        else "ok",
        "before": old["source_commit"],
        "after": new["source_commit"],
        "tools": reports,
        "qualification": "Incomparable or excluded findings are never classified as resolved.",
    }
