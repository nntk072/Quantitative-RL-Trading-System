"""Reconcile hosted advisory receipts without treating missing evidence as success."""

from __future__ import annotations

from collections import Counter
from typing import Any

EXPECTED_CHECKS = {
    "infrastructure": (
        "quality-format",
        "infrastructure-tests",
        "detector-controls",
        "workflow-and-shell",
    ),
    "static-analysis": ("python-static", "detector-controls"),
    "technical-debt": ("debt", "complexity", "detector-controls"),
    "security": ("security", "detector-controls"),
    "scientific-parity": (
        "product-oracles",
        "semantic-registry",
        "semantic-cpu",
        "frame-bundle",
        "gym-transition",
        "backtest",
        "rollout-buffer",
        "ppo-math",
    ),
    "property-testing": ("properties",),
    "fuzzing": ("risk", "actions", "ticks", "chronology", "accounting", "provenance"),
    "mutation": ("bounded-mutation",),
    "native": ("native-inventory", "rust-format", "cpp-analysis", "sql-lint", "web-lint"),
    "environment": (
        "tool-inventory",
        "cpu",
        "gpu",
        "analyzers",
        "cache",
        "repository-inventory",
        "dashboard",
    ),
    "performance-evidence": ("performance-comparator",),
    "coverity": ("coverity",),
    "codeql": ("codeql-analysis",),
}
EXPECTED_ACTIONS = {
    "infrastructure": ("static",),
    "static-analysis": ("static",),
    "technical-debt": ("debt", "static"),
    "security": ("static",),
    "scientific-parity": ("semantic",) * 2 + ("product-parity",) * 5,
    "property-testing": ("properties",),
    "fuzzing": ("fuzz",) * 6,
    "mutation": ("mutation",),
    "native": ("native",) * 5,
    "environment": ("doctor",) + ("environment",) * 3 + ("cache", "inventory", "dashboard"),
    "performance-evidence": (),
    "coverity": ("coverity",),
    "codeql": ("codeql",),
}

VALID_STATUSES = {"ok", "findings", "scope_limited", "not_applicable", "disabled", "missing_tool"}


def consolidate_hosted_reports(
    rows: list[dict[str, Any]], identity: dict[str, str]
) -> dict[str, Any]:
    """Check identity, exact action counts, and receipts; preserve advisory findings.

    Args:
        rows: One report row per hosted group. Each row carries ``group``, its ``checks`` (with ``check`` and integer ``exit``), its ``manifests`` (with ``action``, ``status``, and ``source_commit``), and the identity fields. Duplicate, unknown, or identity-mismatched groups are recorded as invalid.
        identity: Expected run identity, such as ``commit``. Every row must match each entry exactly.

    Returns:
        Dict with the identity fields plus ``status`` (``"ok"`` only when no group is missing, invalid, or incomplete), ``groups`` (accepted rows keyed by group), and the sorted lists ``missing_groups``, ``invalid_groups``, ``incomplete_groups``, ``scope_limited_groups``, ``findings_groups``, and ``unavailable_groups``. A Coverity group whose tool is missing with exit code 2 is reported as unavailable, not incomplete.
    """
    groups: dict[str, Any] = {}
    invalid: list[str] = []
    incomplete: list[str] = []
    limited: list[str] = []
    findings: list[str] = []
    unavailable: list[str] = []
    for row in rows:
        group = row.get("group")
        if not isinstance(group, str) or group not in EXPECTED_CHECKS:
            invalid.append("unknown_group")
            continue
        if group in groups or any(row.get(key) != value for key, value in identity.items()):
            invalid.append(group)
            continue
        groups[group] = row
        checks = row.get("checks", [])
        manifests = row.get("manifests", [])
        if (
            Counter(c.get("check") for c in checks) != Counter(EXPECTED_CHECKS[group])
            or Counter(m.get("action") for m in manifests) != Counter(EXPECTED_ACTIONS[group])
            or any(m.get("source_commit") != identity["commit"] for m in manifests)
            or any(type(c.get("exit")) is not int for c in checks)
        ):
            invalid.append(group)
            continue
        statuses = {m.get("status") for m in manifests}
        if (
            group == "coverity"
            and statuses == {"missing_tool"}
            and all(c["exit"] == 2 for c in checks)
        ):
            unavailable.append(group)
            continue
        if (
            any(c["exit"] for c in checks)
            or statuses - VALID_STATUSES
            or "missing_tool" in statuses
        ):
            incomplete.append(group)
        if "scope_limited" in statuses:
            limited.append(group)
        if "findings" in statuses:
            findings.append(group)
    missing = sorted(EXPECTED_CHECKS.keys() - groups.keys())
    return {
        **identity,
        "status": "incomplete" if missing or invalid or incomplete else "ok",
        "groups": groups,
        "missing_groups": missing,
        "invalid_groups": sorted(set(invalid)),
        "incomplete_groups": sorted(incomplete),
        "scope_limited_groups": sorted(limited),
        "findings_groups": sorted(findings),
        "unavailable_groups": sorted(unavailable),
    }
