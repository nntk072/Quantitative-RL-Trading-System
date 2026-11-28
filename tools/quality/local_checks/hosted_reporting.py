"""Reconcile hosted advisory receipts without treating missing evidence as success."""

from __future__ import annotations

from collections import Counter
from typing import Any

EXPECTED_CHECKS = {
    "infrastructure": ("quality-format", "infrastructure-tests", "workflow-and-shell"),
    "static-analysis": ("python-static",),
    "technical-debt": ("debt", "complexity"),
    "security": ("security",),
    "scientific-parity": (
        "product-oracles", "semantic-registry", "semantic-cpu", "frame-bundle",
        "gym-transition", "backtest", "rollout-buffer", "ppo-math",
    ),
    "property-fuzz": ("properties", "risk", "actions", "ticks", "chronology", "accounting", "provenance"),
    "mutation": ("bounded-mutation",),
    "native-environment": (
        "native-inventory", "rust-format", "cpp-analysis", "sql-lint", "web-lint",
        "tool-inventory", "cpu", "gpu", "analyzers", "cache", "repository-inventory", "dashboard",
    ),
    "coverity": ("coverity",),
    "codeql": ("codeql-analysis",),
}
EXPECTED_ACTIONS = {
    "infrastructure": ("static",),
    "static-analysis": ("static",),
    "technical-debt": ("debt", "static"),
    "security": ("static",),
    "scientific-parity": ("semantic",) * 2 + ("product-parity",) * 5,
    "property-fuzz": ("properties",) + ("fuzz",) * 6,
    "mutation": ("mutation",),
    "native-environment": ("native",) * 5 + ("doctor",) + ("environment",) * 3
    + ("cache", "inventory", "dashboard"),
    "coverity": ("coverity",),
    "codeql": ("codeql",),
}
for _scope in (
    "risk-sizing", "walkforward", "bootstrap", "costs", "alignment",
    "artifact-identity", "config-hashing", "host-mask",
):
    EXPECTED_CHECKS[f"mutation-{_scope}"] = (_scope,)
    EXPECTED_ACTIONS[f"mutation-{_scope}"] = ("mutation",)

VALID_STATUSES = {"ok", "findings", "scope_limited", "not_applicable", "disabled", "missing_tool"}


def consolidate_hosted_reports(
    rows: list[dict[str, Any]], identity: dict[str, str]
) -> dict[str, Any]:
    """Check identity, exact action counts, and receipts; preserve advisory findings."""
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
        if any(c["exit"] for c in checks) or statuses - VALID_STATUSES or "missing_tool" in statuses:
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
