"""Map reviewed product requirements to exact pytest evidence and hardware scope."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from tools.quality.local_checks.run_evidence import (
    HERE,
    ROOT,
    quality_source_identity,
    read_quality_json,
    verify_quality_manifest,
)


def _valid_scenario_selector(selector: str) -> bool:
    """Verify path and optional class/function names without importing product modules."""
    path, *names = selector.split("::")
    source = ROOT / path
    if not source.is_file() or not source.resolve().is_relative_to(ROOT / "tests"):
        return False
    if not names:
        return source.name.startswith("test_")
    nodes = ast.parse(source.read_text()).body
    for name in names:
        matches = [
            node
            for node in nodes
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ]
        if len(matches) != 1:
            return False
        nodes = matches[0].body
    return names[-1].startswith("test_")


def scenario_selectors(domain: str | None, platform: str) -> list[str]:
    """Return reviewed selectors for the requested domain and execution platform.

    Args:
        domain: Scenario domain to keep, or None to keep every domain.
        platform: Execution platform to match, such as ``cpu``, ``cuda``, or ``rocm``.

    Returns:
        Sorted list of unique pytest selector strings from the matching registry rows.

    Raises:
        ValueError: If the scenario registry has stale test mappings.
    """
    registry = read_quality_json(HERE / "scenarios.json")
    selectors = {
        s
        for row in registry
        if (domain is None or row["domain"] == domain) and row["platform"] == platform
        for s in row["selectors"]
    }
    if any(not _valid_scenario_selector(s) for s in selectors):
        raise ValueError("Scenario registry has stale test mappings")
    return sorted(selectors)


def _matches_selector(node: str, selector: str) -> bool:
    """Match exact file, function or parameterized case boundaries."""
    return node == selector or node.startswith(selector + "::") or node.startswith(selector + "[")


def semantic_platform_exclusions(
    registry: list[dict[str, Any]], inventory: list[dict[str, Any]], platform: str
) -> set[str]:
    """Exclude hardware-marked CPU cases only when separately mapped to hardware requirements.

    Args:
        registry: Scenario registry rows, each with ``platform`` and ``selectors`` keys.
        inventory: Collected test inventory rows with ``nodeid`` and ``markers`` keys.
        platform: Requested execution platform. Exclusions apply only when it is ``cpu``.

    Returns:
        Set of node IDs of GPU-marked collected tests that match a selector of a ``cuda`` or
        ``rocm`` registry row. The set is empty for every other platform.
    """
    if platform != "cpu":
        return set()
    hardware = [
        selector
        for row in registry
        if row["platform"] in {"cuda", "rocm"}
        for selector in row["selectors"]
    ]
    return {
        row["nodeid"]
        for row in inventory
        if "gpu" in row["markers"]
        and any(_matches_selector(row["nodeid"], selector) for selector in hardware)
    }


def reconcile_semantic_scenarios(
    registry: list[dict[str, Any]],
    outcomes: dict[str, Any],
    expected: set[str] | None,
    domain: str | None,
    platform: str,
    source_selectors: set[str],
    platform_exclusions: set[str] | None = None,
) -> dict[str, Any]:
    """Require unfiltered collection and complete passing receipts for a passed scenario.

    Args:
        registry: Scenario registry rows with ``id``, ``domain``, ``platform``, and ``selectors``.
        outcomes: Mapping from test node ID to a receipt dict whose ``status`` is one of ``passed``,
            ``failed``, ``skipped``, or ``incomplete``.
        expected: Node IDs from the unfiltered collection, or None when that collection is not
            available. None leaves scenarios unable to reach ``passed``.
        domain: Domain to keep, or None to keep every domain.
        platform: Requested execution platform, compared with each row's ``platform``.
        source_selectors: Selectors recorded by the source evidence as its scenario selectors.
        platform_exclusions: Node IDs excluded on this platform. None means no exclusions.

    Returns:
        Dict with ``status`` (``findings`` when any scenario is a stale mapping or failed, otherwise
        ``ok``), ``scenarios`` (one reconciled row per registry entry), ``counts`` per scenario
        status, and a ``qualification`` statement.

    Raises:
        ValueError: If a semantic scenario is duplicated, a test receipt is unexpected, an executed
            executed test is marked as a platform exclusion, or an outcome is invalid.
    """
    if len({row["id"] for row in registry}) != len(registry):
        raise ValueError("Duplicate semantic scenario")
    excluded = platform_exclusions or set()
    if expected is not None and not (set(outcomes) | excluded).issubset(expected):
        raise ValueError("Unexpected semantic test receipt")
    if excluded.intersection(outcomes):
        raise ValueError("Executed test marked as a platform exclusion")
    if any(
        value["status"] not in {"passed", "failed", "skipped", "incomplete"}
        for value in outcomes.values()
    ):
        raise ValueError("Invalid semantic test outcome")
    result = []
    for row in registry:
        if domain and row["domain"] != domain:
            continue
        selectors = row["selectors"]
        missing = [s for s in selectors if not _valid_scenario_selector(s)]
        eligible = (expected or set()) - excluded
        relevant = {s: {n for n in eligible if _matches_selector(n, s)} for s in selectors}
        required = set().union(*relevant.values()) if relevant else set()
        executed = {
            n: value["status"]
            for n, value in outcomes.items()
            if any(_matches_selector(n, s) for s in selectors)
        }
        complete = (
            expected is not None
            and set(selectors).issubset(source_selectors)
            and all(relevant.values())
            and required == set(executed)
        )
        status = (
            "unmapped"
            if not selectors
            else "stale_mapping"
            if missing
            else "platform_not_checked"
            if row["platform"] != platform
            else "failed"
            if "failed" in executed.values()
            else "passed"
            if complete and executed and set(executed.values()) == {"passed"}
            else "partial_or_skipped"
            if executed
            else "mapped_unexecuted"
        )
        result.append(
            {
                **row,
                "status": status,
                "missing_selectors": missing,
                "outcomes": executed,
                "expected_count": len(required) if expected is not None else None,
                "platform_excluded_count": sum(
                    any(_matches_selector(n, s) for s in selectors) for n in excluded
                ),
                "unexecuted_count": len(required - executed.keys())
                if expected is not None
                else None,
            }
        )
    return {
        "status": "findings"
        if any(r["status"] in {"stale_mapping", "failed"} for r in result)
        else "ok",
        "scenarios": result,
        "counts": {
            s: sum(r["status"] == s for r in result) for s in sorted({r["status"] for r in result})
        },
        "qualification": "A mapped test is not a passed scenario; hardware evidence remains distinct.",
    }


def semantic_run_outcomes(directory: Path, artifacts: list[str]) -> dict[str, Any]:
    """Read distinct shard outcomes from explicitly enumerated evidence files.

    Args:
        directory: Evidence directory that the artifact paths are relative to.
        artifacts: Artifact paths listed by the source manifest. Only paths ending in
            ``-outcomes.json`` or ``/outcomes.json`` are read.

    Returns:
        Mapping from test node ID to its outcome value, merged across all outcome files read.

    Raises:
        ValueError: If a scenario test receipt is duplicated.
    """
    outcomes: dict[str, Any] = {}
    for artifact in artifacts:
        if artifact.endswith("-outcomes.json") or artifact.endswith("/outcomes.json"):
            for node, value in read_quality_json(directory / artifact).items():
                if node in outcomes:
                    raise ValueError("Duplicate scenario test receipt")
                outcomes[node] = value
    return outcomes


def report_semantic_scenarios(
    manifest_path: Path | None, domain: str | None, platform: str
) -> dict[str, Any]:
    """Reconcile verified imported receipts; legacy evidence cannot prove full scenarios.

    Args:
        manifest_path: Verified quality manifest of an earlier run whose receipts are imported, or
            None to report without imported evidence.
        domain: Domain to keep, or None to keep every domain.
        platform: Requested validation platform. It must match the imported evidence platform.

    Returns:
        Dict from ``reconcile_semantic_scenarios`` with an added ``source_commit`` key. Its value is
        the manifest's source commit, or ``None`` when no manifest is given.

    Raises:
        ValueError: If the evidence belongs to a different source tree or platform, lacks execution
            execution evidence, or does not verify the requested hardware platform.
    """
    registry = read_quality_json(HERE / "scenarios.json")
    outcomes: dict[str, Any] = {}
    expected: set[str] | None = None
    source_selectors: set[str] = set()
    exclusions: set[str] = set()
    source = None
    if manifest_path:
        verify_quality_manifest(manifest_path)
        source = read_quality_json(manifest_path)
        if source.get("tree_sha256") != quality_source_identity()["tree_sha256"]:
            raise ValueError("Scenario evidence belongs to a different source tree")
        if source["execution_status"] not in {"ok", "findings"}:
            raise ValueError("Incomplete execution evidence")
        if source["result"].get("validation_platform", "cpu") != platform:
            raise ValueError("Evidence belongs to another validation platform")
        if platform != "cpu":
            hardware = source["result"].get("hardware_evidence", {})
            if hardware.get("status") != "ok" or hardware.get("backend") != platform:
                raise ValueError("Hardware evidence does not verify the requested platform")
        outcomes = semantic_run_outcomes(manifest_path.parent, list(source["artifacts"]))
        inventory = "unfiltered-scenarios/test-inventory.json"
        if source["action"] == "semantic" and inventory in source["artifacts"]:
            from tools.quality.local_checks.receipts import read_collected_inventory

            collected = read_collected_inventory([manifest_path.parent / inventory])
            expected = {row["nodeid"] for row in collected}
            exclusions = semantic_platform_exclusions(registry, collected, platform)
            source_selectors = set(source["result"].get("scenario_selectors", []))
    result = reconcile_semantic_scenarios(
        registry, outcomes, expected, domain, platform, source_selectors, exclusions
    )
    result["source_commit"] = source.get("source_commit") if source else None
    return result
