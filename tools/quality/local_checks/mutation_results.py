"""Normalize mutation evidence without treating timeouts or skipped tests as kills."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

STATES = (
    "killed",
    "survived",
    "timeout",
    "no_tests",
    "invalid",
    "suspicious",
    "unexecuted",
    "equivalent",
    "unknown",
    "interrupted",
    "segfault",
    "type_check",
    "not_checked",
)

ALIASES = {
    "killed": "killed",
    "caught": "killed",
    "survived": "survived",
    "missed": "survived",
    "timeout": "timeout",
    "timed out": "timeout",
    "no tests": "no_tests",
    "no_tests": "no_tests",
    "unviable": "invalid",
    "invalid": "invalid",
    "suspicious": "suspicious",
    "skipped": "unexecuted",
    "not checked": "not_checked",
    "not run": "unexecuted",
    "not_run": "unexecuted",
    "unchecked": "unexecuted",
    "unexecuted": "unexecuted",
    "type check error": "invalid",
    "caught by type checker": "type_check",
    "caught by type check": "type_check",
    "check was interrupted by user": "interrupted",
    "segfault": "segfault",
}


def _mutation_count(value: Any) -> int:
    """Validate an integer count without accepting booleans.

    Raises:
        ValueError: If a mutation count is negative or not an integer.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("Mutation counts must be nonnegative integers")
    return value


def _mutation_counts(raw: dict[str, Any], tool: str) -> dict[str, int | None]:
    """Read known status counters, preserving unknown counters as null.

    Raises:
        ValueError: If a mutation summary is unsupported.
    """
    keys = {
        "killed": "caught" if tool == "cargo-mutants" else "killed",
        "survived": "missed" if tool == "cargo-mutants" else "survived",
        "timeout": "timeout",
        "no_tests": "no_tests",
        "invalid": "unviable" if tool == "cargo-mutants" else "invalid",
        "suspicious": "suspicious",
        "unexecuted": "skipped",
        "interrupted": "check_was_interrupted_by_user",
        "segfault": "segfault",
        "type_check": "caught_by_type_check",
        "not_checked": "not_checked",
    }
    if not all(keys[k] in raw for k in ("killed", "survived", "timeout")):
        raise ValueError(f"Unsupported {tool} mutation summary")
    return {state: _mutation_count(raw[key]) if key in raw else None for state, key in keys.items()}


def parse_mutmut_results(text: str) -> dict[str, str]:
    """Parse per-mutant status lines, refusing duplicate or unknown records.

    Args:
        text: Contents of a mutmut results report, one mutant status per line.

    Returns:
        Dict mapping each mutant identifier to its status string.

    Raises:
        ValueError: If a result line is unrecognized or a mutant identifier repeats.
    """
    rows: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"\s*(\S+):\s*(.+?)\s*", line)
        if match is None or match[2].lower() not in ALIASES:
            raise ValueError(f"Unrecognized mutmut result line: {line[:120]}")
        if match[1] in rows:
            raise ValueError("Duplicate mutant identifier")
        rows[match[1]] = ALIASES[match[2].lower()]
    return rows


def summarize_mutation_results(
    raw: dict[str, Any],
    *,
    tool: str,
    scope: dict[str, Any],
    complete: bool,
    mutants: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Keep raw counts, verified status counts and denominator qualifications separate.

    Args:
        raw: Tool summary dict holding the total mutant count and per-status counts.
        tool: Mutation tool name, ``mutmut`` or ``cargo-mutants``.
        scope: Description of the mutated code scope, recorded verbatim.
        complete: Whether the tool run finished. Combined with the residual count to set the status.
        mutants: Optional per-mutant status mapping. When given, it must reconcile with the summary
            counts.

    Returns:
        Dict with ``status`` (``complete`` only when the run finished and no mutant is
        unclassified), the generated count, status counts, the unclassified residual, the per-mutant
        mapping, the score ``killed / (killed + survived)`` (None without a denominator), and its
        qualification text.

    Raises:
        ValueError: If the mutation tool is unsupported, reported statuses exceed the total, the
            per-mutant inventory does not reconcile with the summary, or a status mismatches.
    """
    if tool not in {"mutmut", "cargo-mutants"}:
        raise ValueError("Unsupported mutation tool")
    counts = _mutation_counts(raw, tool)
    total = _mutation_count(raw["total_mutants"] if "total_mutants" in raw else raw["total"])
    known = sum(value for value in counts.values() if value is not None)
    if known > total:
        raise ValueError("Reported statuses exceed total mutants")
    residual = total - known
    if mutants is not None:
        if len(mutants) != total or any(state not in STATES for state in mutants.values()):
            raise ValueError("Per-mutant inventory does not reconcile with the summary")
        observed = {state: list(mutants.values()).count(state) for state in STATES}
        for state, value in counts.items():
            if value is not None and observed[state] != value:
                raise ValueError(f"Mutation status mismatch: {state}")
        counts.update(observed)
        residual = 0
    unfinished = any(counts.get(state) for state in ("not_checked", "interrupted"))
    complete = complete and not unfinished
    killed = counts["killed"] or 0
    survived = counts["survived"] or 0
    denominator = killed + survived
    return {
        "schema_version": 1,
        "tool": tool,
        "native_counts": raw,
        "scope": scope,
        "status": "complete" if complete and residual == 0 else "incomplete",
        "generated": total,
        "counts": counts,
        "unclassified_count": residual,
        "per_mutant": mutants,
        "score_killed_over_killed_plus_survived": killed / denominator if denominator else None,
        "score_denominator": denominator,
        "score_is_partial": not complete or residual != 0,
        "killed_fraction_of_generated": killed / total if total else None,
        "equivalent_reviewed": None,
        "qualification": "Timeouts, unviable, untested, skipped and unknown are not kills.",
    }


def import_mutation_results(
    report: Path, tool: str, scope: dict[str, Any], complete: bool, details: Path | None = None
) -> dict[str, Any]:
    """Import a report; never infer execution completeness from a JSON file alone.

    Args:
        report: JSON summary report written by the mutation tool.
        tool: Mutation tool name. Per-mutant details are supported only for ``mutmut``.
        scope: Description of the mutated code scope, recorded verbatim.
        complete: Whether the tool run finished.
        details: Optional mutmut results text file with one per-mutant status line each.

    Returns:
        Summary dict as built by ``summarize_mutation_results``. When ``details`` is given, its
        per-mutant mapping is included and checked against the summary.

    Raises:
        ValueError: If a per-mutant import is not from a supported mutmut results text report.
    """
    raw = json.loads(report.read_text())
    mutants = parse_mutmut_results(details.read_text()) if details and tool == "mutmut" else None
    if details and tool != "mutmut":
        raise ValueError("Per-mutant import requires a supported mutmut results text report")
    return summarize_mutation_results(
        raw, tool=tool, scope=scope, complete=complete, mutants=mutants
    )
