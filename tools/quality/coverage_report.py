#!/usr/bin/env python3
"""Report package line/branch coverage and gate changed product code or the main baseline."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASELINE = ROOT / "tools/quality/coverage_baseline.json"
PRODUCT_PACKAGES = frozenset(
    {
        "artifacts",
        "compute",
        "configuration",
        "decisioning",
        "evaluation",
        "experiments",
        "features",
        "integrations",
        "learning",
        "live",
        "market_data",
        "models",
        "simulation",
        "trading",
        "training",
    }
)


def _ratio(covered: int, total: int) -> float | None:
    """Return the covered fraction, or ``None`` for an empty denominator."""
    return covered / total if total else None


def aggregate_coverage(report: dict[str, Any]) -> dict[str, Any]:
    """Aggregate product-package coverage and retain an all-source summary.

    Args:
        report: Parsed coverage JSON with ``files``, keyed by repository-relative
            source path and each holding a ``summary``, and ``totals``.

    Returns:
        A dict with ``overall``, the totals over packages in ``PRODUCT_PACKAGES``;
        ``all_sources``, the summary of every measured file; and ``packages``, a
        name-sorted mapping from top-level package to its file, statement, line,
        and branch counts with ``line_ratio`` and ``branch_ratio``. Each summary
        holds ratios computed by ``_summarize``, and a ratio is ``None`` when its
        denominator is zero.
    """
    packages: dict[str, dict[str, Any]] = {}
    for source_path, details in report["files"].items():
        package = Path(source_path).parts[0]
        summary = details["summary"]
        metrics = packages.setdefault(
            package,
            {"files": 0, "statements": 0, "covered_lines": 0, "branches": 0, "covered_branches": 0},
        )
        metrics["files"] += 1
        metrics["statements"] += summary["num_statements"]
        metrics["covered_lines"] += summary["covered_lines"]
        metrics["branches"] += summary["num_branches"]
        metrics["covered_branches"] += summary["covered_branches"]
    for metrics in packages.values():
        metrics["line_ratio"] = _ratio(metrics["covered_lines"], metrics["statements"])
        metrics["branch_ratio"] = _ratio(metrics["covered_branches"], metrics["branches"])
    all_sources = _summarize(report["totals"], len(report["files"]))
    product_totals = {
        "num_statements": sum(
            package["statements"] for name, package in packages.items() if name in PRODUCT_PACKAGES
        ),
        "covered_lines": sum(
            package["covered_lines"]
            for name, package in packages.items()
            if name in PRODUCT_PACKAGES
        ),
        "num_branches": sum(
            package["branches"] for name, package in packages.items() if name in PRODUCT_PACKAGES
        ),
        "covered_branches": sum(
            package["covered_branches"]
            for name, package in packages.items()
            if name in PRODUCT_PACKAGES
        ),
    }
    product_files = sum(
        package["files"] for name, package in packages.items() if name in PRODUCT_PACKAGES
    )
    overall = _summarize(product_totals, product_files)
    return {
        "overall": overall,
        "all_sources": all_sources,
        "packages": dict(sorted(packages.items())),
    }


def _summarize(totals: dict[str, int], files: int) -> dict[str, Any]:
    """Build line, branch, and combined ratios from coverage counts."""
    statements = totals["num_statements"]
    covered_lines = totals["covered_lines"]
    branches = totals["num_branches"]
    covered_branches = totals["covered_branches"]
    return {
        "files": files,
        "statements": statements,
        "covered_lines": covered_lines,
        "branches": branches,
        "covered_branches": covered_branches,
        "line_ratio": _ratio(covered_lines, statements),
        "branch_ratio": _ratio(covered_branches, branches),
        "combined_ratio": _ratio(covered_lines + covered_branches, statements + branches),
    }


def compare_baseline(current: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    """Return package/overall line-coverage regressions versus the main baseline.

    Args:
        current: Aggregate from ``aggregate_coverage`` for the checked-out code.
        baseline: Aggregate from the committed main-branch baseline, with
            ``overall`` and ``packages`` keys.

    Returns:
        Messages for each regression: overall line ratio below the baseline or
        unavailable, a baseline package missing from the current report, or a
        package line ratio below its baseline. An empty list means no regression.
    """
    errors: list[str] = []
    prior_overall = baseline["overall"]
    before_line = prior_overall["line_ratio"]
    after_line = current["overall"]["line_ratio"]
    if before_line is not None and (after_line is None or after_line < before_line):
        errors.append("overall line coverage fell below main baseline")
    current_packages = current["packages"]
    for name, prior in baseline["packages"].items():
        if name not in current_packages:
            errors.append(f"baseline package is missing from coverage report: {name}")
            continue
        now = current_packages[name]
        before_line = prior["line_ratio"]
        after_line = now["line_ratio"]
        if before_line is not None and (after_line is None or after_line < before_line):
            errors.append(f"{name} line coverage fell below main baseline")
    return errors


def require_main_baseline(baseline_document: dict[str, Any]) -> None:
    """Reject coverage floors that were not measured from the main branch.

    Args:
        baseline_document: Parsed coverage baseline JSON. Its ``source_branch``
            must be ``"main"``.

    Raises:
        ValueError: If the baseline's ``source_branch`` is not ``"main"``.
    """
    if baseline_document.get("source_branch") != "main":
        raise ValueError("coverage baseline must be captured from main")


def _percent(ratio: float | None) -> str:
    """Format a ratio as a percentage or ``n/a`` when unavailable."""
    return "n/a" if ratio is None else f"{ratio * 100:.2f}%"


def _current_branch() -> str:
    """Resolve the source branch name in CI or a local checkout."""
    branch = os.environ.get("GITHUB_HEAD_REF") or os.environ.get("GITHUB_REF_NAME")
    if branch:
        return branch
    result = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() or "detached checkout"


def gate_changed_code(coverage_json: Path, base: str) -> int:
    """Fail when lines changed since ``base`` miss the policy's changed-code targets.

    The targets, the critical-prefix list, and the rule against new ``# pragma: no cover``
    lines come from ``tools/quality/local_checks/policy.json``. The main baseline is not
    consulted, so the gate does not move when unrelated code changes.

    Args:
        coverage_json: Coverage JSON for the checked-out tree.
        base: Git ref whose merge base with ``HEAD`` defines the changed lines.

    Returns:
        ``0`` when every changed product file meets its target, and ``1`` when a
        finding is printed or the changed-code analysis cannot run.
    """
    from tools.quality.local_checks.coverage_tools import analyze_local_coverage

    try:
        result = analyze_local_coverage(coverage_json, base, full=False)
    except ValueError as exc:
        print(f"changed-code coverage gate cannot run against {base}: {exc}")
        return 1
    if result["findings"]:
        for message in result["findings"]:
            print(f"changed-code coverage: {message}")
        return 1
    print(
        f"Changed product code meets the policy targets against {base} "
        f"(merge base {result['merge_base'][:8]})."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Gate changed product code, or compare with the frozen main-branch baseline.

    Args:
        argv: Command-line arguments without the program name. ``None`` reads
            ``sys.argv``. Options select the coverage JSON, the baseline file, a
            branch label, ``--base`` to gate changed lines against a Git ref, and
            ``--no-ratchet`` to report without comparing the baseline.

    Returns:
        ``0`` when the selected gate passes, and ``1`` when it reports a finding.
        With ``--base``, only changed-code findings fail; baseline deltas are printed
        for context.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage-json", type=Path, default=ROOT / "coverage.json")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--branch", help="label the source branch in the report")
    parser.add_argument(
        "--base",
        help="gate lines changed since this Git ref against the policy targets",
    )
    parser.add_argument(
        "--no-ratchet", action="store_true", help="report without comparing to baseline"
    )
    args = parser.parse_args(argv)
    report = json.loads(args.coverage_json.read_text(encoding="utf-8"))
    current = aggregate_coverage(report)
    baseline_document = json.loads(args.baseline.read_text(encoding="utf-8"))
    try:
        require_main_baseline(baseline_document)
    except ValueError as exc:
        parser.error(str(exc))
    baseline = {"overall": baseline_document["overall"], "packages": baseline_document["packages"]}
    overall = current["overall"]
    source_branch = args.branch or _current_branch()
    print(
        f"Product coverage for {source_branch} against {baseline_document['source_branch']} baseline "
        f"({baseline_document['source_commit'][:8]}): "
        f"{overall['covered_lines']}/{overall['statements']} lines "
        f"({_percent(overall['line_ratio'])}), "
        f"{overall['covered_branches']}/{overall['branches']} branches "
        f"({_percent(overall['branch_ratio'])}); combined {_percent(overall['combined_ratio'])}"
    )
    all_sources = current["all_sources"]
    print(
        f"All measured sources (informational): {all_sources['covered_lines']}/"
        f"{all_sources['statements']} lines ({_percent(all_sources['line_ratio'])})"
    )
    print("Package                 Line       Branch")
    for name, metrics in current["packages"].items():
        print(
            f"{name:<23} {_percent(metrics['line_ratio']):>8} {_percent(metrics['branch_ratio']):>12}"
        )
    if args.base is not None:
        for message in compare_baseline(current, baseline):
            print(f"main baseline (informational): {message}")
        return gate_changed_code(args.coverage_json, args.base)
    if args.no_ratchet:
        return 0
    errors = compare_baseline(current, baseline)
    if errors:
        for message in errors:
            print(f"coverage regression: {message}")
        return 1
    print(f"Coverage meets the {baseline_document['source_branch']} baseline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
