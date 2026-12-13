"""Isolate mutation campaigns and reconcile native machine-readable results."""

from __future__ import annotations

import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any

from tools.quality.coverage_report import PRODUCT_PACKAGES
from tools.quality.local_checks.mutation_results import (
    parse_mutmut_results,
    summarize_mutation_results,
)
from tools.quality.local_checks.resources import discover_worker_capacity
from tools.quality.local_checks.run_evidence import (
    OUTPUT,
    quality_git,
    quality_source_paths,
    read_quality_json,
    run_quality_process,
    write_quality_json,
)

MUTATION_SCOPES = {
    "risk": ("trading/account/", "trading/risk/", "trading/policy/"),
    "account-limits": ("trading/account/limits.py",),
    "risk-sizing": ("trading/risk/sizing.py",),
    "walkforward": ("market_data/splits/walkforward.py",),
    "bootstrap": ("evaluation/metrics/bootstrap.py",),
    "costs": ("trading/execution/costs.py",),
    "alignment": ("market_data/transforms/align.py",),
    "artifact-identity": ("artifacts/identity.py",),
    "config-hashing": ("configuration/hashing.py",),
    "host-mask": ("learning/rl/host_mask_check.py",),
    "trading": ("trading/",),
    "simulation": ("simulation/",),
    "market-data": ("market_data/",),
    "features": ("features/",),
    "models": ("models/",),
    "training": ("training/",),
    "artifacts": ("artifacts/",),
    "configuration": ("configuration/",),
    "experiments": ("experiments/",),
    "compute": ("compute/",),
    "integrations": ("integrations/",),
    "live": ("live/",),
    "execution": ("trading/execution/", "trading/orders/", "simulation/"),
    "temporal": ("market_data/", "features/"),
    "decisioning": ("decisioning/",),
    "learning": ("learning/", "models/"),
    "provenance": ("artifacts/", "configuration/", "experiments/"),
    "evaluation": ("evaluation/",),
}


def _mutation_configured_project(
    source: str, scope: str, tests: list[str], include_uncovered: bool
) -> str:
    """Replace only the mutmut table in the disposable checkout.

    Raises:
        ValueError: If an expanded mutation scope lacks explicit relevant tests, or the mutmut
            configuration cannot be isolated.
    """
    import json
    import re

    configured = tomllib.loads(source)["tool"]["mutmut"]
    if scope != "configured":
        prefixes = (
            tuple(p + "/" for p in PRODUCT_PACKAGES) if scope == "full" else MUTATION_SCOPES[scope]
        )
        configured["only_mutate"] = [
            p for p in quality_source_paths() if p.endswith(".py") and p.startswith(prefixes)
        ]
        if not configured["only_mutate"] or not tests:
            raise ValueError("Expanded mutation scope requires explicit relevant tests")
    if scope == "account-limits":
        # Keep the PR campaign bounded and use only the reviewed loss-floor module.
        configured["only_mutate"] = ["trading/account/limits.py"]
    # Keep imports outside the mutation scope resolvable in the copied checkout.
    configured["also_copy"] = sorted(
        set(configured.get("also_copy", [])) | {"config", "research_tools", "scripts", "tools"}
    )
    if tests:
        configured["pytest_add_cli_args_test_selection"] = ["-m", "unit", *tests]
    if include_uncovered:
        configured["mutate_only_covered_lines"] = False
    configured["debug"] = True
    table = (
        "[tool.mutmut]\n"
        + "\n".join(f"{k} = {json.dumps(v)}" for k, v in configured.items())
        + "\n\n"
    )
    value, count = re.subn(r"(?ms)^\[tool\.mutmut\]\n.*?(?=^\[|\Z)", lambda _: table, source)
    if count != 1:
        raise ValueError("Cannot isolate mutmut configuration")
    tomllib.loads(value)
    return value


def run_python_mutation(
    out: Path,
    timeout: int,
    scope: str,
    tests: list[str],
    children: int,
    include_uncovered: bool,
    patterns: list[str],
) -> dict[str, Any]:
    """Run mutmut on a clean detached worktree and import results even after timeout.

    Args:
        out: Evidence directory for the run logs, the copied native mutmut report, and the summary.
        timeout: Timeout in seconds for each subprocess run in the campaign.
        scope: ``configured``, ``full``, or one of the named scopes in ``MUTATION_SCOPES``. Any
            scope other than ``configured`` requires explicit tests.
        tests: Pytest selectors for the unmutated baseline and test selection. An empty list skips
            the baseline. Entries must not start with ``-``.
        children: Requested maximum number of mutmut child processes, bounded by worker capacity
            discovery.
        include_uncovered: When True, mutmut also mutates lines that no test covers.
        patterns: Additional mutmut selector patterns. Entries must not start with ``-``.

    Returns:
        Campaign result dict with ``status`` (``ok``, ``findings``, ``incomplete``, ``not_run``, or
        ``insufficient_resources``), the worktree path, the stage results, the mutation ``summary``
        when one was produced, and the qualification statement.

    Raises:
        ValueError: If the mutation scope or selector is invalid.
    """
    if scope not in {"configured", "full", *MUTATION_SCOPES} or any(
        p.startswith("-") for p in tests + patterns
    ):
        raise ValueError("Invalid mutation scope or selector")
    if quality_git("status", "--porcelain", "--untracked-files=normal"):
        return {"status": "not_run", "reason": "Mutation requires a clean committed tree"}
    capacity = discover_worker_capacity(children, 512)
    if not capacity["workers"]:
        return {"status": "insufficient_resources", "capacity": capacity}
    checkout = OUTPUT / "mutation-worktrees" / out.name
    checkout.parent.mkdir(parents=True, exist_ok=True)
    result = run_quality_process(
        ["git", "worktree", "add", "--detach", str(checkout), "HEAD"], out / "worktree.log", timeout
    )
    if result["status"] != "ok":
        return result
    project = checkout / "pyproject.toml"
    project.write_text(
        _mutation_configured_project(project.read_text(), scope, tests, include_uncovered)
    )
    config = tomllib.loads(project.read_text())["tool"]["mutmut"]
    write_quality_json(out / "mutation-scope.json", config)
    env = {
        "PYTHONPATH": str(checkout),
        "PATH": str(Path(sys.executable).parent) + ":" + __import__("os").environ.get("PATH", ""),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    if tests:
        baseline = run_quality_process(
            [sys.executable, "-m", "pytest", "-q", "-m", "unit", *tests],
            out / "mutation-baseline.log",
            timeout,
            cwd=checkout,
            env=env,
        )
        if baseline["status"] != "ok":
            return {
                "status": "incomplete",
                "worktree": str(checkout),
                "stages": {"baseline": baseline},
                "reason": "unmutated_baseline_failed",
            }
    # Retain the worktree for explicit review/resume. Never remove a user's active checkout.
    run = run_quality_process(
        ["mutmut", "run", "--max-children", str(capacity["workers"]), *patterns],
        out / "mutation-run.log",
        timeout,
        cwd=checkout,
        env=env,
    )
    stages = {"run": run}
    if tests:
        stages["baseline"] = baseline
    if (checkout / "mutants").is_dir():
        stages["stats"] = run_quality_process(
            ["mutmut", "export-cicd-stats"],
            out / "mutation-export.log",
            timeout,
            cwd=checkout,
            env=env,
        )
        stages["details"] = run_quality_process(
            ["mutmut", "results", "--all", "true"],
            out / "mutation-details.log",
            timeout,
            cwd=checkout,
            env=env,
        )
    report = checkout / "mutants/mutmut-cicd-stats.json"
    if not report.is_file():
        return {
            "status": "incomplete",
            "worktree": str(checkout),
            "stages": stages,
            "reason": "mutation_report_not_generated",
        }
    shutil.copyfile(report, out / "mutmut-native.json")
    details = stages.get("details", {})
    mutants = (
        parse_mutmut_results((out / "mutation-details.log").read_text())
        if details.get("status") == "ok"
        else None
    )
    summary = summarize_mutation_results(
        read_quality_json(report),
        tool="mutmut",
        scope={
            "scope": scope,
            "covered_lines_only": config["mutate_only_covered_lines"],
            "patterns": patterns,
            "only_mutate": config["only_mutate"],
        },
        complete=(
            run["status"] == "ok"
            and stages.get("stats", {}).get("status") == "ok"
            and mutants is not None
        ),
        mutants=mutants,
    )
    write_quality_json(out / "mutation-summary.json", summary)
    status = (
        "incomplete"
        if summary["status"] != "complete" or not summary["generated"]
        else "findings"
        if any(
            summary["counts"].get(k)
            for k in ("survived", "segfault", "suspicious", "timeout", "no_tests", "unexecuted")
        )
        else "ok"
    )
    return {
        "status": status,
        "worktree": str(checkout),
        "stages": stages,
        "summary": summary,
        "qualification": "Timeouts and untested mutants are never counted as killed.",
    }
