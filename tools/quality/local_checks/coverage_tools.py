"""Local coverage collection, changed-code analysis and trusted baseline comparison."""

from __future__ import annotations

import json
import os
import re
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path
from typing import Any

from tools.quality.coverage_report import PRODUCT_PACKAGES, aggregate_coverage, compare_baseline
from tools.quality.local_checks.receipts import read_collected_inventory, validate_test_receipts
from tools.quality.local_checks.run_evidence import (
    HERE,
    ROOT,
    quality_file_sha256,
    quality_git,
    quality_source_paths,
    read_quality_json,
    run_quality_process,
    write_quality_json,
)

PLUGIN = "tools.quality.local_checks.pytest_receipts"


def changed_source_lines(diff: str) -> dict[str, set[int]]:
    """Extract postimage lines from zero-context Git hunks.

    Args:
        diff: Text of ``git diff --unified=0`` output. Only ``+++ b/`` file headers and ``@@`` hunk
            headers are read; hunk body lines are ignored.

    Returns:
        Mapping from each repository-relative path to the set of new-file (postimage) line numbers
        covered by its hunks. A path whose hunks add no lines maps to an empty set.
    """
    result: dict[str, set[int]] = {}
    current: str | None = None
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            current = line[6:]
        elif line.startswith(("+++ ", "diff --git ")):
            current = None
        elif current and (match := re.match(r"^@@ .* \+(\d+)(?:,(\d+))? @@", line)):
            start, count = int(match[1]), int(match[2] or "1")
            result.setdefault(current, set()).update(range(start, start + count))
    return result


def changed_coverage_metrics(
    report: dict[str, Any], changed: dict[str, set[int]], critical: list[str]
) -> dict[str, Any]:
    """Count statements and branch arcs associated with changed source lines.

    Args:
        report: Parsed coverage.py JSON report with ``files`` and ``meta`` keys.
        changed: Mapping from path to changed line numbers, as returned by ``changed_source_lines``.
        critical: Path prefixes whose matching files are flagged as critical.

    Returns:
        Dict with ``files``, mapping each changed ``.py`` file under a product package to its
        statement and branch covered and total counts, missing lines and branches, excluded changed
        lines, and critical flag; ``unmeasured_changed_files``, the changed product files absent
        from the report; and ``branch_data_present``.
    """
    result = {}
    absent = []
    for name, lines in sorted(changed.items()):
        if not lines:
            continue
        if name.split("/")[0] not in PRODUCT_PACKAGES or not name.endswith(".py"):
            continue
        row = report["files"].get(name)
        if row is None:
            absent.append(name)
            continue
        hit = set(row["executed_lines"]) & lines
        miss = set(row["missing_lines"]) & lines
        arcs = [a for a in row.get("executed_branches", []) if lines.intersection(a)]
        missing = [a for a in row.get("missing_branches", []) if lines.intersection(a)]
        result[name] = {
            "statement_covered": len(hit),
            "statement_total": len(hit | miss),
            "branch_covered": len(arcs),
            "branch_total": len(arcs) + len(missing),
            "missing_lines": sorted(miss),
            "missing_branches": missing,
            "excluded_changed_lines": sorted(set(row.get("excluded_lines", [])) & lines),
            "critical": any(name.startswith(p) for p in critical),
        }
    return {
        "files": result,
        "unmeasured_changed_files": absent,
        "branch_data_present": report.get("meta", {}).get("branch_coverage", False),
    }


def validate_coverage_report(report: dict[str, Any], full: bool) -> None:
    """Validate statement and arc partitions; full reports must inventory every package.

    Args:
        report: Parsed coverage.py JSON report whose ``files`` rows carry executed and missing lines
            and branches plus a ``summary`` block.
        full: When True, also require every product package to appear in the report and branch
            coverage to be enabled in ``meta``.

    Raises:
        ValueError: If coverage partitions overlap, counts do not reconcile, or product package or
            or branch coverage is incomplete.
    """
    packages = set()
    for name, row in report["files"].items():
        packages.add(name.split("/")[0])
        executed, missing = set(row["executed_lines"]), set(row["missing_lines"])
        hit = {tuple(a) for a in row.get("executed_branches", [])}
        miss = {tuple(a) for a in row.get("missing_branches", [])}
        s = row["summary"]
        if executed & missing or hit & miss:
            raise ValueError(f"Overlapping coverage partitions: {name}")
        if (
            len(executed) != s["covered_lines"]
            or len(executed | missing) != s["num_statements"]
            or len(hit) != s["covered_branches"]
            or len(hit | miss) != s["num_branches"]
        ):
            raise ValueError(f"Coverage counts do not reconcile: {name}")
    if full and (
        not packages.issuperset(PRODUCT_PACKAGES) or not report["meta"]["branch_coverage"]
    ):
        raise ValueError("Incomplete product package or branch coverage")


def _local_coverage_config(out: Path) -> Path:
    """Derive a local configuration without changing the canonical project settings."""
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["coverage"]["run"]
    text = "[run]\nbranch = True\nrelative_files = True\n"
    installed = tuple(int(n) for n in version("coverage").split(".")[:2])
    if installed >= (7, 10):
        text += "patch = subprocess\n"
    text += "source =\n"
    text += "".join(f"    {name}\n" for name in cfg["source"])
    path = out / "coverage.ini"
    path.write_text(text)
    return path


def _run_coverage_shard(
    out: Path, name: str, args: list[str], config: Path, timeout: int, workers: int
) -> dict[str, Any]:
    """Execute an isolated shard with coverage and exact collection receipts.

    Raises:
        ValueError: If execution receipts are invalid or coverage data is missing.
    """
    raw = out / "raw"
    raw.mkdir(exist_ok=True)
    env = {
        "COVERAGE_FILE": str(raw / f".coverage.{name}"),
        "COVERAGE_RCFILE": str(config),
        "QRL_LOCAL_INVENTORY": str(out / f"{name}-inventory.json"),
        "QRL_LOCAL_RECEIPTS": str(out / f"{name}-receipts.jsonl"),
    }
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        PLUGIN,
        "--cov",
        "--cov-context=test",
        f"--cov-config={config}",
        "--cov-report=",
        f"--junitxml={out / (name + '.xml')}",
    ]
    if workers > 1:
        command.extend(["-n", str(workers)])
    result = run_quality_process(command + args, out / f"{name}.log", timeout, env=env)
    if result["status"] != "ok":
        return result
    rows = read_collected_inventory(sorted(out.glob(f"{name}-inventory.json*")))
    receipts = validate_test_receipts(out / f"{name}-receipts.jsonl", {r["nodeid"] for r in rows})
    if any(r["status"] in {"failed", "incomplete"} for r in receipts.values()):
        raise ValueError("Invalid execution receipts")
    write_quality_json(out / f"{name}-outcomes.json", receipts)
    if not list(raw.glob(f".coverage.{name}*")):
        raise ValueError("Coverage data missing")
    return {**result, "inventory": rows, "tests": len(rows)}


def collect_local_coverage(
    out: Path, selection: list[str], full: bool, timeout: int, workers: int
) -> dict[str, Any]:
    """Collect selected tests or the explicit full unit/integration coverage profile.

    Args:
        out: Output directory for shard logs, receipts, and combined coverage artifacts.
        selection: Explicit pytest paths or options. Must be empty when ``full`` is True; any entry
            starting with ``-`` is rejected.
        full: When True, run the unit and integration marker profiles from ``policy.json`` instead
            of ``selection``.
        timeout: Timeout in seconds passed to each subprocess run by ``run_quality_process``.
        workers: Pytest-xdist worker count per shard. Must be at least 1.

    Returns:
        Dict with ``status``. On ``"incomplete"`` it carries either ``jobs`` (failed shard results)
        or ``stage`` and ``result`` (the failed coverage step). On ``"ok"`` it carries ``scope``
        (``"full"`` or ``"selected"``), ``jobs``, and SHA-256 digests of the coverage data, test
        inventory, and coverage config.

    Raises:
        ValueError: If both ``--full`` and explicit test paths are given, or the unit and
            integration inventories overlap.
    """
    if full == bool(selection) or workers < 1 or any(p.startswith("-") for p in selection):
        raise ValueError("Specify either --full or explicit test paths")
    policy = read_quality_json(HERE / "policy.json")
    config = _local_coverage_config(out)
    jobs = (
        {name: ["-m", marker, "tests"] for name, marker in policy["markers"].items()}
        if full
        else {"selected": selection}
    )
    reports = {
        name: _run_coverage_shard(out, name, args, config, timeout, workers)
        for name, args in jobs.items()
    }
    if any(r["status"] != "ok" for r in reports.values()):
        return {"status": "incomplete", "jobs": reports}
    env = {"COVERAGE_FILE": str(out / ".coverage"), "COVERAGE_RCFILE": str(config)}
    for command in (
        ["combine", "--keep", str(out / "raw")],
        ["json", "-o", str(out / "coverage.json")],
        ["xml", "-o", str(out / "coverage.xml")],
        ["html", "-d", str(out / "htmlcov")],
    ):
        result = run_quality_process(
            [sys.executable, "-m", "coverage", *command],
            out / f"{command[0]}.log",
            timeout,
            env=env,
        )
        if result["status"] != "ok":
            return {"status": "incomplete", "stage": command[0], "result": result}
    raw = read_quality_json(out / "coverage.json")
    validate_coverage_report(raw, full)
    if full:
        _validate_product_file_inventory(raw, config, out / ".coverage")
    write_quality_json(out / "coverage-summary.json", aggregate_coverage(raw))
    nodes = [row for r in reports.values() for row in r["inventory"]]
    if len({row["nodeid"] for row in nodes}) != len(nodes):
        raise ValueError("Unit and integration inventories overlap")
    write_quality_json(out / "test-inventory.json", nodes)
    return {
        "status": "ok",
        "scope": "full" if full else "selected",
        "jobs": reports,
        "coverage_sha256": quality_file_sha256(out / ".coverage"),
        "inventory_sha256": quality_file_sha256(out / "test-inventory.json"),
        "coverage_config_sha256": quality_file_sha256(config),
    }


def _validate_product_file_inventory(
    report: dict[str, Any], config: Path, data: Path | None = None, *, root: Path = ROOT
) -> None:
    """Require executable product modules to agree with coverage.py source analysis.

    Raises:
        ValueError: If a product symlink is unexpected, an executable source is missing, or a source
            source statement count mismatches.
    """
    from coverage import Coverage

    cov = Coverage(config_file=str(config), data_file=str(data) if data else None)
    if data is not None:
        cov.load()
    for path in quality_source_paths(root):
        if path.split("/")[0] not in PRODUCT_PACKAGES or not path.endswith(".py"):
            continue
        if (root / path).is_symlink():
            raise ValueError(f"Unexpected product symlink: {path}")
        _, statements, _, _, _ = cov.analysis2(str(root / path))
        row = report["files"].get(path)
        if statements and row is None:
            raise ValueError(f"Missing executable source: {path}")
        if row and set(statements) != set(row["executed_lines"]) | set(row["missing_lines"]):
            raise ValueError(f"Source statement mismatch: {path}")


def hosted_coverage_identity(report: Path) -> dict[str, Any]:
    """Bind the required coverage artifact to its exact GitHub run and checked-out tree.

    Args:
        report: Path to the coverage JSON report whose SHA-256 digest is recorded.

    Returns:
        Provenance dict with ``schema_version``, the GitHub repository and run ID and attempt, the
        source commit and git tree SHA, and SHA-256 digests of ``uv.lock``, ``pyproject.toml``, and
        the report.

    Raises:
        ValueError: If coverage provenance lacks a matching clean GitHub checkout.
    """
    commit = quality_git("rev-parse", "HEAD").decode().strip()
    if (
        os.environ.get("GITHUB_ACTIONS") != "true"
        or not os.environ.get("GITHUB_RUN_ID")
        or not os.environ.get("GITHUB_REPOSITORY")
        or os.environ.get("GITHUB_SHA") != commit
        or quality_git("diff", "--name-only", "HEAD", "--")
    ):
        raise ValueError("Coverage provenance requires a matching clean GitHub checkout")
    return {
        "schema_version": 1,
        "repository": os.environ["GITHUB_REPOSITORY"],
        "run_id": os.environ["GITHUB_RUN_ID"],
        "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "source_commit": commit,
        "git_tree_sha": quality_git("rev-parse", "HEAD^{tree}").decode().strip(),
        "lock_sha256": quality_file_sha256(ROOT / "uv.lock"),
        "coverage_config_sha256": quality_file_sha256(ROOT / "pyproject.toml"),
        "report_sha256": quality_file_sha256(report),
    }


def validate_hosted_coverage_identity(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    """Validate matching run, source, lock and report identity; permit same-run retries.

    Args:
        actual: Provenance mapping read from the stored artifact.
        expected: Provenance mapping computed for the current checkout by
            ``hosted_coverage_identity``.

    Raises:
        ValueError: If the coverage artifact provenance does not match.
    """
    keys = (
        "schema_version",
        "repository",
        "run_id",
        "source_commit",
        "git_tree_sha",
        "lock_sha256",
        "coverage_config_sha256",
        "report_sha256",
    )
    if any(not expected.get(key) or actual.get(key) != expected[key] for key in keys):
        raise ValueError("Coverage artifact provenance mismatch")


def verify_hosted_coverage(report: Path, provenance: Path) -> dict[str, Any]:
    """Verify same-run artifact integrity and the full executable product inventory.

    Args:
        report: Path to the coverage JSON report to verify.
        provenance: Path to the stored provenance JSON written for the same GitHub run.

    Returns:
        The current checkout identity from ``hosted_coverage_identity``, returned only after it
        matches the stored provenance and the report passes full product inventory validation.
    """
    expected = hosted_coverage_identity(report)
    validate_hosted_coverage_identity(read_quality_json(provenance), expected)
    raw = read_quality_json(report)
    validate_coverage_report(raw, True)
    _validate_product_file_inventory(raw, ROOT / "pyproject.toml")
    return expected


def analyze_local_coverage(
    report: Path, base: str, full: bool, baseline_manifest: Path | None = None
) -> dict[str, Any]:
    """Compare against a target Git ref without modifying the established baseline.

    Args:
        report: Path to the coverage JSON report for the current tree.
        base: Git ref whose merge base with ``HEAD`` defines the changed-line diff.
        full: Whether the report is a full profile. When True, the committed main baseline from
            ``base`` is compared.
        baseline_manifest: Optional verified baseline manifest. When given, the report must be a
            full profile.

    Returns:
        Dict with ``status`` (``"findings"`` or ``"ok"``), ``summary``, ``diff``, ``merge_base``,
        ``findings`` (list of message strings), and ``scope``.

    Raises:
        ValueError: If the base ref is invalid, the committed main baseline is expected but absent,
            absent, or a selected report is compared with a full baseline.
    """
    if base.startswith("-"):
        raise ValueError("Invalid base")
    raw = read_quality_json(report)
    validate_coverage_report(raw, full)
    merged = quality_git("merge-base", base, "HEAD").decode().strip()
    diff = quality_git("diff", "--no-renames", "--unified=0", merged, "--").decode()
    changed = changed_source_lines(diff)
    for name in (
        quality_git("ls-files", "--others", "--exclude-standard", "-z").decode().split("\0")
    ):
        if name.endswith(".py") and (ROOT / name).is_file():
            changed[name] = set(range(1, len((ROOT / name).read_text().splitlines()) + 1))
    policy = read_quality_json(HERE / "policy.json")
    summary = aggregate_coverage(raw)
    delta = changed_coverage_metrics(raw, changed, policy["critical_prefixes"])
    findings = []
    if delta["unmeasured_changed_files"]:
        findings.append("Changed product files absent from coverage evidence")
    if not delta["branch_data_present"]:
        findings.append("Branch coverage data unavailable")
    if full:
        baseline = json.loads(quality_git("show", f"{base}:tools/quality/coverage_baseline.json"))
        if baseline.get("source_branch") != "main":
            raise ValueError("Expected the committed main baseline")
        findings.extend(compare_baseline(summary, baseline))
        for name, row in {"overall": baseline["overall"], **baseline["packages"]}.items():
            prior = row["branch_ratio"]
            current = (
                summary["overall"] if name == "overall" else summary["packages"].get(name, {})
            ).get("branch_ratio")
            if prior is not None and (current is None or current < prior):
                findings.append(f"{name}: branch coverage regression")
    if baseline_manifest is not None:
        if not full:
            raise ValueError("A selected report cannot be compared with a full baseline")
        from tools.quality.local_checks.coverage_governance import verified_baseline_candidate

        candidate = verified_baseline_candidate(baseline_manifest, base)
        findings.extend(compare_baseline(summary, candidate["summary"]))
        for name, row in {
            "overall": candidate["summary"]["overall"],
            **candidate["summary"]["packages"],
        }.items():
            prior = row["branch_ratio"]
            current = (
                summary["overall"] if name == "overall" else summary["packages"].get(name, {})
            ).get("branch_ratio")
            if prior is not None and (current is None or current < prior):
                findings.append(f"{name}: branch coverage below verified baseline")
    for name, row in delta["files"].items():
        for kind in ("statement", "branch"):
            total = row[f"{kind}_total"]
            threshold = policy["targets"][f"{'critical_' if row['critical'] else ''}changed_{kind}"]
            if total and 100 * row[f"{kind}_covered"] / total < threshold:
                findings.append(f"{name}: changed {kind} coverage below advisory target")
        if row["excluded_changed_lines"]:
            findings.append(f"{name}: new or changed excluded lines")
    return {
        "status": "findings" if findings else "ok",
        "summary": summary,
        "diff": delta,
        "merge_base": merged,
        "findings": findings,
        "scope": "full" if full else "selected",
    }
