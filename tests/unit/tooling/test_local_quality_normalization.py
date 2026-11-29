"""Check report schemas and prevent malformed or partial evidence from becoming passes."""

from __future__ import annotations

from pathlib import Path

import pytest
from tools.quality.local_checks.mutation_results import (
    parse_mutmut_results,
    summarize_mutation_results,
)
from tools.quality.local_checks.normalization import (
    classify_pypi_scope,
    normalize_analyzer_findings,
    partition_partial_report,
    read_analyzer_report,
)


def test_mutation_scores_do_not_treat_timeouts_as_kills() -> None:
    result = summarize_mutation_results(
        {"total": 6, "killed": 2, "survived": 1, "timeout": 1, "no_tests": 1, "suspicious": 1},
        tool="mutmut",
        scope={"covered_lines_only": True},
        complete=True,
    )
    assert result["score_killed_over_killed_plus_survived"] == pytest.approx(2 / 3)
    assert result["killed_fraction_of_generated"] == pytest.approx(2 / 6)
    assert result["counts"]["timeout"] == 1
    assert result["counts"]["no_tests"] == 1


def test_mutation_incomplete_inventory_and_unknown_states() -> None:
    result = summarize_mutation_results(
        {"total": 8, "killed": 2, "survived": 1, "timeout": 1},
        tool="mutmut",
        scope={},
        complete=False,
    )
    assert result["status"] == "incomplete"
    assert result["unclassified_count"] == 4
    assert parse_mutmut_results("pkg.x: killed\npkg.y: no tests") == {
        "pkg.x": "killed",
        "pkg.y": "no_tests",
    }
    with pytest.raises(ValueError):
        parse_mutmut_results("pkg.x: arbitrary state")


def test_sarif_failed_execution_is_not_clean(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="failed analysis"):
        normalize_analyzer_findings(
            "codeql",
            {
                "version": "2.1.0",
                "runs": [{"invocations": [{"executionSuccessful": False}], "results": []}],
            },
            tmp_path,
        )


def test_dependency_and_secret_reports_are_normalized(tmp_path: Path) -> None:
    rows = normalize_analyzer_findings(
        "pip-audit",
        {
            "dependencies": [
                {
                    "name": "example",
                    "version": "1",
                    "vulns": [{"id": "TEST-1", "description": "issue"}],
                },
            ]
        },
        tmp_path,
    )
    assert rows[0]["package"] == "example"
    assert rows[0]["checker"] == "TEST-1"
    rows = normalize_analyzer_findings(
        "trivy",
        {
            "Results": [
                {
                    "Target": "sample",
                    "Secrets": [{"RuleID": "example", "Match": "must not be copied"}],
                },
            ]
        },
        tmp_path,
    )
    assert rows[0]["message"] == "Potential secret (redacted)"
    assert "must not be copied" not in str(rows)


def test_mypy_ndjson_and_cppcheck_xml(tmp_path: Path) -> None:
    report = tmp_path / "mypy.jsonl"
    report.write_text(
        '{"file":"x.py","line":3,"message":"bad","severity":"error","code":"arg-type"}\n'
    )
    assert read_analyzer_report("mypy", report, tmp_path)[0]["line"] == 3
    report.write_text(
        '<results version="2"><errors><error id="sample" msg="bad" '
        'severity="warning"><location file="x.cpp" line="2"/></error></errors></results>'
    )
    assert read_analyzer_report("cppcheck", report, tmp_path)[0]["line"] == 2


def test_locked_mutmut_export_reconciles_unreported_statuses() -> None:
    """The locked exporter omits type-check and not-checked counts."""
    raw = {
        "total": 6,
        "killed": 1,
        "survived": 1,
        "timeout": 0,
        "no_tests": 0,
        "skipped": 1,
        "suspicious": 0,
        "check_was_interrupted_by_user": 0,
        "segfault": 1,
    }
    details = parse_mutmut_results(
        "a: killed\nb: survived\nc: skipped\nd: segfault\ne: caught by type check\nf: not checked\n"
    )
    result = summarize_mutation_results(
        raw, tool="mutmut", scope={}, complete=True, mutants=details
    )
    assert result["counts"]["type_check"] == 1
    assert result["counts"]["not_checked"] == 1
    assert result["counts"]["segfault"] == 1
    assert result["status"] == "incomplete"
    assert result["score_denominator"] == 2


def test_partial_analyzer_reports_preserve_findings(tmp_path: Path) -> None:
    """Skipped dependencies remain incomplete while assessed findings remain visible."""
    raw = {
        "dependencies": [
            {"name": "local-wheel", "skip_reason": "not indexed"},
            {"name": "sample", "version": "1", "vulns": [{"id": "TEST-1"}]},
        ],
    }
    usable, skipped = partition_partial_report("pip-audit", raw, tmp_path)
    assert skipped == [{"package": "local-wheel", "reason": "dependency_not_assessed"}]
    assert normalize_analyzer_findings("pip-audit", usable, tmp_path)[0]["checker"] == "TEST-1"
    assert len(raw["dependencies"]) == 2
    with pytest.raises(ValueError, match="skipped"):
        normalize_analyzer_findings("pip-audit", raw, tmp_path)


def test_partial_bandit_report_keeps_scan_errors_distinct(tmp_path: Path) -> None:
    """A skipped source is not a clean scan and does not erase other findings."""
    raw = {
        "errors": [{"filename": "sample.py", "reason": "could not parse"}],
        "results": [],
    }
    usable, skipped = partition_partial_report("bandit", raw, tmp_path)
    assert skipped == [{"file": "sample.py", "reason": "analyzer_reported_error"}]
    assert normalize_analyzer_findings("bandit", usable, tmp_path) == []
    with pytest.raises(ValueError, match="analysis errors"):
        normalize_analyzer_findings("bandit", raw, tmp_path)


def test_pypi_scope_only_accepts_exact_locked_non_pypi_versions() -> None:
    """Known registry limitations are distinct from unexplained package skips."""
    skipped = [{"package": "local-project"}, {"package": "torch"}, {"package": "unknown"}]
    locked = [
        {"name": "local-project", "version": "1", "source": {"editable": "."}},
        {
            "name": "torch",
            "version": "2+cu130",
            "source": {"registry": "https://download.pytorch.org/whl/cu130"},
        },
    ]
    rows = classify_pypi_scope(
        skipped, locked, {"local-project": "1", "torch": "2+cu130", "unknown": "1"}
    )
    assert [row["scope"] for row in rows] == [
        "editable_project",
        "non_pypi_accelerator_registry",
        "unassessed",
    ]
    assert classify_pypi_scope(skipped[1:2], locked, {"torch": "3"})[0]["scope"] == "unassessed"


def test_semantic_scope_requires_all_parameterized_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """A filtered or legacy receipt cannot certify a complete scientific requirement."""
    from tools.quality.local_checks import scenario_registry

    monkeypatch.setattr(scenario_registry, "_valid_scenario_selector", lambda _s: True)
    selector = "tests/test_example.py::test_case"
    registry = [{"id": "example", "domain": "example", "platform": "cpu", "selectors": [selector]}]
    expected = {selector + "[a]", selector + "[b]"}
    outcomes = {selector + "[a]": {"status": "passed"}}
    for inventory in (None, expected):
        result = scenario_registry.reconcile_semantic_scenarios(
            registry, outcomes, inventory, None, "cpu", {selector}
        )
        assert result["counts"] == {"partial_or_skipped": 1}
    outcomes[selector + "[b]"] = {"status": "passed"}
    result = scenario_registry.reconcile_semantic_scenarios(
        registry, outcomes, expected, None, "cpu", {selector}
    )
    assert result["counts"] == {"passed": 1}
    outcomes[selector + "[b]"]["status"] = "failed"
    result = scenario_registry.reconcile_semantic_scenarios(
        registry, outcomes, expected, None, "cpu", {selector}
    )
    assert result["status"] == "findings"
    assert result["counts"] == {"failed": 1}


def test_performance_comparison_detects_regression_and_rejects_other_workloads(
    tmp_path: Path,
) -> None:
    """Exercise the actual benchmark comparison contract with labeled synthetic measurements."""
    import json

    from tools.quality.local_checks.quality_reporting import compare_performance_evidence

    before, after = tmp_path / "before.json", tmp_path / "after.json"
    identity = {"workload": "synthetic-fixture", "hardware": "fixture-only"}
    before.write_text(json.dumps({"benchmark_identity": identity, "metrics": {"fps": 100}}))
    after.write_text(json.dumps({"benchmark_identity": identity, "metrics": {"fps": 90}}))
    result = compare_performance_evidence(before, after, {"fps": "higher"}, 0.05)
    assert result["status"] == "findings"
    assert result["comparisons"][0]["regression_fraction"] == pytest.approx(0.1)
    after.write_text(json.dumps({"benchmark_identity": identity, "metrics": {"fps": 110}}))
    assert compare_performance_evidence(before, after, {"fps": "higher"}, 0.05)["status"] == "ok"
    after.write_text(json.dumps({"benchmark_identity": "different", "metrics": {"fps": 110}}))
    with pytest.raises(ValueError, match="identity"):
        compare_performance_evidence(before, after, {"fps": "higher"}, 0.05)


def test_dashboard_skips_noncoverage_summaries() -> None:
    """A mutation summary is not a coverage summary."""
    from tools.quality.local_checks.quality_reporting import _history_metric_rows

    assert (
        _history_metric_rows(
            [{"integrity": "verified", "result": {"summary": {"counts": {"killed": 1}}}}]
        )
        == []
    )


def test_analyzer_scope_requires_reported_inventory(tmp_path: Path) -> None:
    """A findings list cannot establish the files assessed by a scanner."""
    from tools.quality.local_checks.analyzer_scope import analyzer_scope

    files = ["trading/a.py", "trading/b.py", "tests/test_a.py"]
    unknown = analyzer_scope("ruff", files, [], root=tmp_path)
    assert unknown["assessed_count"] is None
    assert unknown["inventory_status"] == "unverified"
    partial = analyzer_scope(
        "semgrep", files, {"paths": {"scanned": ["trading/a.py"]}}, root=tmp_path
    )
    assert partial["inventory_status"] == "partial"
    assert partial["unassessed"] == ["trading/b.py"]
    complete = analyzer_scope(
        "bandit", files, {"metrics": {"trading/a.py": {}, "trading/b.py": {}}}, root=tmp_path
    )
    assert complete["inventory_status"] == "complete"


def test_radon_scope_counts_only_modules_with_complexity_blocks(tmp_path: Path) -> None:
    """Radon omits modules with no functions/classes; these are not unassessed scans."""
    from tools.quality.local_checks.analyzer_scope import analyzer_scope

    product = tmp_path / "trading"
    product.mkdir()
    (product / "logic.py").write_text("def decide(value: int) -> int:\n    return value + 1\n")
    (product / "constants.py").write_text("LIMIT = 4\n")
    (product / "broken.py").write_text("def broken(:\n")
    files = ["trading/logic.py", "trading/constants.py", "trading/broken.py"]
    raw = {"trading/logic.py": [{"name": "decide"}]}

    scope = analyzer_scope("radon", files, raw, root=tmp_path)

    assert scope["inventory_status"] == "partial"
    assert scope["intended_count"] == 3
    assert scope["assessed"] == ["trading/logic.py"]
    assert scope["not_applicable"] == ["trading/constants.py"]
    assert scope["unassessed"] == ["trading/broken.py"]

    complete = analyzer_scope("radon", files[:2], raw, root=tmp_path)
    assert complete["inventory_status"] == "complete"
    assert complete["unassessed"] == []


def test_finding_identity_survives_line_movement(tmp_path: Path) -> None:
    """Line movement and severity change do not create a new source finding."""
    from tools.quality.local_checks.finding_history import compare_finding_rows
    from tools.quality.local_checks.normalization import make_quality_finding

    path = tmp_path / "a.py"
    path.write_text("x = 1\n")
    old = make_quality_finding("sample", "rule", "issue", tmp_path, file="a.py", line=1)
    path.write_text("\n\nx = 1\n")
    new = make_quality_finding(
        "sample", "rule", "issue", tmp_path, file="a.py", line=3, severity="high"
    )
    result = compare_finding_rows([old], [new])
    assert result["new"] == result["resolved"] == []
    assert result["moved"] == result["severity_changed"] == [old["fingerprint"]]
    first = make_quality_finding("xenon", "complexity", "a", tmp_path)
    second = make_quality_finding("xenon", "complexity", "b", tmp_path)
    assert first["fingerprint"] != second["fingerprint"]


def test_finding_comparison_never_resolves_unassessed_scope() -> None:
    """Only a verified matching assessment and analyzer identity permit resolution."""
    from tools.quality.local_checks.finding_history import comparable_scan

    row = {
        "status": "ok",
        "version_sha256": "version",
        "config_sha256": "config",
        "scope": {
            "inventory_status": "complete",
            "intended": ["a.py"],
            "assessed": ["a.py"],
        },
    }
    assert comparable_scan(row, row)
    assert not comparable_scan(row, {**row, "version_sha256": "other"})
    assert not comparable_scan(row, {**row, "status": "scope_limited"})
    assert not comparable_scan(row, {**row, "scope": {"inventory_status": "unverified"}})


def test_semantic_hardware_exclusion_requires_explicit_mapping() -> None:
    """An unmapped hardware-marked case must not silently disappear from CPU evidence."""
    from tools.quality.local_checks.scenario_registry import semantic_platform_exclusions

    selector = "tests/test_device.py::test_gpu"
    inventory = [
        {"nodeid": selector + "[bf16]", "markers": ["gpu"]},
        {"nodeid": "tests/test_device.py::test_unmapped", "markers": ["gpu"]},
        {"nodeid": "tests/test_device.py::test_cpu", "markers": ["unit"]},
    ]
    registry = [{"platform": "cuda", "selectors": [selector]}]
    assert semantic_platform_exclusions(registry, inventory, "cpu") == {selector + "[bf16]"}
    assert not semantic_platform_exclusions(registry, inventory, "cuda")
