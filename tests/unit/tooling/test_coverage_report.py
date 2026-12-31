from __future__ import annotations

import json
from typing import Any

import pytest
from tools.quality.coverage_report import (
    aggregate_coverage,
    compare_baseline,
    main,
    require_main_baseline,
)


def _report(covered_lines: int = 8, covered_branches: int = 3) -> dict[str, Any]:
    return {
        "files": {
            "artifacts/sample.py": {
                "summary": {
                    "num_statements": 10,
                    "covered_lines": covered_lines,
                    "num_branches": 4,
                    "covered_branches": covered_branches,
                }
            }
        },
        "totals": {
            "num_statements": 10,
            "covered_lines": covered_lines,
            "num_branches": 4,
            "covered_branches": covered_branches,
        },
    }


def test_coverage_aggregates_line_and_branch_metrics() -> None:
    coverage = aggregate_coverage(_report())

    assert coverage["overall"]["line_ratio"] == 0.8
    assert coverage["overall"]["branch_ratio"] == 0.75
    assert coverage["overall"]["combined_ratio"] == 11 / 14
    assert coverage["packages"]["artifacts"]["files"] == 1


def test_informational_source_does_not_change_product_aggregate() -> None:
    report = _report()
    report["files"]["research_tools/sample/hash_audit.py"] = {
        "summary": {
            "num_statements": 100,
            "covered_lines": 10,
            "num_branches": 20,
            "covered_branches": 2,
        }
    }
    report["totals"].update(
        num_statements=110,
        covered_lines=18,
        num_branches=24,
        covered_branches=5,
    )

    coverage = aggregate_coverage(report)

    assert coverage["overall"]["statements"] == 10
    assert coverage["overall"]["covered_lines"] == 8
    assert coverage["overall"]["branches"] == 4
    assert coverage["overall"]["covered_branches"] == 3
    assert coverage["all_sources"]["statements"] == 110
    assert coverage["packages"]["research_tools"]["files"] == 1
    product_baseline = aggregate_coverage(_report())
    assert compare_baseline(coverage, product_baseline) == []


def test_coverage_ratchet_accepts_equal_main_baseline() -> None:
    coverage = aggregate_coverage(_report())
    baseline = {"overall": coverage["overall"], "packages": coverage["packages"]}

    assert compare_baseline(coverage, baseline) == []


def test_coverage_ratchet_reports_line_but_not_branch_regressions() -> None:
    baseline = aggregate_coverage(_report())
    current = aggregate_coverage(_report(covered_lines=7, covered_branches=2))

    errors = compare_baseline(current, baseline)

    assert "overall line coverage fell below main baseline" in errors
    assert "artifacts line coverage fell below main baseline" in errors
    assert all("branch coverage" not in error for error in errors)


def test_coverage_ratchet_accepts_branch_regression_when_lines_hold() -> None:
    baseline = aggregate_coverage(_report())
    current = aggregate_coverage(_report(covered_lines=8, covered_branches=2))

    assert compare_baseline(current, baseline) == []


def test_coverage_packages_keep_nested_training_paths_separate() -> None:
    report = _report()
    nested_file = {
        "summary": {
            "num_statements": 2,
            "covered_lines": 2,
            "num_branches": 0,
            "covered_branches": 0,
        }
    }
    report["files"]["training/artifacts/__init__.py"] = nested_file
    report["totals"]["num_statements"] += 2
    report["totals"]["covered_lines"] += 2

    coverage = aggregate_coverage(report)

    assert coverage["packages"]["artifacts"]["files"] == 1
    assert coverage["packages"]["training"]["files"] == 1


@pytest.mark.parametrize("branch", ["main", "main-native"])
def test_main_coverage_gate_accepts_protected_baselines(branch: str) -> None:
    require_main_baseline({"source_branch": branch})


@pytest.mark.parametrize("branch", ["feature/refactor", "", None])
def test_main_coverage_gate_rejects_a_non_main_baseline(branch: str | None) -> None:
    with pytest.raises(ValueError, match="captured from main"):
        require_main_baseline({"source_branch": branch})


def test_coverage_report_main_accepts_existing_product_gaps_at_main_baseline(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    coverage_path = tmp_path / "coverage.json"
    coverage_path.write_text(json.dumps(_report()), encoding="utf-8")
    matching_baseline = aggregate_coverage(_report())
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps(
            {
                "source_branch": "main",
                "source_commit": "0123456789abcdef",
                "overall": matching_baseline["overall"],
                "packages": matching_baseline["packages"],
            }
        ),
        encoding="utf-8",
    )

    status = main(
        [
            "--coverage-json",
            str(coverage_path),
            "--baseline",
            str(baseline_path),
            "--branch",
            "coverage-test",
        ]
    )

    assert status == 0
    output = capsys.readouterr().out
    assert "Coverage meets the main baseline." in output
