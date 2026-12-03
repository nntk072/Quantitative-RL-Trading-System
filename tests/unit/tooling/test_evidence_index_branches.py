"""Remaining branches of the evidence index loaders: finding fields, run fields, view and claim text."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from tools.documentation.evidence_index.build import build_bundle
from tools.documentation.evidence_index.model import EvidenceIndexError

from tests.unit.tooling.evidence_index_support import (
    clone,
    make_manifest,
    make_repository,
    write_manifest,
)

COMMAND = "python -m tools.documentation.evidence_index.cli build"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return make_repository(tmp_path / "repo")


def _violations(root: Path, manifest: dict[str, Any]) -> list[str]:
    with pytest.raises(EvidenceIndexError) as caught:
        build_bundle(write_manifest(root, manifest), root=root, command=COMMAND)
    return list(caught.value.violations)


@pytest.mark.parametrize(
    ("field", "value", "fragment"),
    [
        ("hard_gate_passed", "yes", "hard_gate_passed must be a boolean or null"),
        ("expected_units", -1, "expected_units: must be a non-negative integer"),
        ("observed_units", True, "observed_units: must be a non-negative integer"),
        ("estimate", "0.1", "estimate: must be a number or null"),
        ("limitations", "none", "limitations: must be a list of strings"),
        ("finding_id", "", "finding_id: must be a non-empty string"),
    ],
)
def test_finding_field_types_are_checked(repo: Path, field: str, value: Any, fragment: str) -> None:
    manifest = clone(make_manifest(repo))
    manifest["findings"][0][field] = value
    violations = _violations(repo, manifest)
    assert any(fragment in item for item in violations), violations


@pytest.mark.parametrize(
    ("key", "value", "fragment"),
    [
        ("reconciled", "yes", "reconciled must be a boolean"),
        ("reconciliation_id", 5, "reconciliation_id must be a string"),
    ],
)
def test_evidence_entry_fields_are_checked(repo: Path, key: str, value: Any, fragment: str) -> None:
    manifest = clone(make_manifest(repo))
    manifest["findings"][0]["evidence"][0][key] = value
    violations = _violations(repo, manifest)
    assert any(fragment in item for item in violations), violations


def test_findings_section_must_be_a_list(repo: Path) -> None:
    manifest = clone(make_manifest(repo))
    manifest["findings"] = {"finding-full-negative": {}}
    violations = _violations(repo, manifest)
    assert any("findings: must be a list" in item for item in violations), violations


def test_duplicate_finding_identifier_is_refused(repo: Path) -> None:
    manifest = clone(make_manifest(repo))
    manifest["findings"].append(dict(manifest["findings"][0]))
    violations = _violations(repo, manifest)
    assert any("duplicate finding identifier" in item for item in violations), violations


@pytest.mark.parametrize(
    ("key", "value", "fragment"),
    [
        ("evaluation_id", 7, "evaluation_id must be a string or null"),
        ("design_sha256", 7, "design_sha256 must be a string or null"),
    ],
)
def test_run_identifier_fields_are_typed(repo: Path, key: str, value: Any, fragment: str) -> None:
    manifest = clone(make_manifest(repo))
    manifest["runs"][0][key] = value
    violations = _violations(repo, manifest)
    assert any(fragment in item for item in violations), violations


def test_view_that_is_not_valid_json_is_refused(repo: Path) -> None:
    (repo / "views/metrics.json").write_text("[{", encoding="utf-8")
    violations = _violations(repo, make_manifest(repo))
    assert any("view is not valid JSON" in item for item in violations), violations


def test_claim_text_must_be_non_empty(repo: Path) -> None:
    manifest = clone(make_manifest(repo))
    manifest["claims"][0]["text"] = "   "
    violations = _violations(repo, manifest)
    assert any("claims[0].text: must be a non-empty string" in item for item in violations)


def test_design_source_must_be_kind_design(repo: Path) -> None:
    manifest = clone(make_manifest(repo))
    manifest["design"] = {"source": "view"}
    violations = _violations(repo, manifest)
    assert any("design.source must name a source of kind design" in item for item in violations)


def test_design_source_must_hold_a_json_object(repo: Path) -> None:
    (repo / "design/design.json").write_text(json.dumps([1, 2]), encoding="utf-8")
    violations = _violations(repo, make_manifest(repo))
    assert any("design source must hold a JSON object" in item for item in violations)


def test_figure_with_interval_columns_draws_its_intervals(repo: Path) -> None:
    files = build_bundle(write_manifest(repo, make_manifest(repo)), root=repo, command=COMMAND)
    svg = files["figures/F1.svg"].decode("utf-8")
    data = files["figures/F1.csv"].decode("utf-8").splitlines()

    assert "ci_low,ci_high" in data[0]
    assert "Synthetic value by run: 2 plotted, 5 not plotted" in svg
