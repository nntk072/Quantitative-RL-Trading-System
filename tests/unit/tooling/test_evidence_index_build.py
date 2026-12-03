"""Bundle construction: labels, claim status, reconciliation, missingness and determinism.

Every number comes from the synthetic fixture in ``evidence_index_support``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from tools.documentation.evidence_index.build import (
    build_bundle,
    compare_bundle,
    write_bundle,
)
from tools.documentation.evidence_index.model import EvidenceIndexError

from tests.unit.tooling.evidence_index_support import (
    DESIGN_DIGEST,
    UNKNOWN_DIGEST,
    clone,
    finding_row,
    make_manifest,
    make_repository,
    write_manifest,
)

COMMAND = "python -m tools.documentation.evidence_index.cli build"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return make_repository(tmp_path / "repo")


def _refused(root: Path, manifest: dict[str, Any]) -> list[str]:
    path = write_manifest(root, manifest)
    with pytest.raises(EvidenceIndexError) as caught:
        build_bundle(path, root=root, command=COMMAND)
    return list(caught.value.violations)


def _document(files: dict[str, bytes]) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(files["index.json"].decode("utf-8"))
    return loaded


def test_bundle_labels_runs_and_withholds_unsupported_claims(repo: Path) -> None:
    files = build_bundle(write_manifest(repo, make_manifest(repo)), root=repo, command=COMMAND)
    document = _document(files)

    assert document["summary"]["runs_by_label"] == {
        "benchmark": 1,
        "pilot": 1,
        "full_scientific_run": 1,
        "invalid": 1,
        "incomplete": 3,
    }
    claims = {claim["id"]: claim for claim in document["claims"]}
    assert claims["C1"]["status"] == "supported"
    assert claims["C1"]["text"] == "The synthetic full run is negative on net return."
    assert claims["C2"]["status"] == "unsupported"
    assert claims["C2"]["text"] is None
    assert document["questions"] is not None
    assert document["summary"]["questions_by_status"] == {
        "Q1": "supported_claim",
        "Q2": "open_placeholder",
    }
    report = files["report.md"].decode("utf-8")
    assert "A withheld synthetic claim." not in report
    assert "text withheld" in report
    assert "A withheld synthetic claim." not in files["index.json"].decode("utf-8")


def test_table_keeps_placeholders_and_withheld_rows_without_inventing_values(repo: Path) -> None:
    files = build_bundle(write_manifest(repo, make_manifest(repo)), root=repo, command=COMMAND)
    rows = {
        line.split("|")[1].strip(): line
        for line in files["tables/T1.md"].decode("utf-8").splitlines()[2:]
    }

    assert "| reported |" in rows["run-benchmark"]
    assert "| missing_value |" in rows["run-pilot"]
    assert "| withheld |" in rows["run-invalid"]
    assert "| withheld |" in rows["run-partial"]
    assert "| not_available |" in rows["run-incomplete"]
    assert "| not_available |" in rows["run-expected-missing"]
    assert "0.4" not in rows["run-invalid"]
    document = _document(files)
    table = next(item for item in document["outputs"] if item["id"] == "T1")
    assert (table["reported_rows"], table["missing_value_rows"], table["withheld_rows"]) == (
        2,
        1,
        2,
    )
    assert table["placeholder_rows"] == 2


def test_every_output_records_source_hash_command_and_file_digests(repo: Path) -> None:
    files = build_bundle(write_manifest(repo, make_manifest(repo)), root=repo, command=COMMAND)
    document = _document(files)

    for output in document["outputs"]:
        assert len(output["source_sha256"]) == 64
        assert output["regeneration_command"] == COMMAND
        for entry in output["files"]:
            assert files[entry["path"]].__len__() > 0
            import hashlib

            assert hashlib.sha256(files[entry["path"]]).hexdigest() == entry["sha256"]


def test_source_hashes_match_the_bytes_on_disk(repo: Path) -> None:
    import hashlib

    files = build_bundle(write_manifest(repo, make_manifest(repo)), root=repo, command=COMMAND)
    for source in _document(files)["sources"]:
        data = (repo / source["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == source["sha256"]
        assert source["size_bytes"] == len(data)


def test_regeneration_gives_identical_bytes_for_the_same_manifest(
    repo: Path, tmp_path: Path
) -> None:
    manifest = write_manifest(repo, make_manifest(repo))
    first = build_bundle(manifest, root=repo, command=COMMAND)
    second = build_bundle(manifest, root=repo, command=COMMAND)
    assert first == second

    out = tmp_path / "bundle"
    write_bundle(first, out)
    assert compare_bundle(second, out) == []
    assert sorted(
        path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file()
    ) == sorted(first)


def test_empty_view_yields_zero_row_table_and_figure(repo: Path) -> None:
    (repo / "views/metrics.json").write_text("[]", encoding="utf-8")
    manifest = clone(make_manifest(repo))
    manifest["views"] = [{"id": "V1", "source": "view"}]
    manifest["findings"] = []
    manifest["claims"] = []
    for item in manifest["tables"] + manifest["figures"]:
        item["expected_runs"] = []
    files = build_bundle(write_manifest(repo, manifest), root=repo, command=COMMAND)

    assert files["tables/T1.csv"].decode("utf-8") == "run_id,label,status,metric_name,value\n"
    assert files["figures/F1.svg"].startswith(b"<?xml")


def test_missing_findings_leave_claims_unsupported_and_record_the_reason(repo: Path) -> None:
    manifest = clone(make_manifest(repo))
    manifest["design"] = None
    manifest["runs"][2]["purpose"] = "pilot"
    files = build_bundle(write_manifest(repo, manifest), root=repo, command=COMMAND)
    document = _document(files)

    assert all(claim["status"] == "unsupported" for claim in document["claims"])
    assert document["checks"]["design_validation"] == "not_provided"
    assert document["checks"]["finding_validation"] == "unvalidated_findings_recorded"
    assert all(
        "no validated frozen design record" in item["violations"][0]
        for item in document["findings"]
    )


def test_wrong_design_digest_is_recorded_per_finding_not_as_a_refusal(repo: Path) -> None:
    files = build_bundle(write_manifest(repo, make_manifest(repo)), root=repo, command=COMMAND)
    findings = {item["id"]: item for item in _document(files)["findings"]}

    assert findings["finding-full-negative"]["validated"] is True
    assert findings["finding-wrong-design"]["validated"] is False
    assert (
        "does not cite the frozen design digest"
        in findings["finding-wrong-design"]["violations"][0]
    )


def test_shared_evidence_across_classes_makes_the_passing_findings_unsupported(repo: Path) -> None:
    manifest = clone(make_manifest(repo))
    digest = finding_row(repo)["evidence"][0]["sha256"]
    throughput = {
        "finding_id": "finding-throughput",
        "evidence_class": "engineering_throughput",
        "design_sha256": DESIGN_DIGEST,
        "metric": "env_steps_per_second",
        "status": "measured",
        "estimate": 1200.5,
        "lower": None,
        "upper": None,
        "p_value": None,
        "adjusted_p_value": None,
        "expected_units": None,
        "observed_units": None,
        "hard_gate_passed": None,
        "evidence": [
            {
                "artifact_kind": "benchmark_log",
                "sha256": digest,
                "reconciled": True,
                "reconciliation_id": "r2",
            }
        ],
        "limitations": ["Synthetic fixture."],
    }
    manifest["findings"] = [finding_row(repo), throughput]
    manifest["claims"] = [
        {"id": "C1", "question": "Q1", "text": "Synthetic.", "findings": ["finding-full-negative"]}
    ]
    files = build_bundle(write_manifest(repo, manifest), root=repo, command=COMMAND)
    document = _document(files)

    assert document["claims"][0]["status"] == "unsupported"
    assert all(item["validated"] is False for item in document["findings"])


def test_claim_without_findings_is_unsupported_with_no_text(repo: Path) -> None:
    manifest = clone(make_manifest(repo))
    manifest["claims"] = [{"id": "C9", "question": "Q1", "text": "Unbacked.", "findings": []}]
    files = build_bundle(write_manifest(repo, manifest), root=repo, command=COMMAND)
    claim = _document(files)["claims"][0]

    assert claim["status"] == "unsupported"
    assert claim["text"] is None
    assert claim["reason"] == "no linked finding"


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda m: m.update(schema="other"), "manifest schema must be"),
        (lambda m: m["sources"][2].update(path="../outside.json"), "escapes the repository root"),
        (
            lambda m: m["sources"][2].update(path="/etc/passwd"),
            "must be a non-empty repository-relative",
        ),
        (lambda m: m["sources"][2].update(path="views/absent.json"), "source file is missing"),
        (lambda m: m["sources"][3].update(kind="unknown"), "kind must be one of"),
        (
            lambda m: m["sources"].append(
                {"id": "view", "kind": "view", "path": "views/metrics.json"}
            ),
            "duplicate source identifier",
        ),
        (
            lambda m: m["questions"][0].update(sources=["nope"]),
            "dangling reference to undeclared source",
        ),
        (lambda m: m["runs"].append(dict(m["runs"][0])), "duplicate run identifier"),
        (lambda m: m["runs"][0].update(method="M9"), "dangling reference to undeclared method"),
        (lambda m: m["runs"][0].update(purpose="smoke"), "purpose must be one of"),
        (
            lambda m: m["runs"][0].update(engineering_status="done"),
            "engineering_status must be one of",
        ),
        (
            lambda m: m["runs"][0].update(scientific_outcome="great"),
            "scientific_outcome must be one of",
        ),
        (lambda m: m["runs"][0].update(evaluation_id=None), "an evaluation id is required exactly"),
        (lambda m: m["runs"][2].update(design_sha256=None), "full scientific run must cite"),
        (
            lambda m: m["runs"][2].update(design_sha256=UNKNOWN_DIGEST),
            "full scientific run must cite",
        ),
        (lambda m: m["views"].append({"id": "V1", "source": "view"}), "duplicate view identifier"),
        (
            lambda m: m["views"].__setitem__(0, {"id": "V1", "source": "question_doc"}),
            "must name a source of kind view",
        ),
        (lambda m: m["tables"][0].update(view="V9"), "dangling reference to undeclared view"),
        (lambda m: m["tables"][0].update(columns=["metric_name", "nope"]), "view has no column"),
        (
            lambda m: m["tables"][0].update(expected_runs=["run-ghost"]),
            "expected run 'run-ghost' is not declared",
        ),
        (
            lambda m: m["figures"][0].update(expected_runs=["run-ghost"]),
            "expected run 'run-ghost' is not declared",
        ),
        (
            lambda m: m["tables"][0].update(questions=["Q9"]),
            "dangling reference to undeclared question",
        ),
        (
            lambda m: m["figures"][0].update(columns=["value", "lower"]),
            "must be [value] or [value, lower, upper]",
        ),
        (
            lambda m: m["claims"][0].update(findings=["finding-ghost"]),
            "dangling reference to undeclared finding",
        ),
        (
            lambda m: m["claims"][0].update(question="Q9"),
            "dangling reference to undeclared question",
        ),
        (
            lambda m: m["findings"][0]["evidence"][0].update(sha256="f" * 64),
            "dangling reference to an undeclared digest",
        ),
        (lambda m: m["findings"].append(dict(m["findings"][0])), "duplicate finding identifier"),
    ],
)
def test_manifest_violations_refuse_the_whole_bundle(
    repo: Path, mutate: Any, fragment: str
) -> None:
    manifest = clone(make_manifest(repo))
    mutate(manifest)
    violations = _refused(repo, manifest)

    assert any(fragment in item for item in violations), violations


def test_row_reconciliation_refuses_dangling_duplicate_and_inconsistent_rows(repo: Path) -> None:
    base = json.loads((repo / "views/metrics.json").read_text(encoding="utf-8"))
    cases: list[tuple[list[dict[str, Any]], str]] = [
        ([*base, {**base[0], "run_id": "run-ghost"}], "dangling reference to undeclared run"),
        ([*base, dict(base[0])], "duplicate canonical row"),
        ([{**base[0], "evaluation_id": "eval-other"}, *base[1:]], "evaluation_id disagrees"),
        (
            [{**base[0], "validity": "missing"}, *base[1:]],
            "present exactly when validity is 'valid'",
        ),
        ([{**base[0], "validity": "maybe"}, *base[1:]], "is not a registry validity state"),
        ([{**base[0], "observed_units": 9}, *base[1:]], "exceed the expected denominator"),
    ]
    for rows, fragment in cases:
        (repo / "views/metrics.json").write_text(json.dumps(rows), encoding="utf-8")
        violations = _refused(repo, make_manifest(repo))
        assert any(fragment in item for item in violations), (fragment, violations)


def test_view_must_be_a_list_of_objects(repo: Path) -> None:
    (repo / "views/metrics.json").write_text(json.dumps({"rows": []}), encoding="utf-8")
    violations = _refused(repo, make_manifest(repo))
    assert any("view must be a JSON list of objects" in item for item in violations)


def test_invalid_design_refuses_the_bundle(repo: Path) -> None:
    payload = json.loads((repo / "design/design.json").read_text(encoding="utf-8"))
    payload["reporting_window"]["used_for_selection"] = True
    (repo / "design/design.json").write_text(json.dumps(payload), encoding="utf-8")
    violations = _refused(repo, make_manifest(repo))
    assert any(item.startswith("design:") for item in violations)


def test_design_without_protocol_cannot_fix_the_exposed_window(repo: Path) -> None:
    manifest = clone(make_manifest(repo))
    manifest["protocol"] = None
    violations = _refused(repo, manifest)
    assert any("design needs a protocol source" in item for item in violations)


def test_protocol_must_name_a_protocol_source(repo: Path) -> None:
    manifest = clone(make_manifest(repo))
    manifest["protocol"] = {"source": "view"}
    violations = _refused(repo, manifest)
    assert any("protocol.source must name a source of kind protocol" in item for item in violations)


def test_unreadable_protocol_is_a_violation_not_a_crash(repo: Path) -> None:
    (repo / "config/research/prospective_research_protocol.yaml").write_text(
        "schema_version: [unclosed\n", encoding="utf-8"
    )
    violations = _refused(repo, make_manifest(repo))
    assert any("does not load" in item for item in violations)


def test_manifest_that_is_not_json_is_refused(repo: Path) -> None:
    path = repo / "manifest.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(EvidenceIndexError, match="not valid JSON"):
        build_bundle(path, root=repo, command=COMMAND)
