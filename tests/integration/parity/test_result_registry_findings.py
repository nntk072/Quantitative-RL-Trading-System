"""Findings producer: supported outcomes are published with their source identifiers; others are refused."""

from __future__ import annotations

from pathlib import Path

import pytest

from artifacts.blobs import BlobStore
from evaluation.metrics.study_findings import EvidenceReference, ResearchFinding
from experiments.registry.findings_completion import record_findings
from experiments.registry.projection import open_registry, rebuild_registry
from experiments.registry.records import RegistryLayout, list_publication_files
from tests.integration.parity import result_registry_support as support


def _finding(
    finding_id: str, status: str, evidence: tuple[EvidenceReference, ...]
) -> ResearchFinding:
    return ResearchFinding(
        finding_id=finding_id,
        evidence_class="economic",
        design_sha256="d" * 64,
        metric="net_return",
        status=status,
        estimate=None,
        lower=None,
        upper=None,
        p_value=None,
        adjusted_p_value=None,
        expected_units=None,
        observed_units=None,
        hard_gate_passed=None,
        evidence=evidence,
        limitations=(),
    )


@pytest.fixture
def published(tmp_path: Path) -> tuple[RegistryLayout, BlobStore, EvidenceReference]:
    layout = RegistryLayout(tmp_path / "registry")
    support.publish_study(layout, tmp_path / "work")
    blobs = BlobStore(layout.blobs)
    ref = blobs.put_bytes(b'{"trades": 12}', media_type="application/json")
    evidence = EvidenceReference("trade_ledger", ref.sha256, True, "rec-1")
    return layout, blobs, evidence


def test_a_supported_finding_round_trips_with_its_source_identifiers(
    tmp_path: Path, published: tuple[RegistryLayout, BlobStore, EvidenceReference]
) -> None:
    layout, blobs, evidence = published
    record_findings(
        layout.root,
        study_id=support.STUDY,
        findings=[_finding("f1", "positive", (evidence,))],
    )
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        rows = con.execute(
            "SELECT finding_id, study_id, claim, status, evidence_sha256 FROM findings"
        ).fetchall()
    finally:
        con.close()

    assert rows == [("f1", support.STUDY, "net_return", "supported", evidence.sha256)]


@pytest.mark.parametrize("status", ["null", "no_trade", "failed", "incomplete"])
def test_outcomes_without_a_registry_status_are_refused_and_nothing_is_written(
    tmp_path: Path,
    published: tuple[RegistryLayout, BlobStore, EvidenceReference],
    status: str,
) -> None:
    layout, _blobs, evidence = published
    before = len(list_publication_files(layout))

    with pytest.raises(ValueError, match="has no registry status"):
        record_findings(
            layout.root,
            study_id=support.STUDY,
            findings=[_finding("f1", status, (evidence,))],
        )
    assert len(list_publication_files(layout)) == before


def test_a_finding_with_several_evidence_references_is_refused(
    tmp_path: Path, published: tuple[RegistryLayout, BlobStore, EvidenceReference]
) -> None:
    layout, _blobs, evidence = published
    second = EvidenceReference("benchmark_log", evidence.sha256, True, "rec-2")

    with pytest.raises(ValueError, match="evidence references"):
        record_findings(
            layout.root,
            study_id=support.STUDY,
            findings=[_finding("f1", "positive", (evidence, second))],
        )
