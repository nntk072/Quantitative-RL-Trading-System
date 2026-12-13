"""Tests for the study-design gate: frozen protocol window and digest, data uses, findings.

Synthetic records only. The 2026 dates asserted below are the protocol's calendar
boundaries; no data in that period is read or selected on.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml

from evaluation.metrics.study_design import (
    DataUseEvent,
    DesignValidationError,
    LockedWindowSelectionError,
)
from evaluation.metrics.study_findings import (
    ECONOMIC,
    EvidenceReference,
    FindingValidationError,
    ResearchFinding,
)
from tests.unit.evaluation.research_statistics_support import (
    SYNTHETIC_STUDY_ID,
    payload_copy,
)
from training.configuration.research_protocol import (
    load_research_protocol,
    research_protocol_sha256,
)
from training.configuration.study_design_gate import (
    PROTOCOL_PATH,
    exposed_window_from_protocol,
    gate_study_design,
    read_design_record,
)

KNOWN_STUDIES = (SYNTHETIC_STUDY_ID,)
PROTOCOL_DIGEST = research_protocol_sha256(load_research_protocol(PROTOCOL_PATH))
DIGEST_A = "a" * 64


def _payload() -> dict[str, Any]:
    payload = payload_copy()
    payload["protocol_sha256"] = PROTOCOL_DIGEST
    return payload


def _write_yaml(tmp_path: Path, payload: dict[str, Any]) -> Path:
    path = tmp_path / "design.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=True), encoding="utf-8")
    return path


def _economic_finding(design_sha256: str) -> ResearchFinding:
    return ResearchFinding(
        finding_id="F-primary",
        evidence_class=ECONOMIC,
        design_sha256=design_sha256,
        metric="net_return_initial_equity_pct",
        status="positive",
        estimate=1.2,
        lower=0.4,
        upper=2.0,
        p_value=0.01,
        adjusted_p_value=0.03,
        expected_units=6,
        observed_units=6,
        hard_gate_passed=True,
        evidence=(
            EvidenceReference(
                artifact_kind="trade_ledger",
                sha256=DIGEST_A,
                reconciled=True,
                reconciliation_id="recon-001",
            ),
        ),
        limitations=("six synthetic seeds",),
    )


def test_exposed_window_is_read_from_the_frozen_protocol() -> None:
    window = exposed_window_from_protocol(load_research_protocol(PROTOCOL_PATH))

    assert window.role == "exposed_report_only"
    assert window.start == date(2026, 1, 1)
    assert window.end == date(2026, 10, 16)


def test_gate_accepts_a_design_that_cites_the_frozen_protocol(tmp_path: Path) -> None:
    gate = gate_study_design(_write_yaml(tmp_path, _payload()), known_study_ids=KNOWN_STUDIES)

    assert gate.design.study_id == SYNTHETIC_STUDY_ID
    assert gate.protocol_sha256 == PROTOCOL_DIGEST
    assert gate.selection_log.locked_window_excluded is True
    assert gate.selection_log.entries == ()
    assert gate.findings == ()


def test_gate_reads_a_json_record(tmp_path: Path) -> None:
    path = tmp_path / "design.json"
    path.write_text(json.dumps(_payload(), sort_keys=True), encoding="utf-8")

    assert gate_study_design(path, known_study_ids=KNOWN_STUDIES).design.design_sha256


def test_design_without_the_protocol_digest_is_refused(tmp_path: Path) -> None:
    payload = _payload()
    del payload["protocol_sha256"]

    with pytest.raises(DesignValidationError, match="protocol_sha256"):
        gate_study_design(_write_yaml(tmp_path, payload), known_study_ids=KNOWN_STUDIES)


def test_design_naming_an_unknown_study_is_refused(tmp_path: Path) -> None:
    with pytest.raises(DesignValidationError, match="not in the study catalog"):
        gate_study_design(_write_yaml(tmp_path, _payload()), known_study_ids=("some.other_study",))


def test_selection_use_of_the_exposed_period_is_refused(tmp_path: Path) -> None:
    event = DataUseEvent("fit-overlap", "fit", date(2026, 2, 1), date(2026, 2, 28))

    with pytest.raises(LockedWindowSelectionError, match="fit-overlap"):
        gate_study_design(
            _write_yaml(tmp_path, _payload()),
            known_study_ids=KNOWN_STUDIES,
            data_use_events=[event],
        )


def test_report_use_of_the_exposed_period_is_logged_as_allowed_and_flagged(
    tmp_path: Path,
) -> None:
    event = DataUseEvent("report-exposed", "report", date(2026, 2, 1), date(2026, 2, 28))

    gate = gate_study_design(
        _write_yaml(tmp_path, _payload()),
        known_study_ids=KNOWN_STUDIES,
        data_use_events=[event],
    )

    entry = gate.selection_log.entries[0]
    assert entry.overlaps_exposed is True
    assert entry.allowed is True


def test_finding_that_does_not_cite_the_gated_design_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FindingValidationError, match="does not cite the frozen design digest"):
        gate_study_design(
            _write_yaml(tmp_path, _payload()),
            known_study_ids=KNOWN_STUDIES,
            findings=[_economic_finding("0" * 64)],
        )


def test_finding_citing_the_gated_design_is_returned_in_input_order(tmp_path: Path) -> None:
    path = _write_yaml(tmp_path, _payload())
    design_sha256 = gate_study_design(path, known_study_ids=KNOWN_STUDIES).design.design_sha256
    finding = _economic_finding(design_sha256)

    checked = gate_study_design(path, known_study_ids=KNOWN_STUDIES, findings=[finding]).findings

    assert checked == (finding,)


def test_record_suffix_and_root_are_checked(tmp_path: Path) -> None:
    text_path = tmp_path / "design.txt"
    text_path.write_text("{}", encoding="utf-8")
    list_path = tmp_path / "list.yaml"
    list_path.write_text("- one\n- two\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must be .json, .yaml or .yml"):
        read_design_record(text_path)
    with pytest.raises(ValueError, match="root must be a mapping"):
        read_design_record(list_path)
