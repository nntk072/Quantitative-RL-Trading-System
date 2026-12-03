"""The study-design gate command blocks on every failing validator and writes only on success.

Synthetic records only. The 2026 dates are the protocol's calendar boundaries and the data-use
events are validator inputs; no market data in that period is read.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from evaluation.metrics.study_findings import ECONOMIC
from tests.unit.evaluation.research_statistics_support import SYNTHETIC_STUDY_ID, payload_copy
from training.configuration.research_protocol import (
    load_research_protocol,
    research_protocol_sha256,
)
from training.configuration.study_design_gate import PROTOCOL_PATH, main

PROTOCOL_DIGEST = research_protocol_sha256(load_research_protocol(PROTOCOL_PATH))
DIGEST_A = "a" * 64


def _design(tmp_path: Path, payload: dict[str, Any] | None = None) -> Path:
    body = payload_copy() if payload is None else payload
    if payload is None:
        body["protocol_sha256"] = PROTOCOL_DIGEST
    path = tmp_path / "design.yaml"
    path.write_text(yaml.safe_dump(body, sort_keys=True), encoding="utf-8")
    return path


def _argv(tmp_path: Path, design: Path, *extra: str) -> list[str]:
    return [
        "--design",
        str(design),
        "--known-study",
        SYNTHETIC_STUDY_ID,
        "--out",
        str(tmp_path / "gate" / "summary.json"),
        *extra,
    ]


def _write_json(path: Path, value: object) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_passing_gate_writes_the_summary_with_the_design_and_protocol_identities(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    design = _design(tmp_path)

    assert main(_argv(tmp_path, design)) == 0

    summary = json.loads((tmp_path / "gate" / "summary.json").read_text(encoding="utf-8"))
    assert summary["protocol_sha256"] == PROTOCOL_DIGEST
    assert summary["study_id"] == SYNTHETIC_STUDY_ID
    assert len(summary["design_sha256"]) == 64
    assert summary["locked_window_excluded"] is True
    assert summary["findings"] == []
    assert "design_sha256" in capsys.readouterr().out


def test_design_citing_the_wrong_protocol_blocks_and_writes_nothing(tmp_path: Path) -> None:
    payload = payload_copy()
    payload["protocol_sha256"] = DIGEST_A

    assert main(_argv(tmp_path, _design(tmp_path, payload))) == 2
    assert not (tmp_path / "gate").exists()


def test_design_naming_an_unknown_study_blocks(tmp_path: Path) -> None:
    design = _design(tmp_path)

    assert (
        main(
            [
                "--design",
                str(design),
                "--known-study",
                "some.other_study",
                "--out",
                str(tmp_path / "summary.json"),
            ]
        )
        == 2
    )
    assert not (tmp_path / "summary.json").exists()


def test_selection_use_of_the_exposed_period_blocks_the_gate(tmp_path: Path) -> None:
    log = _write_json(
        tmp_path / "uses.json",
        [{"event_id": "fit-overlap", "purpose": "fit", "start": "2026-02-01", "end": "2026-02-28"}],
    )

    assert main(_argv(tmp_path, _design(tmp_path), "--data-use-log", str(log))) == 2
    assert not (tmp_path / "gate" / "summary.json").exists()


def test_report_use_of_the_exposed_period_passes_and_is_logged(tmp_path: Path) -> None:
    log = _write_json(
        tmp_path / "uses.json",
        [
            {
                "event_id": "report-exposed",
                "purpose": "report",
                "start": "2026-02-01",
                "end": "2026-02-28",
            }
        ],
    )

    assert main(_argv(tmp_path, _design(tmp_path), "--data-use-log", str(log))) == 0
    summary = json.loads((tmp_path / "gate" / "summary.json").read_text(encoding="utf-8"))
    assert summary["data_use_events"] == [
        {
            "event_id": "report-exposed",
            "purpose": "report",
            "allowed": True,
            "overlaps_exposed": True,
        }
    ]


def test_finding_citing_another_design_blocks_the_gate(tmp_path: Path) -> None:
    finding = {
        "finding_id": "F-primary",
        "evidence_class": ECONOMIC,
        "design_sha256": "0" * 64,
        "metric": "net_return_initial_equity_pct",
        "status": "positive",
        "estimate": 1.2,
        "lower": 0.4,
        "upper": 2.0,
        "p_value": 0.01,
        "adjusted_p_value": 0.03,
        "expected_units": 6,
        "observed_units": 6,
        "hard_gate_passed": True,
        "evidence": [
            {
                "artifact_kind": "trade_ledger",
                "sha256": DIGEST_A,
                "reconciled": True,
                "reconciliation_id": "recon-001",
            }
        ],
        "limitations": ["synthetic"],
    }
    findings = _write_json(tmp_path / "findings.json", [finding])

    assert main(_argv(tmp_path, _design(tmp_path), "--findings", str(findings))) == 2
    assert not (tmp_path / "gate" / "summary.json").exists()


def test_malformed_data_use_log_blocks_the_gate(tmp_path: Path) -> None:
    log = _write_json(tmp_path / "uses.json", {"not": "a list"})

    assert main(_argv(tmp_path, _design(tmp_path), "--data-use-log", str(log))) == 2
    assert not (tmp_path / "gate" / "summary.json").exists()


def test_existing_summary_is_never_replaced(tmp_path: Path) -> None:
    out = tmp_path / "gate" / "summary.json"
    out.parent.mkdir(parents=True)
    out.write_text("previous", encoding="utf-8")

    assert main(_argv(tmp_path, _design(tmp_path))) == 2
    assert out.read_text(encoding="utf-8") == "previous"
