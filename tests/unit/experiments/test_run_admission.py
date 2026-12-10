"""Contracts for reusable, evidence-gated experiment-run admission."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from experiments.runs.run_admission import validate_admission_receipt


def _receipt(tmp_path: Path) -> dict[str, Any]:
    gate_names = ("data", "capacity", "checkpoint")
    evidence: dict[str, dict[str, str]] = {}
    for gate in gate_names:
        path = tmp_path / f"{gate}.json"
        content = f"verified {gate} evidence".encode()
        path.write_bytes(content)
        evidence[gate] = {"path": path.name, "sha256": hashlib.sha256(content).hexdigest()}
    return {
        "schema_version": "run-admission-v1",
        "status": "ADMITTED",
        "identity": {
            "campaign_id": "campaign-17",
            "source_commit": "a" * 40,
            "plan_sha256": "b" * 64,
            "capacity_lock_sha256": "c" * 64,
            "arms": ["control", "candidate"],
        },
        "gates": {"data": "PASS", "capacity": "PASS", "checkpoint": "PASS"},
        "evidence": evidence,
    }


def _write_receipt(path: Path, receipt: dict[str, Any]) -> None:
    path.write_text(json.dumps(receipt), encoding="utf-8")


def test_admission_receipt_accepts_matching_identity_and_required_gates(tmp_path: Path) -> None:
    path = tmp_path / "admission.json"
    receipt = _receipt(tmp_path)
    _write_receipt(path, receipt)

    validated = validate_admission_receipt(
        path,
        expected_identity=receipt["identity"],
        required_gates={"data": "PASS", "capacity": "PASS", "checkpoint": "PASS"},
        evidence_root=tmp_path,
    )

    assert validated == receipt


def test_admission_receipt_rejects_identity_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "admission.json"
    receipt = _receipt(tmp_path)
    _write_receipt(path, receipt)

    with pytest.raises(ValueError, match="identity mismatch: source_commit"):
        validate_admission_receipt(
            path,
            expected_identity={**receipt["identity"], "source_commit": "d" * 40},
            required_gates={"data": "PASS"},
            evidence_root=tmp_path,
        )


def test_admission_receipt_rejects_unpassed_required_gate(tmp_path: Path) -> None:
    path = tmp_path / "admission.json"
    receipt = _receipt(tmp_path)
    receipt["gates"] = {"data": "PASS", "capacity": "CLOSED", "checkpoint": "PASS"}
    _write_receipt(path, receipt)

    with pytest.raises(ValueError, match="gate not admitted: capacity"):
        validate_admission_receipt(
            path,
            expected_identity=receipt["identity"],
            required_gates={"data": "PASS", "capacity": "PASS"},
            evidence_root=tmp_path,
        )


def test_admission_receipt_accepts_a_registered_gate_disposition(tmp_path: Path) -> None:
    path = tmp_path / "admission.json"
    receipt = _receipt(tmp_path)
    receipt["gates"]["checkpoint"] = "PASS_FRESH_START_ONLY"
    _write_receipt(path, receipt)

    validated = validate_admission_receipt(
        path,
        expected_identity=receipt["identity"],
        required_gates={
            "data": "PASS",
            "capacity": "PASS",
            "checkpoint": ("PASS_CHECKPOINT_PARITY", "PASS_FRESH_START_ONLY"),
        },
        evidence_root=tmp_path,
    )

    assert validated == receipt


def test_admission_receipt_rejects_missing_or_malformed_file(tmp_path: Path) -> None:
    path = tmp_path / "missing.json"

    with pytest.raises(ValueError, match="receipt is unavailable"):
        validate_admission_receipt(
            path,
            expected_identity={"campaign_id": "campaign-17"},
            required_gates={"data": "PASS"},
            evidence_root=tmp_path,
        )

    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="receipt is invalid"):
        validate_admission_receipt(
            path,
            expected_identity={"campaign_id": "campaign-17"},
            required_gates={"data": "PASS"},
            evidence_root=tmp_path,
        )


def test_admission_receipt_rejects_changed_gate_evidence(tmp_path: Path) -> None:
    path = tmp_path / "admission.json"
    receipt = _receipt(tmp_path)
    evidence_path = tmp_path / "capacity.json"
    evidence_path.write_text("changed", encoding="utf-8")
    _write_receipt(path, receipt)

    with pytest.raises(ValueError, match="evidence hash mismatch: capacity"):
        validate_admission_receipt(
            path,
            expected_identity=receipt["identity"],
            required_gates={"data": "PASS", "capacity": "PASS"},
            evidence_root=tmp_path,
        )
