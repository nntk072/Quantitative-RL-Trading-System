"""Synthetic repository fixtures for the evidence index. No market data is read.

``make_repository`` writes a small repository under a temporary directory: the
frozen protocol file (configuration only), a synthetic design record, a synthetic
canonical view and two documentation sources. ``make_manifest`` returns a manifest
that references them. Every number is a fixture value, not a result.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from evaluation.metrics.study_findings import ResearchFinding
from tests.unit.evaluation.research_statistics_support import (
    frozen_exposed_window,
    valid_design,
    valid_design_payload,
)

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL_RELATIVE = "config/research/prospective_research_protocol.yaml"
DESIGN_DIGEST = valid_design().design_sha256
UNKNOWN_DIGEST = "0" * 64

SYNTHETIC_VIEW: list[dict[str, Any]] = [
    {
        "run_id": "run-benchmark",
        "evaluation_id": "eval-benchmark",
        "metric_name": "env_steps_per_second",
        "value": 1200.5,
        "validity": "valid",
        "validity_reason": None,
        "expected_units": 6,
        "observed_units": 6,
    },
    {
        "run_id": "run-pilot",
        "evaluation_id": "eval-pilot",
        "metric_name": "net_return_initial_equity_pct",
        "value": None,
        "validity": "missing",
        "validity_reason": "no fill in the pilot window",
        "expected_units": 2,
        "observed_units": 2,
    },
    {
        "run_id": "run-partial",
        "evaluation_id": "eval-partial",
        "metric_name": "net_return_initial_equity_pct",
        "value": 0.1,
        "validity": "valid",
        "validity_reason": None,
        "expected_units": 6,
        "observed_units": 3,
    },
    {
        "run_id": "run-full",
        "evaluation_id": "eval-full",
        "metric_name": "net_return_initial_equity_pct",
        "value": -1.25,
        "validity": "valid",
        "validity_reason": None,
        "expected_units": 6,
        "observed_units": 6,
    },
    {
        "run_id": "run-invalid",
        "evaluation_id": "eval-invalid",
        "metric_name": "net_return_initial_equity_pct",
        "value": 0.4,
        "validity": "valid",
        "validity_reason": None,
        "expected_units": 2,
        "observed_units": 2,
    },
]


for _row in SYNTHETIC_VIEW:
    _value = _row["value"]
    _row["ci_low"] = None if _value is None else _value - 0.5
    _row["ci_high"] = None if _value is None else _value + 0.5


def make_repository(base: Path) -> Path:
    """Write the synthetic repository and return its root.

    Args:
        base: Empty directory to hold the repository.

    Returns:
        Repository root containing the fixture files.
    """
    (base / "config/research").mkdir(parents=True)
    (base / "config/research/prospective_research_protocol.yaml").write_bytes(
        (ROOT / PROTOCOL_RELATIVE).read_bytes()
    )
    (base / "design").mkdir()
    (base / "design/design.json").write_text(
        json.dumps(valid_design_payload(), sort_keys=True), encoding="utf-8"
    )
    (base / "views").mkdir()
    (base / "views/metrics.json").write_text(
        json.dumps(SYNTHETIC_VIEW, sort_keys=True), encoding="utf-8"
    )
    (base / "notes").mkdir()
    (base / "notes/questions.md").write_text("Synthetic question source.\n", encoding="utf-8")
    (base / "notes/method.md").write_text("Synthetic method source.\n", encoding="utf-8")
    return base


def view_sha256(root: Path) -> str:
    """Return the digest of the synthetic view file, used as evidence in findings.

    Args:
        root: Repository root written by ``make_repository``.

    Returns:
        SHA-256 of the view bytes.
    """
    from hashlib import sha256

    return sha256((root / "views/metrics.json").read_bytes()).hexdigest()


def finding_row(root: Path, **overrides: Any) -> dict[str, Any]:
    """Return one economic finding row that passes the validator under the synthetic design.

    Args:
        root: Repository root written by ``make_repository``.
        **overrides: Field values replacing the defaults.

    Returns:
        Finding mapping as read from a manifest.
    """
    row: dict[str, Any] = {
        "finding_id": "finding-full-negative",
        "evidence_class": "economic",
        "design_sha256": DESIGN_DIGEST,
        "metric": "net_return_initial_equity_pct",
        "status": "negative",
        "estimate": -1.25,
        "lower": -2.0,
        "upper": -0.5,
        "p_value": 0.4,
        "adjusted_p_value": None,
        "expected_units": 6,
        "observed_units": 6,
        "hard_gate_passed": None,
        "evidence": [
            {
                "artifact_kind": "metric_view",
                "sha256": view_sha256(root),
                "reconciled": True,
                "reconciliation_id": "reconciliation-1",
            }
        ],
        "limitations": ["Synthetic fixture: six seeds, no data."],
    }
    row.update(overrides)
    return row


def make_manifest(root: Path) -> dict[str, Any]:
    """Return a complete manifest over the synthetic repository.

    The manifest has one validated finding and one finding that cites a wrong design
    digest, so one claim is supported and one is withheld. The benchmark, pilot,
    invalid and incomplete runs carry their own labels, and one expected run has no row.

    Args:
        root: Repository root written by ``make_repository``.

    Returns:
        Manifest document.
    """
    bad = finding_row(
        root,
        finding_id="finding-wrong-design",
        design_sha256=UNKNOWN_DIGEST,
    )
    full_design = DESIGN_DIGEST
    return {
        "schema": "qrl.evidence_manifest.v1",
        "protocol": {"source": "protocol"},
        "design": {"source": "design"},
        "sources": [
            {"id": "protocol", "kind": "protocol", "path": PROTOCOL_RELATIVE},
            {"id": "design", "kind": "design", "path": "design/design.json"},
            {"id": "view", "kind": "view", "path": "views/metrics.json"},
            {"id": "question_doc", "kind": "documentation", "path": "notes/questions.md"},
            {"id": "method_doc", "kind": "documentation", "path": "notes/method.md"},
        ],
        "questions": [
            {
                "id": "Q1",
                "text": "Does the synthetic policy lose money?",
                "sources": ["question_doc"],
            },
            {"id": "Q2", "text": "Unmeasured synthetic question.", "sources": ["question_doc"]},
        ],
        "methods": [
            {"id": "M1", "description": "Synthetic metric view.", "sources": ["method_doc"]}
        ],
        "runs": [
            _run("run-benchmark", "benchmark", "succeeded", "complete", "eval-benchmark", None),
            _run("run-pilot", "pilot", "succeeded", "complete", "eval-pilot", None),
            _run(
                "run-full", "full_scientific_run", "succeeded", "complete", "eval-full", full_design
            ),
            _run("run-invalid", "pilot", "succeeded", "invalid", "eval-invalid", None),
            _run("run-partial", "pilot", "succeeded", "incomplete", "eval-partial", None),
            _run("run-incomplete", "pilot", "failed", "not_evaluated", None, None),
            _run("run-expected-missing", "benchmark", "pending", "not_evaluated", None, None),
        ],
        "views": [{"id": "V1", "source": "view"}],
        "findings": [finding_row(root), bad],
        "claims": [
            {
                "id": "C1",
                "question": "Q1",
                "text": "The synthetic full run is negative on net return.",
                "findings": ["finding-full-negative"],
            },
            {
                "id": "C2",
                "question": "Q1",
                "text": "A withheld synthetic claim.",
                "findings": ["finding-wrong-design"],
            },
        ],
        "tables": [
            {
                "id": "T1",
                "title": "Synthetic metric by run",
                "view": "V1",
                "columns": ["metric_name", "value"],
                "expected_runs": [
                    "run-benchmark",
                    "run-pilot",
                    "run-full",
                    "run-invalid",
                    "run-partial",
                    "run-incomplete",
                    "run-expected-missing",
                ],
                "questions": ["Q1"],
                "method": "M1",
            }
        ],
        "figures": [
            {
                "id": "F1",
                "title": "Synthetic value by run",
                "view": "V1",
                "columns": ["value", "ci_low", "ci_high"],
                "expected_runs": [
                    "run-benchmark",
                    "run-pilot",
                    "run-full",
                    "run-invalid",
                    "run-partial",
                    "run-incomplete",
                    "run-expected-missing",
                ],
                "questions": ["Q1"],
                "method": "M1",
            }
        ],
    }


def _run(
    run_id: str,
    purpose: str,
    engineering: str,
    outcome: str,
    evaluation_id: str | None,
    design: str | None,
) -> dict[str, Any]:
    """Return one run entry of the synthetic manifest.

    Args:
        run_id: Run identifier.
        purpose: Declared purpose.
        engineering: Engineering status.
        outcome: Scientific outcome.
        evaluation_id: Evaluation identifier or None.
        design: Frozen design digest or None.

    Returns:
        Run mapping.
    """
    return {
        "id": run_id,
        "purpose": purpose,
        "engineering_status": engineering,
        "scientific_outcome": outcome,
        "evaluation_id": evaluation_id,
        "design_sha256": design,
        "method": "M1",
        "sources": ["method_doc"],
    }


def write_manifest(root: Path, manifest: dict[str, Any]) -> Path:
    """Write a manifest under the repository root and return its path.

    Args:
        root: Repository root.
        manifest: Manifest document.

    Returns:
        Path of the written manifest.
    """
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")
    return path


def clone(manifest: dict[str, Any]) -> dict[str, Any]:
    """Return an independent copy of a manifest for mutation in tests.

    Args:
        manifest: Manifest document.

    Returns:
        Deep copy.
    """
    return copy.deepcopy(manifest)


def exposed_window_dates() -> tuple[str, str]:
    """Return the exposed-window boundaries from the frozen protocol, for assertions.

    Returns:
        Start and inclusive end as ISO strings.
    """
    window = frozen_exposed_window()
    return window.start.isoformat(), window.end.isoformat()


__all__ = [
    "DESIGN_DIGEST",
    "ResearchFinding",
    "clone",
    "exposed_window_dates",
    "finding_row",
    "make_manifest",
    "make_repository",
    "view_sha256",
    "write_manifest",
]
