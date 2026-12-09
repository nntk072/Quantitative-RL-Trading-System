"""Synthetic fixtures for research-statistics tests. No market data is read."""

from __future__ import annotations

import copy
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from evaluation.metrics.matched_comparison import MATCH_FIELDS
from evaluation.metrics.study_design import DateWindow, ValidatedDesign, validate_study_design

_PROTOCOL = (
    Path(__file__).resolve().parents[3] / "config/research/prospective_research_protocol.yaml"
)

SYNTHETIC_STUDY_ID = "synthetic.research_statistics_fixture"
SYNTHETIC_SEEDS = [42, 43, 44, 45, 46, 47]


def valid_design_payload() -> dict[str, Any]:
    """Return a structurally valid synthetic design with no exposed-period use.

    Returns:
        Fresh design record that passes every validator rule.
    """
    return {
        "schema": "qrl.study_design.v1",
        "study_id": SYNTHETIC_STUDY_ID,
        "question": "Does the synthetic treatment beat always-no-trade on paired seeds?",
        "hypotheses": [
            {
                "id": "H1",
                "statement": "Treatment net return exceeds control.",
                "direction": "greater",
            }
        ],
        "factors": [{"name": "policy", "levels": ["treatment", "always_no_trade_v1"]}],
        "controls": [
            {"id": "always_no_trade_v1", "role": "primary_comparator"},
            {"id": "random_eligible_v1", "role": "secondary_control"},
        ],
        "primary_metric": {"name": "net_return_initial_equity_pct", "unit": "percent"},
        "secondary_metrics": [{"name": "max_drawdown_pct", "unit": "percent"}],
        "units": {"inference_unit": "independent_seed", "seeds": list(SYNTHETIC_SEEDS)},
        "folds": {
            "scheme": "purged_walk_forward",
            "purge_bars": 60,
            "embargo_bars": 20,
            "label_horizon_bars": 0,
            "test_windows": [
                {
                    "id": "fold_1",
                    "train": {"start": "2024-01-01", "end": "2024-12-31"},
                    "test": {"start": "2025-02-01", "end": "2025-03-31"},
                },
                {
                    "id": "fold_2",
                    "train": {"start": "2024-01-01", "end": "2025-03-31"},
                    "test": {"start": "2025-04-15", "end": "2025-06-30"},
                },
            ],
        },
        "budget": {
            "unit": "full_path_equivalents_per_environment",
            "full_path_equivalents_per_environment": 2.0,
            "n_envs": 8,
        },
        "selection": {
            "windows": [
                {"role": "training", "start": "2024-01-01", "end": "2024-06-30"},
                {"role": "validation", "start": "2024-07-15", "end": "2024-12-31"},
            ],
            "rule": "maximise validation net return among survival-qualified candidates",
        },
        "reporting_window": {
            "role": "development_report",
            "start": "2025-07-01",
            "end": "2025-12-31",
            "used_for_selection": False,
        },
        "inference": {
            "alpha": 0.05,
            "alternative": "greater",
            "test": "paired_sign_flip",
            "exact_max_pairs": 15,
            "monte_carlo_draws": 100000,
            "rng_seed": 42,
            "bootstrap": {"kind": "paired_unit", "draws": 10000, "rng_seed": 42},
            "multiplicity": {
                "method": "holm",
                "family": ["net_return_initial_equity_pct", "max_drawdown_pct"],
            },
        },
        "intervention_field": "policy_sha256",
        "matched_fields": sorted(MATCH_FIELDS),
        "attestation": {"frozen_before_outcomes": True, "outcome_access_before_freeze": False},
    }


def frozen_exposed_window() -> DateWindow:
    """Return the exposed report window from the frozen protocol file.

    Only the protocol's calendar boundaries are read; no market data is loaded.

    Returns:
        Exposed window with role ``exposed_report_only``.
    """
    block = yaml.safe_load(_PROTOCOL.read_text(encoding="utf-8"))["periods"]["exposed_report_only"]
    return DateWindow(
        "exposed_report_only",
        date.fromisoformat(str(block["start"])),
        date.fromisoformat(str(block["end_inclusive"])),
    )


def valid_design() -> ValidatedDesign:
    """Return the validated synthetic design.

    Returns:
        Validated design built from ``valid_design_payload``.
    """
    return validate_study_design(
        valid_design_payload(),
        exposed_window=frozen_exposed_window(),
        known_study_ids={SYNTHETIC_STUDY_ID},
    )


def payload_copy() -> dict[str, Any]:
    """Return a deep copy of the synthetic design for mutation in tests.

    Returns:
        Independent copy of the valid payload.
    """
    return copy.deepcopy(valid_design_payload())
