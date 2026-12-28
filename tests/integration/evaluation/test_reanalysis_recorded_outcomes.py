"""Recorded stage outcomes from a saved run are matched to replay windows by exact dates."""

from __future__ import annotations

from pathlib import Path

from evaluation.reanalysis.behaviour_identity import (
    compare_behaviour,
    recorded_outcomes,
    select_reference,
)

_RUN_DIR = (
    Path(__file__).resolve().parents[2]
    / "fixtures/evaluation/stage_summary/runs/attempts/price_only_m1__seed42/attempt1"
    / "price_only_m1__seed42/20261218_000000"
)


def test_recorded_stage_outcomes_match_their_exact_windows() -> None:
    outcomes = recorded_outcomes(_RUN_DIR, windows={})

    testing = select_reference(outcomes, "2026-04-01", "2026-10-16")
    validation = select_reference(outcomes, "2026-01-02", "2026-03-31")

    assert testing is not None and validation is not None
    assert testing.role == "final_report_only"
    assert testing.metrics["n_trades"] == 328
    assert testing.source == "evaluations/stages.json:testing"
    assert validation.metrics["n_trades"] == 189
    assert select_reference(outcomes, "2026-04-01", "2026-03-31") is None


def test_a_replay_matching_the_recorded_testing_window_is_unchanged() -> None:
    testing = select_reference(recorded_outcomes(_RUN_DIR, windows={}), "2026-04-01", "2026-10-16")
    assert testing is not None

    check = compare_behaviour(testing.metrics, {**testing.metrics, "n_trades": 329})

    assert check.status == "changed"
    assert set(check.differences) == {"n_trades"}
