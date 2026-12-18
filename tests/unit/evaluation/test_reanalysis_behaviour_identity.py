"""Behaviour identity verdicts for replays compare outcomes, not revisions or config text."""

from __future__ import annotations

import math

from omegaconf import OmegaConf

from evaluation.reanalysis.behaviour_identity import (
    BEHAVIOUR_KEYS,
    RecordedOutcome,
    behaviour_fingerprint,
    compare_behaviour,
    recorded_windows_from_config,
    select_reference,
    verdict_record,
)

_RECORDED = {
    "n_trades": 189,
    "total_return_pct": 1.6396,
    "max_drawdown": 0.0555,
    "sharpe": 0.766,
}


def test_identical_metrics_are_unchanged_with_the_same_fingerprint() -> None:
    check = compare_behaviour(_RECORDED, dict(_RECORDED))

    assert check.status == "unchanged"
    assert check.differences == {}
    assert check.fingerprint == behaviour_fingerprint(_RECORDED)


def test_float_drift_within_relative_tolerance_is_unchanged() -> None:
    replayed = {**_RECORDED, "total_return_pct": _RECORDED["total_return_pct"] * (1 + 5e-4)}
    assert compare_behaviour(_RECORDED, replayed).status == "unchanged"


def test_float_drift_beyond_relative_tolerance_is_reported() -> None:
    replayed = {**_RECORDED, "total_return_pct": _RECORDED["total_return_pct"] * (1 + 5e-3)}
    verdict = compare_behaviour(_RECORDED, replayed)
    assert verdict.status == "changed"
    assert set(verdict.differences) == {"total_return_pct"}


def test_float_noise_below_nine_significant_digits_is_unchanged() -> None:
    replayed = {**_RECORDED, "total_return_pct": 1.6396 + 1e-12}

    assert compare_behaviour(_RECORDED, replayed).status == "unchanged"


def test_a_trade_count_change_is_reported_as_the_differing_metric_only() -> None:
    replayed = {**_RECORDED, "n_trades": 190}

    check = compare_behaviour(_RECORDED, replayed)

    assert check.status == "changed"
    assert check.differences == {"n_trades": (189, 190)}


def test_missing_reference_is_no_reference_not_a_failure() -> None:
    check = compare_behaviour(None, _RECORDED)

    assert check.status == "no_reference"
    assert check.differences == {}
    assert check.fingerprint == behaviour_fingerprint(_RECORDED)


def test_non_finite_values_compare_equal_when_both_sides_match() -> None:
    recorded = {**_RECORDED, "sharpe": math.nan}
    replayed = {**_RECORDED, "sharpe": math.nan}

    assert compare_behaviour(recorded, replayed).status == "unchanged"


def test_fingerprint_ignores_key_order_and_extra_fields() -> None:
    reordered = dict(reversed(list(_RECORDED.items())))
    with_extra = {**_RECORDED, "report_path": "outputs/x"}

    assert behaviour_fingerprint(_RECORDED) == behaviour_fingerprint(reordered)
    assert behaviour_fingerprint(_RECORDED) == behaviour_fingerprint(with_extra)
    assert set(BEHAVIOUR_KEYS) == set(_RECORDED)


def test_select_reference_matches_only_the_exact_window() -> None:
    outcomes = [
        RecordedOutcome("2026-01-01", "2026-03-31", "development_validation", _RECORDED, "a"),
        RecordedOutcome("2026-04-01", "2026-10-16", "final_report_only", {}, "b"),
    ]

    assert select_reference(outcomes, "2026-01-01", "2026-03-31") is outcomes[0]
    assert select_reference(outcomes, "2026-01-01", "2026-10-16") is None
    assert select_reference([], "2026-01-01", "2026-03-31") is None


def test_verdict_record_names_the_differing_metric_and_both_values() -> None:
    reference = RecordedOutcome(
        "2026-01-01", "2026-03-31", "development_validation", _RECORDED, "r"
    )
    check = compare_behaviour(_RECORDED, {**_RECORDED, "n_trades": 190})

    record = verdict_record(check, reference, ("2026-01-01", "2026-03-31"))

    assert record["status"] == "changed"
    assert record["window"] == ["2026-01-01", "2026-03-31"]
    assert record["reference_source"] == "r"
    assert record["differences"] == {"n_trades": {"recorded": 189, "replayed": 190}}


def test_recorded_windows_come_from_the_source_configuration() -> None:
    cfg = OmegaConf.create(
        {
            "data": {"split": {"test_start": "2026-04-01", "test_end": "2026-10-16"}},
            "evaluation": {"development_start": "2026-01-01", "development_end": "2026-03-31"},
        }
    )

    assert recorded_windows_from_config(cfg) == {
        "final_report_only": ("2026-04-01", "2026-10-16"),
        "development_validation": ("2026-01-01", "2026-03-31"),
    }
