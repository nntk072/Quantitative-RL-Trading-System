"""Tests for pre-registration validation, exposure rules, and selection logs."""

from __future__ import annotations

import math
from datetime import date
from typing import Any

import pytest

from evaluation.metrics.study_design import (
    DataUseEvent,
    DateWindow,
    DesignValidationError,
    LockedWindowSelectionError,
    build_selection_log,
    validate_study_design,
)
from tests.unit.evaluation.research_statistics_support import (
    SYNTHETIC_STUDY_ID,
    frozen_exposed_window,
    payload_copy,
    valid_design,
)


def _validate(payload: dict[str, Any], **kwargs: Any) -> Any:
    """Validate against the frozen exposed window from the research protocol.

    Args:
        payload: Design record to validate.
        **kwargs: Extra keyword arguments for the validator.

    Returns:
        Validated design.
    """
    return validate_study_design(payload, exposed_window=frozen_exposed_window(), **kwargs)


def _log(events: list[DataUseEvent]) -> Any:
    """Build a selection log against the frozen exposed window.

    Args:
        events: Declared data uses.

    Returns:
        Selection log.
    """
    return build_selection_log(events, exposed_window=frozen_exposed_window())


def _errors(payload: dict[str, Any]) -> list[str]:
    """Return the violations raised for a mutated design.

    Args:
        payload: Mutated design record.

    Returns:
        Violation messages from the raised error.
    """
    with pytest.raises(DesignValidationError) as excinfo:
        _validate(payload, known_study_ids={SYNTHETIC_STUDY_ID})
    return list(excinfo.value.violations)


def test_valid_design_returns_canonical_digest_and_declared_fields() -> None:
    design = valid_design()
    assert len(design.design_sha256) == 64
    assert design.primary_metric == "net_return_initial_equity_pct"
    assert design.secondary_metrics == ("max_drawdown_pct",)
    assert design.seeds == (42, 43, 44, 45, 46, 47)
    assert design.alpha == 0.05
    assert {window.role for window in design.selection_windows} == {"training", "validation"}


def test_digest_is_independent_of_key_order_and_changes_with_content() -> None:
    base = payload_copy()
    reordered = dict(reversed(list(base.items())))
    assert _validate(reordered).design_sha256 == valid_design().design_sha256
    changed = payload_copy()
    changed["units"]["seeds"] = [42, 43, 44, 45, 46, 48]
    assert _validate(changed).design_sha256 != valid_design().design_sha256


def test_unknown_study_and_protocol_digest_mismatch_are_refused() -> None:
    with pytest.raises(DesignValidationError, match="not in the study catalog"):
        _validate(payload_copy(), known_study_ids={"other.study"})
    payload = payload_copy()
    payload["protocol_sha256"] = "a" * 64
    with pytest.raises(DesignValidationError, match="does not match the frozen research protocol"):
        _validate(payload, expected_protocol_sha256="b" * 64)


def test_all_violations_are_reported_together() -> None:
    payload = payload_copy()
    payload["schema"] = "wrong"
    payload["question"] = ""
    payload["units"]["seeds"] = [42, 42]
    payload["budget"]["full_path_equivalents_per_environment"] = 1.0
    violations = _errors(payload)
    assert len(violations) >= 4
    assert any("schema must be" in item for item in violations)
    assert any("question must be" in item for item in violations)
    assert any("seeds must be unique" in item for item in violations)
    assert any("at least 2.0" in item for item in violations)


def test_non_canonical_json_is_refused() -> None:
    payload = payload_copy()
    payload["hypotheses"][0]["prior_mean"] = math.nan
    assert any("not canonical JSON" in item for item in _errors(payload))


def test_paired_primary_test_requires_always_no_trade_and_six_seeds() -> None:
    payload = payload_copy()
    payload["controls"][0]["role"] = "secondary_control"
    payload["units"]["seeds"] = [42, 43, 44, 45, 46]
    violations = _errors(payload)
    assert any("primary_comparator" in item for item in violations)
    assert any("at least 6 seeds" in item for item in violations)


def test_paired_primary_test_locks_protocol_inference_constants() -> None:
    payload = payload_copy()
    payload["inference"]["rng_seed"] = 7
    payload["inference"]["bootstrap"]["draws"] = 5000
    violations = _errors(payload)
    assert any("rng_seed must be 42" in item for item in violations)
    assert any("requires 10000 draws" in item for item in violations)


def test_multiplicity_family_must_match_declared_metrics() -> None:
    payload = payload_copy()
    payload["inference"]["multiplicity"] = {"method": "holm", "family": ["unknown_metric"]}
    assert any("undeclared metrics" in item for item in _errors(payload))
    payload["inference"]["multiplicity"] = {"method": "holm"}
    assert any("non-empty family" in item for item in _errors(payload))
    payload["inference"]["multiplicity"] = {"method": "none_single_primary"}
    assert any("require a declared multiplicity family" in item for item in _errors(payload))


def test_moving_block_declaration_must_name_a_fixed_or_derived_length() -> None:
    payload = payload_copy()
    payload["inference"]["test"] = "none"
    payload["inference"]["bootstrap"] = {
        "kind": "moving_block",
        "block_length_method": "floor_cube_root",
        "block_length": 4,
    }
    assert any("block_length must be null" in item for item in _errors(payload))
    payload["inference"]["bootstrap"] = {
        "kind": "moving_block",
        "block_length_method": "fixed",
        "block_length": None,
    }
    assert any("fixed block_length" in item for item in _errors(payload))
    payload["inference"]["bootstrap"] = {
        "kind": "moving_block",
        "block_length_method": "floor_cube_root",
        "block_length": None,
    }
    assert _validate(payload, known_study_ids={SYNTHETIC_STUDY_ID}).alpha == 0.05


def test_matched_fields_must_cover_every_shared_condition() -> None:
    payload = payload_copy()
    payload["matched_fields"] = payload["matched_fields"][1:]
    assert any("omit shared conditions" in item for item in _errors(payload))
    payload = payload_copy()
    payload["intervention_field"] = "unlisted_sha256"
    assert any("intervention_field must be one of" in item for item in _errors(payload))


def test_folds_enforce_purge_horizon_chronology_and_reporting_separation() -> None:
    payload = payload_copy()
    payload["folds"]["purge_bars"] = 5
    payload["folds"]["label_horizon_bars"] = 10
    assert any("include the label horizon" in item for item in _errors(payload))

    payload = payload_copy()
    windows = payload["folds"]["test_windows"]
    windows[1]["test"] = {"start": "2025-03-01", "end": "2025-06-30"}
    assert any("overlaps or precedes" in item for item in _errors(payload))

    payload = payload_copy()
    payload["folds"]["test_windows"][0]["test"] = {"start": "2025-07-10", "end": "2025-07-20"}
    assert any("overlaps the reporting window" in item for item in _errors(payload))

    payload = payload_copy()
    payload["folds"]["test_windows"][0]["train"] = {"start": "2024-01-01", "end": "2025-02-01"}
    assert any("must end before its test window" in item for item in _errors(payload))


def test_budget_unit_and_environment_count_are_checked() -> None:
    payload = payload_copy()
    payload["budget"]["unit"] = "raw_fps"
    payload["budget"]["n_envs"] = 0
    violations = _errors(payload)
    assert any("budget.unit must be" in item for item in violations)
    assert any("n_envs must be a positive integer" in item for item in violations)


def test_selection_windows_must_not_overlap_each_other_reporting_or_exposed_period() -> None:
    payload = payload_copy()
    payload["selection"]["windows"][1]["start"] = "2024-06-30"
    assert any("must not overlap" in item for item in _errors(payload))

    payload = payload_copy()
    payload["selection"]["windows"][1] = {
        "role": "validation",
        "start": "2026-02-01",
        "end": "2026-03-01",
    }
    violations = _errors(payload)
    assert any("frozen exposed report period" in item for item in violations)


def test_exposed_report_period_is_recorded_as_exposed_and_never_selectable() -> None:
    exposed = frozen_exposed_window()
    payload = payload_copy()
    payload["reporting_window"] = {
        "role": "exposed_report_only",
        "start": exposed.start.isoformat(),
        "end": exposed.end.isoformat(),
        "selectable": False,
        "prior_exposure": True,
        "used_for_selection": False,
    }
    design = _validate(payload)
    assert design.reporting_window.role == "exposed_report_only"
    assert design.reporting_window.start == exposed.start

    payload["reporting_window"]["prior_exposure"] = False
    payload["reporting_window"]["selectable"] = True
    violations = _errors(payload)
    assert any("prior_exposure true" in item for item in violations)
    assert any("must not be selectable" in item for item in violations)

    payload["reporting_window"]["selectable"] = False
    payload["reporting_window"]["prior_exposure"] = True
    payload["reporting_window"]["end"] = "2026-10-01"
    assert any("must equal the frozen exposed" in item for item in _errors(payload))


def test_untouched_confirmation_requires_attestation_and_no_prior_exposure() -> None:
    payload = payload_copy()
    payload["reporting_window"] = {
        "role": "locked_final",
        "start": "2025-07-01",
        "end": "2025-12-31",
        "prior_exposure": True,
        "used_for_selection": False,
    }
    violations = _errors(payload)
    assert any("prior_exposure false" in item for item in violations)
    assert any("untouched_attestation" in item for item in violations)


def test_non_exposed_reporting_window_may_not_overlap_the_exposed_period() -> None:
    payload = payload_copy()
    payload["reporting_window"] = {
        "role": "development_report",
        "start": "2026-03-01",
        "end": "2026-04-01",
        "used_for_selection": False,
    }
    assert any("must not overlap the frozen exposed" in item for item in _errors(payload))


def test_attestation_and_schema_are_required() -> None:
    payload = payload_copy()
    payload["attestation"]["outcome_access_before_freeze"] = True
    assert any("outcome_access_before_freeze" in item for item in _errors(payload))


def test_selection_log_passes_when_no_selection_touches_the_exposed_period() -> None:
    events = [
        DataUseEvent("fit-2024", "fit", date(2024, 1, 1), date(2024, 12, 31)),
        DataUseEvent("select-2025", "select", date(2025, 1, 1), date(2025, 6, 30)),
        DataUseEvent("report-2025h2", "report", date(2025, 7, 1), date(2025, 12, 31)),
    ]
    log = _log(events)
    assert log.locked_window_excluded is True
    assert [entry.allowed for entry in log.entries] == [True, True, True]
    assert all(not entry.overlaps_exposed for entry in log.entries)
    assert log.exposed_window == DateWindow(
        "exposed_report_only", date(2026, 1, 1), date(2026, 10, 16)
    )
    assert len(log.log_sha256) == 64
    assert _log(events).log_sha256 == log.log_sha256


@pytest.mark.parametrize(
    ("purpose", "start", "end"),
    [
        ("select", date(2026, 2, 1), date(2026, 2, 28)),
        ("fit", date(2025, 12, 20), date(2026, 1, 5)),
        ("diagnose", date(2026, 10, 1), date(2026, 11, 1)),
    ],
)
def test_selection_use_overlapping_the_exposed_period_is_refused(
    purpose: str, start: date, end: date
) -> None:
    events = [DataUseEvent("bad-use", purpose, start, end)]
    with pytest.raises(LockedWindowSelectionError, match="bad-use"):
        _log(events)


def test_report_use_of_the_exposed_period_is_logged_as_allowed_but_flagged() -> None:
    events = [DataUseEvent("final-report", "report", date(2026, 1, 1), date(2026, 10, 16))]
    log = _log(events)
    assert log.entries[0].overlaps_exposed is True
    assert log.entries[0].allowed is True
    assert log.locked_window_excluded is True


def test_selection_log_rejects_unknown_purpose_and_inverted_window() -> None:
    with pytest.raises(ValueError, match="unknown data-use purpose"):
        _log([DataUseEvent("x", "tune", date(2024, 1, 1), date(2024, 1, 2))])
    with pytest.raises(ValueError, match="starts after it ends"):
        _log([DataUseEvent("x", "fit", date(2024, 2, 1), date(2024, 1, 2))])
