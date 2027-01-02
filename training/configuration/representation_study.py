"""Validation for the additive representation study contract."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from omegaconf import OmegaConf

from training.configuration.research_protocol import (
    EXPECTED_TIMEFRAMES,
    frozen_period,
    load_research_protocol,
)

STUDY_SCHEMA_VERSION = "representation-study-v2"
PAYLOAD_SCHEMA = "aalto.representation_paired_seed_metrics.v3"
EXPECTED_SEEDS = (42, 43, 44, 45, 46, 47)
LOCAL_TIMEZONE = "Europe/Helsinki"
LOCAL_ZONE = ZoneInfo(LOCAL_TIMEZONE)


def representation_period(name: str) -> tuple[str, str]:
    """Return the frozen representation-study ``(start, end_inclusive)`` for a period name.

    Args:
        name: ``development`` or ``exposed_report_only``.

    Returns:
        The interval declared in the frozen-period registry.
    """
    return frozen_period("representation_study", name)


VALID_ECONOMIC_OUTCOMES = frozenset(
    {
        "completed_without_breach",
        "completed_after_hard_breach",
        "completed_after_liquidation",
    }
)
SCIENTIFIC_INVALID_REASONS = frozenset(
    {
        "corrupt_ledger",
        "unreconstructable_equity",
        "missing_quote_provenance",
        "incomplete_evaluation",
    }
)
EQUAL_FIELDS = (
    "dataset_sha256",
    "split_id",
    "features_sha256",
    "reward_sha256",
    "risk_sha256",
    "costs_sha256",
    "execution_sha256",
    "timesteps",
    "seed",
    "initial_capital",
    "model_settings_sha256",
    "evaluation_cohort_sha256",
    "decision_cohort_sha256",
    "evaluation_start",
    "evaluation_end",
    "candidate_opportunities_sha256",
    "legal_masks_sha256",
    "action_schema_sha256",
    "common_policy_contract_sha256",
    "source_identity_sha256",
)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    """Return a configuration value as a mapping, rejecting any other type.

    Args:
        value: Candidate value to validate.
        name: Field name included in the validation error.

    Returns:
        The validated mapping.

    Raises:
        ValueError: When ``value`` is not a mapping.
    """
    if isinstance(value, Mapping):
        return value
    raise ValueError(f"{name} must be a mapping")


def parse_local_row_timestamp(value: Any, name: str) -> datetime:
    """Parse a canonical minute-row timestamp expressed in Europe/Helsinki local time.

    Args:
        value: ISO-8601 timestamp string.
        name: Field name included in the validation error.

    Returns:
        The timezone-aware minute timestamp.

    Raises:
        ValueError: When the value is not an ISO-8601 string, carries no timezone, or is not at minute precision in local time.
    """
    if not isinstance(value, str):
        raise ValueError(f"{name} must be an ISO-8601 timestamp string")
    canonical = value.replace(" ", "T", 1) if "T" not in value else value
    try:
        timestamp = datetime.fromisoformat(canonical)
    except ValueError as error:
        raise ValueError(f"{name} must be an ISO-8601 timestamp string") from error
    if timestamp.tzinfo is None:
        raise ValueError(f"{name} must use canonical Europe/Helsinki minute precision")
    local_timestamp = timestamp.astimezone(LOCAL_ZONE)
    if (
        local_timestamp.replace(tzinfo=None) != timestamp.replace(tzinfo=None)
        or local_timestamp.utcoffset() != timestamp.utcoffset()
        or timestamp.second != 0
        or timestamp.microsecond != 0
        or timestamp.isoformat(timespec="seconds") != canonical
    ):
        raise ValueError(f"{name} must use canonical Europe/Helsinki minute precision")
    return timestamp


def load_representation_study(path: str | Path) -> dict[str, Any]:
    """Load the versioned representation study from YAML and validate its frozen contract.

    Args:
        path: YAML study configuration path.

    Returns:
        The validated study mapping.

    Raises:
        ValueError: When the root is not a mapping or the contract fails validation.
    """
    raw = OmegaConf.to_container(OmegaConf.load(Path(path)), resolve=True)
    if not isinstance(raw, Mapping):
        raise ValueError("representation study root must be a mapping")
    study = dict(raw)
    validate_representation_study(study)
    return study


def validate_representation_study(study: Mapping[str, Any]) -> None:
    """Reject any change to the registered contrast, reference protocol, or scope of the representation study.

    Args:
        study: Representation study configuration to validate.

    Raises:
        ValueError: When the arms, seeds, periods, timezone, reference protocol, outcome sets, or shared-contract fields differ
            from the registered values.
    """
    if study.get("schema_version") != STUDY_SCHEMA_VERSION:
        raise ValueError("unsupported representation study schema version")

    primary = _mapping(study.get("primary"), "primary")
    if primary != {
        "contrast": "C_minus_B",
        "metric": "net_return_initial_equity_pct",
        "survival_co_outcome": "hard_risk_survival",
        "selection_exposure": "development",
        "uncertainty": "paired_seed_sign_flip_and_bootstrap",
        "sign_flip_alternative": "two-sided",
        "bootstrap_draws": 10000,
        "rng_seed": 42,
    }:
        raise ValueError("primary representation estimand differs from the registered C−B contract")

    q0 = _mapping(study.get("q0"), "q0")
    if q0 != {
        "protocol_path": "config/research/prospective_research_protocol.yaml",
        "payload_schema": "aalto.paired_seed_metrics.v2",
        "question": "survival_and_net_value_against_always_no_trade",
    }:
        raise ValueError("Q0 must reference the frozen survival-versus-flat protocol")
    repo_root = Path(__file__).resolve().parents[2]
    q0_protocol = load_research_protocol(repo_root / str(q0["protocol_path"]))
    if q0_protocol.get("schema_version") != "research-execution-protocol-v2":
        raise ValueError("Q0 reference must remain research-execution-protocol-v2")

    arms = _mapping(study.get("arms"), "arms")
    expected_arms = {
        "B": {
            "config_path": "config/research/mtf_shared_opportunities_m1_history.yaml",
            "history_availability": "masked",
        },
        "C": {
            "config_path": "config/research/mtf_shared_opportunities_with_history.yaml",
            "history_availability": "completed_htf",
        },
    }
    if dict(arms) != expected_arms:
        raise ValueError("registered representation arms or history treatment differ")

    replication = _mapping(study.get("replication"), "replication")
    if tuple(replication.get("seeds", ())) != EXPECTED_SEEDS:
        raise ValueError("representation study seeds must be exactly 42..47")
    if replication.get("minimum_valid_pairs_for_inference") != len(EXPECTED_SEEDS):
        raise ValueError("representation inference requires all six valid seed pairs")

    periods = _mapping(study.get("periods"), "periods")
    if periods.get("timezone") != LOCAL_TIMEZONE:
        raise ValueError("representation study must use Europe/Helsinki local time")
    development = _mapping(periods.get("development"), "periods.development")
    exposed = _mapping(periods.get("exposed_report_only"), "periods.exposed_report_only")
    if (development.get("start"), development.get("end_inclusive")) != representation_period(
        "development"
    ):
        raise ValueError("development period differs from the registered interval")
    if (exposed.get("start"), exposed.get("end_inclusive")) != representation_period(
        "exposed_report_only"
    ):
        raise ValueError("exposed report period differs from the registered interval")
    if exposed.get("selectable") is not False:
        raise ValueError("exposed report period must not be selectable")

    outcomes = _mapping(study.get("outcomes"), "outcomes")
    if frozenset(outcomes.get("valid_economic", ())) != VALID_ECONOMIC_OUTCOMES:
        raise ValueError("registered economic outcome set differs")
    if outcomes.get("hard_risk_gate_consistency") != {
        "completed_without_breach": "must_pass",
        "completed_after_hard_breach": "must_fail",
        "completed_after_liquidation": "preserve_observed_boolean",
    }:
        raise ValueError("economic outcome hard-risk consistency differs")
    if frozenset(outcomes.get("scientific_invalid_reasons", ())) != SCIENTIFIC_INVALID_REASONS:
        raise ValueError("registered scientific-invalid reasons differ")

    matching = _mapping(study.get("matching"), "matching")
    if tuple(matching.get("equal_fields", ())) != EQUAL_FIELDS:
        raise ValueError("B/C shared-contract equality fields differ")
    if matching.get("intervention_field") != "environment_sha256":
        raise ValueError("history availability must be the only intervention")
    if matching.get("history_field") != "history_availability":
        raise ValueError("history availability field differs")


__all__ = [
    "EQUAL_FIELDS",
    "EXPECTED_SEEDS",
    "EXPECTED_TIMEFRAMES",
    "representation_period",
    "LOCAL_ZONE",
    "LOCAL_TIMEZONE",
    "PAYLOAD_SCHEMA",
    "SCIENTIFIC_INVALID_REASONS",
    "STUDY_SCHEMA_VERSION",
    "VALID_ECONOMIC_OUTCOMES",
    "load_representation_study",
    "parse_local_row_timestamp",
    "validate_representation_study",
]
