#!/usr/bin/env python3
"""Verify a checkpoint report against its exported raw artifacts and action-mode provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from typing import Any, cast

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from configuration.paths import repository_root
from evaluation import calculate_metrics, evaluation_periods_per_year
from evaluation.metrics.performance import METRIC_DEFINITION_VERSION
from evaluation.reporting.account_state_trace_reconciliation import (
    reconcile_account_state_trace,
)
from evaluation.reporting.cost_decomposition import decompose_fill_costs
from evaluation.reporting.trade_event_export import _fill_events, _position_summaries
from trading.risk import (
    RISK_BREACH_EVENT_SCHEMA_V1,
    RISK_BREACH_EVENT_SCHEMA_V2,
    RISK_DAILY_PNL_BASIS_FTMO_MIDNIGHT,
    RISK_DAILY_PNL_BASIS_LEGACY_GROSS_LOSSES,
    RISK_DAILY_PNL_BASIS_SESSION_EQUITY,
)

_SPLITS = ("training", "testing")
_ROOT = repository_root(__file__)
_BREACH_EVENT_COLUMNS_V1 = (
    "schema_version",
    "time",
    "detection_time",
    "trade_event_count",
    "session_id",
    "reason",
    "equity",
    "fill_time",
)
_BREACH_EVENT_COLUMNS_V2 = (
    *_BREACH_EVENT_COLUMNS_V1[:-1],
    "daily_loss",
    "daily_pnl_basis",
    "fill_time",
)
_PARITY_COMPARISONS = {
    "equity",
    "trades",
    "account",
    "breaches",
    "breach_events",
    "n_sessions",
    "n_breach_sessions",
    "n_sessions_with_trades",
    "n_sessions_skipped",
    "days_traded",
    "survived_full_year",
    "completed_data_split",
    "episode_end_reason",
    "reward_sum",
    "reward_attribution",
    "n_steps",
    "exposure_bars",
    "exposure_fraction",
    "exposure_measure",
    "fail_time",
    "max_trailing_dd",
    "action_counts",
    "entry_diag",
    "entry_state_diagnostics",
    "aggregate_metrics",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file that must contain an object.

    Raises:
        ValueError: If the value is not a JSON object.
    """
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _deleted_dirty_source_record(
    item: dict[str, Any], head: str, *, repo_root: Path = _ROOT
) -> dict[str, str] | None:
    """Identify a deleted dirty path by its immutable Git blob at recorded HEAD."""
    relative = item.get("path")
    if not isinstance(relative, str) or not relative:
        return None
    repo_path = PurePosixPath(relative)
    if repo_path.is_absolute() or ".." in repo_path.parts:
        return None
    current_path = repo_root.joinpath(*repo_path.parts)
    if current_path.exists():
        return None
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{head}:{repo_path.as_posix()}"],
            cwd=repo_root,
            capture_output=True,
            check=False,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    blob_oid = result.stdout.strip()
    if result.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40,64}", blob_oid):
        return None
    return {
        "path": repo_path.as_posix(),
        "base_commit": head,
        "base_blob_oid": blob_oid,
        "disposition": "deleted_from_recorded_head",
    }


def _same_resolved_config(left: DictConfig, right: DictConfig) -> bool:
    """Compare saved source and reanalysis configs after resolving OmegaConf values."""
    try:
        return OmegaConf.to_container(left, resolve=True) == OmegaConf.to_container(
            right, resolve=True
        )
    except (TypeError, ValueError):
        return False


def _same_number(actual: Any, expected: Any) -> bool:
    if actual is None or expected is None:
        return actual is expected
    if (
        not isinstance(actual, (int, float))
        or isinstance(actual, bool)
        or not isinstance(expected, (int, float))
        or isinstance(expected, bool)
    ):
        return False
    try:
        left, right = float(actual), float(expected)
    except (OverflowError, TypeError, ValueError):
        return False
    if math.isnan(left) and math.isnan(right):
        return True
    if math.isinf(left) or math.isinf(right):
        return left == right
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-8)


def _same_report_value(actual: Any, expected: Any) -> bool:
    """Compare JSON report structures while tolerating CSV float round-trips."""
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(_same_report_value(actual[key], value) for key, value in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(
                _same_report_value(left, right)
                for left, right in zip(actual, expected, strict=False)
            )
        )
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return _same_number(actual, expected)
    return type(actual) is type(expected) and actual == expected


def _is_nonnegative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _policy_action_mode_errors(manifest: dict[str, Any]) -> list[str]:
    mode = manifest.get("policy_action_mode")
    if mode not in {"deterministic", "stochastic"}:
        return ["policy action mode is missing or invalid"]
    if mode == "stochastic" and not _is_nonnegative_int(manifest.get("seed")):
        return ["stochastic policy actions are missing a reproducible RNG seed"]
    return []


def _is_finite_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _daily_loss_is_session_scoped(diagnostics: dict[str, Any]) -> bool:
    """Resolve daily-breach scope, retaining the historical rollout default."""
    value = diagnostics.get("daily_loss_is_session_scoped")
    if isinstance(value, bool):
        return value
    # Older checkpoint reanalysis files predate the explicit field. The
    # trained-policy replay path has always used non-episodic rollouts; only
    # repeated-payout mode turns a daily breach into a terminal failure.
    return str(diagnostics.get("trading_policy_mode", "legacy")) != "repeated_payout"


def _hard_breach_events(
    breach_events: pd.DataFrame, *, daily_loss_is_session_scoped: bool
) -> pd.DataFrame:
    """Return the breaches that determine split survival and ``fail_time``."""
    if not daily_loss_is_session_scoped or breach_events.empty:
        return breach_events
    return breach_events.loc[breach_events["reason"].astype(str) != "daily_loss"]


def _constraint_cost_errors(split_dir: Path, diagnostics: dict[str, Any]) -> list[str]:
    """Reconcile supported constraint-cost summaries against their per-step rows."""
    errors: list[str] = []
    artifact_path = split_dir / "constraint_costs.csv"
    summary = diagnostics.get("constraint_cost_summary")
    if summary is None:
        if artifact_path.exists():
            errors.append(f"{split_dir.name}: constraint_costs.csv lacks a summary record")
        return errors
    if not isinstance(summary, dict):
        return [f"{split_dir.name}: constraint_cost_summary must be an object"]
    schema_contracts = {
        "discounted_constraint_cost_v1": (
            "per_step_max_of_normalized_daily_max_loss_trailing_costs_and_breach_indicator",
            "max_of_original_normalized_constraint_units",
        ),
        "max_loss_fraction_constraint_cost_v1": (
            "per_step_max_limit_increase_normalized_to_max_loss_limit_and_breach_indicator",
            "fraction_of_max_loss_limit",
        ),
        # Retain read compatibility with reports written before the schema was
        # named for its cost definition instead of its research phase.
        "q5_discounted_constraint_cost_v1": (
            "per_step_max_of_normalized_daily_max_loss_trailing_costs_and_breach_indicator",
            "max_of_original_normalized_constraint_units",
        ),
        "q5_max_loss_fraction_cost_v1": (
            "per_step_max_limit_increase_normalized_to_max_loss_limit_and_breach_indicator",
            "fraction_of_max_loss_limit",
        ),
    }
    schema_id = summary.get("schema")
    schema_contract = schema_contracts.get(schema_id) if isinstance(schema_id, str) else None
    if schema_contract is None:
        errors.append(f"{split_dir.name}: constraint-cost schema is unsupported")
    elif summary.get("definition") != schema_contract[0]:
        errors.append(f"{split_dir.name}: constraint-cost definition is unsupported")
    if schema_contract is not None and summary.get("cost_unit") != schema_contract[1]:
        errors.append(f"{split_dir.name}: constraint-cost unit does not match its schema")
    if not artifact_path.is_file():
        return [f"{split_dir.name}: constraint_costs.csv is missing"]

    frame = pd.read_csv(artifact_path)
    columns = [
        "step",
        "time",
        "discount_factor",
        "daily_cost",
        "max_loss_cost",
        "trailing_cost",
        "breach_indicator",
        "step_cost",
        "discounted_step_cost",
    ]
    if list(frame.columns) != columns:
        return [f"{split_dir.name}: constraint_costs.csv has an unexpected schema"]
    expected_steps = diagnostics.get("n_steps")
    if len(frame) != expected_steps or summary.get("n_steps") != expected_steps:
        errors.append(f"{split_dir.name}: constraint cost row count differs from n_steps")
    if frame["time"].isna().any() or frame["time"].astype(str).str.len().eq(0).any():
        errors.append(f"{split_dir.name}: constraint-cost timestamps are missing")

    numeric_columns = [key for key in columns if key != "time"]
    numeric = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        return [*errors, f"{split_dir.name}: constraint-cost rows contain non-finite values"]
    if (numeric[numeric_columns[2:]] < 0.0).any().any():
        errors.append(f"{split_dir.name}: constraint-cost values must be nonnegative")
    if not numeric["step"].eq(np.arange(1, len(frame) + 1)).all():
        errors.append(f"{split_dir.name}: constraint-cost step sequence is invalid")

    gamma = summary.get("discount_gamma")
    gamma_number = (
        float(gamma) if isinstance(gamma, (int, float)) and not isinstance(gamma, bool) else None
    )
    if gamma_number is None or not math.isfinite(gamma_number) or not 0.0 < gamma_number <= 1.0:
        return [*errors, f"{split_dir.name}: constraint-cost discount gamma is invalid"]
    expected_discount = np.power(gamma_number, np.arange(len(frame), dtype=float))
    if not np.allclose(numeric["discount_factor"], expected_discount, rtol=1e-10, atol=1e-12):
        errors.append(f"{split_dir.name}: constraint-cost discount factors do not reconcile")
    expected_step_cost = numeric[
        ["daily_cost", "max_loss_cost", "trailing_cost", "breach_indicator"]
    ].max(axis=1)
    if not np.allclose(numeric["step_cost"], expected_step_cost, rtol=1e-10, atol=1e-12):
        errors.append(f"{split_dir.name}: per-step constraint cost does not reconcile")
    expected_discounted_cost = numeric["step_cost"] * numeric["discount_factor"]
    if not np.allclose(
        numeric["discounted_step_cost"], expected_discounted_cost, rtol=1e-10, atol=1e-12
    ):
        errors.append(f"{split_dir.name}: discounted per-step cost does not reconcile")
    for key, column in (
        ("undiscounted_total", "step_cost"),
        ("discounted_total", "discounted_step_cost"),
    ):
        if not _same_number(summary.get(key), float(numeric[column].sum())):
            errors.append(f"{split_dir.name}: constraint-cost {key} does not reconcile")
    components = summary.get("components")
    if not isinstance(components, dict):
        errors.append(f"{split_dir.name}: constraint-cost component summary is missing")
    else:
        for key in ("daily_cost", "max_loss_cost", "trailing_cost"):
            component = components.get(key)
            if not isinstance(component, dict):
                errors.append(f"{split_dir.name}: constraint-cost component {key} is missing")
                continue
            for total_key, actual in (
                ("undiscounted_total", float(numeric[key].sum())),
                (
                    "discounted_total",
                    float((numeric[key] * numeric["discount_factor"]).sum()),
                ),
            ):
                if not _same_number(component.get(total_key), actual):
                    errors.append(
                        f"{split_dir.name}: constraint-cost {key} {total_key} does not reconcile"
                    )
    return errors


def verify_split(
    split_dir: Path,
    *,
    initial_balance: float,
    periods_per_year: int,
) -> list[str]:
    """Recompute a split's metrics and check its raw fill/position diagnostics.

    Args:
        split_dir: Split artifact directory. It must contain ``equity.csv``, ``trades.csv``, ``fills.csv``, ``positions.csv``, ``breach_events.csv``, ``metrics.json``, ``evaluation_diagnostics.json``, and ``session_activity.json``.
        initial_balance: Starting account balance, in account currency, used to recompute the metrics and to check the initial balance recorded in the artifacts.
        periods_per_year: Annualization periods per year used to recompute the metrics. It must match the recorded metric protocol.

    Returns:
        List of error strings. The list is empty when every check passes. A missing artifact, a missing equity column, or missing diagnostics returns early with a single error.
    """
    errors: list[str] = []
    required = (
        "equity.csv",
        "trades.csv",
        "fills.csv",
        "positions.csv",
        "breach_events.csv",
        "metrics.json",
        "evaluation_diagnostics.json",
        "session_activity.json",
    )
    missing = [name for name in required if not (split_dir / name).is_file()]
    if missing:
        return [f"{split_dir.name}: missing required artifacts {missing}"]

    equity_frame = pd.read_csv(split_dir / "equity.csv", index_col=0)
    if "equity" not in equity_frame.columns:
        return [f"{split_dir.name}: equity.csv must contain an equity column"]
    equity = pd.to_numeric(equity_frame["equity"], errors="coerce")
    trades = pd.read_csv(split_dir / "trades.csv")
    fills = pd.read_csv(split_dir / "fills.csv")
    positions = pd.read_csv(split_dir / "positions.csv")
    breach_events = pd.read_csv(split_dir / "breach_events.csv")
    metrics_report = _read_json(split_dir / "metrics.json")
    diagnostics = _read_json(split_dir / "evaluation_diagnostics.json")
    session_activity = _read_json(split_dir / "session_activity.json")
    breach_event_ledger_supplied = diagnostics.get("breach_event_ledger_supplied")
    if not isinstance(breach_event_ledger_supplied, bool):
        errors.append(f"{split_dir.name}: breach_event_ledger_supplied must be a boolean")
    breach_events_for_reconciliation = (
        breach_events if breach_event_ledger_supplied is True else None
    )
    account_trace_path = split_dir / "account_state_trace.csv"
    trace_complete = diagnostics.get("account_state_trace_complete") is True
    if trace_complete and not account_trace_path.is_file():
        errors.append(f"{split_dir.name}: complete account trace is declared but its CSV is absent")
    account_trace = (
        pd.read_csv(account_trace_path) if trace_complete and account_trace_path.is_file() else None
    )
    if trace_complete and account_trace is not None:
        declared_trace_rows = diagnostics.get("account_state_trace_rows")
        if not _is_nonnegative_int(declared_trace_rows) or declared_trace_rows != len(
            account_trace
        ):
            errors.append(f"{split_dir.name}: account trace row count does not match diagnostics")
    account_reconciliation_path = split_dir / "account_state_reconciliation.json"
    if trace_complete:
        if not account_reconciliation_path.is_file():
            errors.append(
                f"{split_dir.name}: complete account trace lacks account_state_reconciliation.json"
            )
        elif account_trace is not None:
            reported_account_reconciliation = _read_json(account_reconciliation_path)
            recomputed_account_reconciliation = reconcile_account_state_trace(
                account_trace,
                trades,
                breach_events=breach_events_for_reconciliation,
            )
            if not _same_report_value(
                reported_account_reconciliation, recomputed_account_reconciliation
            ):
                errors.append(
                    f"{split_dir.name}: account state reconciliation does not reproduce "
                    "from exported trace and trade events"
                )
            reconciliation_status = recomputed_account_reconciliation.get("status")
            if breach_event_ledger_supplied is True:
                if reconciliation_status != "matched":
                    errors.append(f"{split_dir.name}: account state reconciliation is not matched")
            elif breach_event_ledger_supplied is False:
                incomplete_reasons = recomputed_account_reconciliation.get("incomplete_reasons", [])
                if (
                    reconciliation_status != "incomplete"
                    or not isinstance(incomplete_reasons, list)
                    or "breach_event_ledger_not_supplied" not in incomplete_reasons
                ):
                    errors.append(
                        f"{split_dir.name}: account reconciliation does not preserve missing "
                        "breach-event provenance"
                    )
            expected_checks = recomputed_account_reconciliation.get("checks", {})
            expected_check_count = (
                sum(expected_checks.values()) if isinstance(expected_checks, dict) else -1
            )
            if diagnostics.get("account_state_reconciliation_status") != (
                recomputed_account_reconciliation.get("status")
            ):
                errors.append(
                    f"{split_dir.name}: account reconciliation status differs from diagnostics"
                )
            if (
                not _is_nonnegative_int(diagnostics.get("account_state_reconciliation_checks"))
                or diagnostics.get("account_state_reconciliation_checks") != expected_check_count
            ):
                errors.append(
                    f"{split_dir.name}: account reconciliation check count differs from diagnostics"
                )
            if diagnostics.get("account_state_reconciliation_failures") != (
                recomputed_account_reconciliation.get("failure_count")
            ):
                errors.append(
                    f"{split_dir.name}: account reconciliation failure count differs from diagnostics"
                )
            if not _same_report_value(
                diagnostics.get("fill_cost_provenance"),
                recomputed_account_reconciliation.get("fill_cost_provenance"),
            ):
                errors.append(
                    f"{split_dir.name}: fill-cost provenance summary differs from diagnostics"
                )

    required_diagnostics = {
        "n_steps",
        "exposure_bars",
        "exposure_fraction",
        "exposure_measure",
        "n_sessions",
        "n_breach_sessions",
        "breach_event_ledger_supplied",
        "survived_full_year",
        "completed_data_split",
        "episode_end_reason",
        "fail_time",
        "action_counts",
        "execution_event_count",
        "fill_quote_source_event_count",
        "fill_quote_source_counts",
        "position_record_count",
        "identified_position_count",
        "unidentified_position_event_count",
    }
    missing_diagnostics = sorted(required_diagnostics.difference(diagnostics))
    if missing_diagnostics:
        return [f"{split_dir.name}: diagnostics missing {missing_diagnostics}"]

    for key in (
        "n_steps",
        "exposure_bars",
        "n_sessions",
        "n_breach_sessions",
        "execution_event_count",
        "fill_quote_source_event_count",
        "position_record_count",
        "identified_position_count",
        "unidentified_position_event_count",
    ):
        if not _is_nonnegative_int(diagnostics[key]):
            errors.append(f"{split_dir.name}: diagnostics {key} must be a nonnegative integer")
    for key in ("n_steps", "n_sessions"):
        if _is_nonnegative_int(diagnostics[key]) and diagnostics[key] == 0:
            errors.append(f"{split_dir.name}: diagnostics {key} must be positive")
    if (
        _is_nonnegative_int(diagnostics["n_breach_sessions"])
        and _is_nonnegative_int(diagnostics["n_sessions"])
        and diagnostics["n_breach_sessions"] > diagnostics["n_sessions"]
    ):
        errors.append(f"{split_dir.name}: breach-session count exceeds session count")
    if not isinstance(diagnostics["survived_full_year"], bool):
        errors.append(f"{split_dir.name}: survived_full_year must be a boolean")
    if not isinstance(diagnostics["completed_data_split"], bool):
        errors.append(f"{split_dir.name}: completed_data_split must be a boolean")
    if (
        not isinstance(diagnostics["episode_end_reason"], str)
        or not diagnostics["episode_end_reason"]
    ):
        errors.append(f"{split_dir.name}: episode_end_reason must be a non-empty string")
    elif diagnostics["episode_end_reason"] not in {
        "data_end",
        "max_episode_steps",
        "risk_breach",
        "terminated",
        "truncated",
    }:
        errors.append(f"{split_dir.name}: episode_end_reason is not recognized")
    if (
        isinstance(diagnostics["completed_data_split"], bool)
        and isinstance(diagnostics["episode_end_reason"], str)
        and diagnostics["completed_data_split"] != (diagnostics["episode_end_reason"] == "data_end")
    ):
        errors.append(f"{split_dir.name}: split-completion flag disagrees with end reason")
    if diagnostics["fail_time"] is not None and not isinstance(diagnostics["fail_time"], str):
        errors.append(f"{split_dir.name}: fail_time must be null or a string")
    hard_events = breach_events
    breach_event_columns = tuple(breach_events.columns)
    if breach_event_columns not in {_BREACH_EVENT_COLUMNS_V1, _BREACH_EVENT_COLUMNS_V2}:
        errors.append(f"{split_dir.name}: breach_events.csv has an unexpected schema")
    else:
        expected_fail_time = None
        if not breach_events.empty:
            expected_schema = (
                RISK_BREACH_EVENT_SCHEMA_V2
                if breach_event_columns == _BREACH_EVENT_COLUMNS_V2
                else RISK_BREACH_EVENT_SCHEMA_V1
            )
            if not breach_events["schema_version"].eq(expected_schema).all():
                errors.append(
                    f"{split_dir.name}: breach event schema_version disagrees with its columns"
                )
            if expected_schema == RISK_BREACH_EVENT_SCHEMA_V2:
                daily_loss = pd.to_numeric(breach_events["daily_loss"], errors="coerce")
                if daily_loss.isna().any() or not daily_loss.map(math.isfinite).all():
                    errors.append(f"{split_dir.name}: breach event daily_loss is not finite")
                allowed_bases = {
                    RISK_DAILY_PNL_BASIS_SESSION_EQUITY,
                    RISK_DAILY_PNL_BASIS_LEGACY_GROSS_LOSSES,
                    RISK_DAILY_PNL_BASIS_FTMO_MIDNIGHT,
                }
                if not breach_events["daily_pnl_basis"].isin(allowed_bases).all():
                    errors.append(f"{split_dir.name}: breach event daily_pnl_basis is unsupported")
        if breach_event_ledger_supplied is False and not breach_events.empty:
            errors.append(
                f"{split_dir.name}: breach_events.csv contains rows although no breach-event "
                "ledger was supplied"
            )
        if breach_event_ledger_supplied is True:
            if not breach_events.empty:
                if breach_events["session_id"].isna().any():
                    errors.append(f"{split_dir.name}: breach event is missing session_id")
                if (
                    breach_events["reason"].isna().any()
                    or (breach_events["reason"].astype(str).str.len() == 0).any()
                ):
                    errors.append(f"{split_dir.name}: breach event is missing reason")
                event_equity = pd.to_numeric(breach_events["equity"], errors="coerce")
                if event_equity.isna().any() or not event_equity.map(math.isfinite).all():
                    errors.append(f"{split_dir.name}: breach event equity is not finite")
                scope_value = diagnostics.get("daily_loss_is_session_scoped")
                if scope_value is not None and not isinstance(scope_value, bool):
                    errors.append("daily_loss_is_session_scoped must be a boolean when present")
                hard_events = _hard_breach_events(
                    breach_events,
                    daily_loss_is_session_scoped=_daily_loss_is_session_scoped(diagnostics),
                )
                expected_fail_time = (
                    str(hard_events.iloc[0]["time"]) if not hard_events.empty else None
                )
            if diagnostics["fail_time"] != expected_fail_time:
                errors.append(f"{split_dir.name}: fail_time differs from first hard breach event")
    if breach_event_ledger_supplied is True:
        expected_survival = hard_events.empty and diagnostics["completed_data_split"]
        if diagnostics["survived_full_year"] != expected_survival:
            errors.append(
                f"{split_dir.name}: survival flag disagrees with breach events and split completion"
            )
        if (diagnostics["fail_time"] is None) != hard_events.empty:
            errors.append(f"{split_dir.name}: fail_time presence disagrees with hard breach events")
    action_counts = diagnostics["action_counts"]
    if not isinstance(action_counts, dict) or any(
        not isinstance(key, str) or not _is_nonnegative_int(count)
        for key, count in action_counts.items()
    ):
        errors.append(f"{split_dir.name}: action_counts must map strings to nonnegative integers")
    elif sum(action_counts.values()) != diagnostics["n_steps"]:
        errors.append(f"{split_dir.name}: action counts do not sum to n_steps")
    errors.extend(_constraint_cost_errors(split_dir, diagnostics))
    if errors:
        return errors

    if breach_event_ledger_supplied is True and (
        int(breach_events["session_id"].nunique()) != diagnostics["n_breach_sessions"]
    ):
        errors.append(f"{split_dir.name}: breach-session count does not match breach_events.csv")
    for key in (
        "n_sessions",
        "n_breach_sessions",
        "n_sessions_with_trades",
        "n_sessions_skipped",
    ):
        if key not in session_activity or not _is_nonnegative_int(session_activity[key]):
            errors.append(f"{split_dir.name}: session_activity {key} is invalid")
        elif session_activity[key] != diagnostics.get(key):
            errors.append(f"{split_dir.name}: session_activity {key} differs from diagnostics")
    if (
        _is_nonnegative_int(session_activity.get("n_sessions_with_trades"))
        and _is_nonnegative_int(session_activity.get("n_sessions_skipped"))
        and _is_nonnegative_int(session_activity.get("n_sessions"))
        and session_activity["n_sessions_with_trades"] + session_activity["n_sessions_skipped"]
        != session_activity["n_sessions"]
    ):
        errors.append(f"{split_dir.name}: session activity counts do not sum to n_sessions")
    if errors:
        return errors

    expected_fills = _fill_events(trades)
    expected_positions = _position_summaries(trades)
    if len(fills) != len(expected_fills):
        errors.append(
            f"{split_dir.name}: fills.csv has {len(fills)} rows; "
            f"trades.csv reconstructs {len(expected_fills)}"
        )
    if len(positions) != len(expected_positions):
        errors.append(
            f"{split_dir.name}: positions.csv has {len(positions)} rows; "
            f"trades.csv reconstructs {len(expected_positions)}"
        )
    for name, exported, reconstructed in (
        ("fills.csv", fills, expected_fills),
        ("positions.csv", positions, expected_positions),
    ):
        missing_from_reconstruction = set(exported.columns).difference(reconstructed.columns)
        if missing_from_reconstruction:
            errors.append(
                f"{split_dir.name}: {name} has columns not generated from trades.csv: "
                f"{sorted(missing_from_reconstruction)}"
            )
            continue
        exported_values = exported.reset_index(drop=True).astype(object)
        reconstructed_values = (
            reconstructed.loc[:, exported.columns].reset_index(drop=True).astype(object)
        )
        exported_values = exported_values.where(exported_values.notna(), None)
        reconstructed_values = reconstructed_values.where(reconstructed_values.notna(), None)
        try:
            pd.testing.assert_frame_equal(
                exported_values,
                reconstructed_values,
                check_dtype=False,
                check_exact=False,
                rtol=1e-10,
                atol=1e-8,
            )
        except AssertionError as exc:
            errors.append(f"{split_dir.name}: {name} does not reconcile to trades.csv: {exc}")
    identified_count = (
        int(positions["reconstruction_status"].eq("identified_by_position_id").sum())
        if "reconstruction_status" in positions.columns
        else -1
    )
    unidentified_count = (
        int(
            positions["reconstruction_status"]
            .astype(str)
            .str.startswith("unidentified_event_")
            .sum()
        )
        if "reconstruction_status" in positions.columns
        else -1
    )
    expected_counts = {
        "execution_event_count": len(expected_fills),
        "position_record_count": len(expected_positions),
        "identified_position_count": int(
            expected_positions["reconstruction_status"].eq("identified_by_position_id").sum()
        )
        if not expected_positions.empty
        else 0,
        "unidentified_position_event_count": int(
            expected_positions["reconstruction_status"]
            .astype(str)
            .str.startswith("unidentified_event_")
            .sum()
        )
        if not expected_positions.empty
        else 0,
    }
    actual_counts = {
        "execution_event_count": len(fills),
        "position_record_count": len(positions),
        "identified_position_count": identified_count,
        "unidentified_position_event_count": unidentified_count,
    }
    for key, expected in expected_counts.items():
        if actual_counts[key] != expected or diagnostics.get(key) != expected:
            errors.append(
                f"{split_dir.name}: {key} mismatch "
                f"(diagnostics={diagnostics.get(key)}, artifacts={actual_counts[key]}, "
                f"reconstructed={expected})"
            )

    source_counts = diagnostics.get("fill_quote_source_counts")
    allowed_fill_sources = {
        "tick",
        "bar_open",
        "bar_close",
        "bar_range_level",
        "permitted_session_bar_close",
        "terminal_bar_close",
    }
    if not isinstance(source_counts, dict) or any(
        not isinstance(source, str)
        or source not in allowed_fill_sources
        or not _is_nonnegative_int(count)
        for source, count in (source_counts.items() if isinstance(source_counts, dict) else [])
    ):
        errors.append(
            f"{split_dir.name}: fill_quote_source_counts must map recognized sources to counts"
        )
    elif (
        not _is_nonnegative_int(diagnostics.get("fill_quote_source_event_count"))
        or sum(source_counts.values()) != diagnostics["fill_quote_source_event_count"]
    ):
        errors.append(f"{split_dir.name}: fill quote source counts do not sum to their event count")
    if "fill_quote_source" not in fills.columns:
        errors.append(f"{split_dir.name}: fills.csv is missing fill_quote_source")
    else:
        actual_source_counts = {
            str(source): int(count)
            for source, count in fills["fill_quote_source"]
            .fillna("unknown")
            .astype(str)
            .value_counts()
            .items()
        }
        if actual_source_counts != source_counts:
            errors.append(f"{split_dir.name}: fill quote source counts differ from fills.csv")
    if diagnostics.get("fill_quote_source_event_count") != diagnostics.get("execution_event_count"):
        errors.append(
            f"{split_dir.name}: fill quote source event count differs from execution event count"
        )

    n_steps_value = diagnostics.get("n_steps")
    n_steps = cast(int, n_steps_value) if _is_nonnegative_int(n_steps_value) else 0
    exposure_bars_value = diagnostics.get("exposure_bars")
    exposure_bars = (
        cast(int, exposure_bars_value) if _is_nonnegative_int(exposure_bars_value) else -1
    )
    exposure_fraction = diagnostics.get("exposure_fraction")
    exposure_fraction_number = (
        float(exposure_fraction)
        if isinstance(exposure_fraction, (int, float)) and not isinstance(exposure_fraction, bool)
        else None
    )
    if not 0 <= exposure_bars <= n_steps:
        errors.append(f"{split_dir.name}: exposure_bars is outside [0, n_steps]")
    if (
        exposure_fraction_number is None
        or not math.isfinite(exposure_fraction_number)
        or not (0.0 <= exposure_fraction_number <= 1.0)
    ):
        errors.append(f"{split_dir.name}: exposure_fraction must be finite and within [0, 1]")
    elif _is_nonnegative_int(exposure_bars) and not _same_number(
        exposure_fraction_number, exposure_bars / n_steps if n_steps else 0.0
    ):
        errors.append(f"{split_dir.name}: exposure fraction does not match exposure bars")
    if diagnostics.get("exposure_measure") != (
        "fraction_of_evaluation_steps_with_position_at_bar_close"
    ):
        errors.append(f"{split_dir.name}: unknown exposure measurement definition")

    if equity.empty or equity.isna().any() or not equity.map(math.isfinite).all():
        errors.append(f"{split_dir.name}: equity.csv is empty or contains non-finite values")
        return errors
    if len(equity) != n_steps + 1:
        errors.append(
            f"{split_dir.name}: equity.csv has {len(equity)} points for {n_steps} "
            "evaluation steps; expected the initial balance plus one point per step"
        )
    recomputed = calculate_metrics(
        equity,
        trades=trades,
        n_sessions=int(diagnostics.get("n_sessions", 0)),
        n_breach_sessions=(
            int(diagnostics.get("n_breach_sessions", 0))
            if breach_event_ledger_supplied is True
            else None
        ),
        initial_balance=initial_balance,
        periods_per_year=periods_per_year,
        account_state_trace=account_trace,
        breach_events=(
            cast(Sequence[Mapping[str, Any]], breach_events.to_dict(orient="records"))
            if breach_events_for_reconciliation is not None
            else None
        ),
        completed_data_split=(
            diagnostics.get("completed_data_split")
            if isinstance(diagnostics.get("completed_data_split"), bool)
            else None
        ),
    )
    expected_metrics = asdict(recomputed)
    metric_version = metrics_report.get("metric_definition_version")
    historical_metric_versions = {
        "qrl.performance_metrics.v2",
        "qrl.performance_metrics.v3",
        "qrl.performance_metrics.v4",
    }
    ratio_metric_fields = {"sharpe", "sortino", "calmar", "profit_factor"}
    ratio_evidence_fields = {
        "ratio_availability",
        "ratio_denominators",
        "ratio_sample_counts",
    }
    if metric_version not in historical_metric_versions | {METRIC_DEFINITION_VERSION}:
        errors.append(f"{split_dir.name}: unsupported metric definition version")
    cost_decomposition_path = split_dir / "cost_decomposition.json"
    if metric_version == METRIC_DEFINITION_VERSION and not cost_decomposition_path.is_file():
        errors.append(f"{split_dir.name}: current metrics require cost_decomposition.json")
    if cost_decomposition_path.is_file():
        reported_costs = _read_json(cost_decomposition_path)
        recomputed_costs = decompose_fill_costs(trades)
        for key, expected in recomputed_costs.items():
            actual = reported_costs.get(key)
            if key in {"schema_version", "status", "availability_reason"}:
                if actual != expected:
                    errors.append(
                        f"{split_dir.name}: cost decomposition {key} differs from trades.csv"
                    )
            elif not _same_number(actual, expected):
                errors.append(
                    f"{split_dir.name}: cost decomposition {key} does not reconcile to trades.csv"
                )
        if diagnostics.get("cost_decomposition_status") != recomputed_costs["status"]:
            errors.append(f"{split_dir.name}: cost decomposition status differs from diagnostics")
        completed_positions = diagnostics.get("cost_decomposition_completed_positions")
        if (
            not _is_nonnegative_int(completed_positions)
            or completed_positions != recomputed_costs["completed_position_count"]
        ):
            errors.append(
                f"{split_dir.name}: cost decomposition position count differs from diagnostics"
            )
    newer_path_fields = {
        "daily_return_count",
        "daily_return_mean_pct",
        "daily_return_std_pct",
        "daily_return_min_pct",
        "daily_return_max_pct",
        "daily_return_availability",
        "time_to_ruin_sessions",
        "ruin_event_observed",
        "ruin_time_censored",
        "time_to_ruin_availability",
    }
    v4_path_fields = {
        "breach_event_count",
        "breach_event_count_availability",
        "breach_session_count",
        "breach_rate_availability",
    }
    boolean_path_fields = {"ruin_event_observed", "ruin_time_censored"}
    string_path_fields = {
        "daily_return_availability",
        "time_to_ruin_availability",
        "breach_event_count_availability",
        "breach_rate_availability",
    }
    for key, expected_metric in expected_metrics.items():
        if key in ratio_evidence_fields:
            continue
        if recomputed.n_trades == 0 and key in {
            "profit_factor",
            "win_rate",
            "expectancy",
            "avg_trade",
        }:
            # metrics.json intentionally serializes trade-only statistics as
            # unavailable when there are no completed positions.
            expected_metric = None
        if metric_version == "qrl.performance_metrics.v2" and key in newer_path_fields:
            continue
        if metric_version in historical_metric_versions and key in v4_path_fields:
            continue
        if metric_version in historical_metric_versions and key in ratio_metric_fields:
            continue
        if (
            metric_version == "qrl.performance_metrics.v2"
            and key == "breach_rate"
            and int(diagnostics.get("n_sessions", 0)) == 0
        ):
            expected_metric = 0.0
        if metric_version in historical_metric_versions and key == "breach_count":
            expected_metric = int(diagnostics.get("n_breach_sessions", 0))
        if key not in metrics_report:
            if key not in {"periods_per_year", "metric_definition_version"}:
                errors.append(f"{split_dir.name}: metrics.json missing {key}")
        elif (
            key == "profit_factor"
            and isinstance(expected_metric, (int, float))
            and not isinstance(expected_metric, bool)
            and math.isinf(float(expected_metric))
            and metrics_report[key] is None
            and isinstance(metrics_report.get("metric_availability"), dict)
            and metrics_report["metric_availability"].get(key)
            == "unbounded_no_losses_with_positive_gains"
        ) or (
            key in ratio_metric_fields
            and expected_metric is not None
            and isinstance(expected_metric, (int, float))
            and not isinstance(expected_metric, bool)
            and not math.isfinite(float(expected_metric))
            and metrics_report.get(key) is None
            and isinstance(metrics_report.get("metric_availability"), dict)
            and metrics_report["metric_availability"].get(key)
            == recomputed.ratio_availability.get(key)
        ):
            continue
        elif key == "metric_definition_version":
            if metrics_report[key] not in historical_metric_versions | {expected_metric}:
                errors.append(f"{split_dir.name}: metric definition version differs")
        elif key in boolean_path_fields | string_path_fields:
            if metrics_report[key] != expected_metric:
                errors.append(f"{split_dir.name}: metric {key} differs from raw account trace")
        elif key == "extras":
            actual_extras = metrics_report[key]
            if not isinstance(actual_extras, dict):
                errors.append(f"{split_dir.name}: metrics extras is not an object")
            else:
                for extra_key, extra_value in expected_metric.items():
                    if extra_key not in actual_extras or not _same_number(
                        actual_extras[extra_key], extra_value
                    ):
                        errors.append(
                            f"{split_dir.name}: metric extra {extra_key} does not reconcile"
                        )
        elif not _same_number(metrics_report[key], expected_metric):
            errors.append(f"{split_dir.name}: metric {key} does not reconcile to raw artifacts")
    if metric_version == METRIC_DEFINITION_VERSION:
        availability = metrics_report.get("metric_availability")
        if not isinstance(availability, dict):
            errors.append(f"{split_dir.name}: metric_availability must be an object")
        else:
            expected_availability = {
                "breach_event_count": recomputed.breach_event_count_availability,
                "breach_session_count": recomputed.breach_rate_availability
                if recomputed.breach_session_count is None
                else None,
                "breach_rate": recomputed.breach_rate_availability
                if recomputed.breach_rate is None
                else None,
            }
            for key, reason in expected_availability.items():
                if reason is not None and availability.get(key) != reason:
                    errors.append(
                        f"{split_dir.name}: metric availability for {key} "
                        "does not match raw artifacts"
                    )
                elif reason is None and key in availability:
                    errors.append(
                        f"{split_dir.name}: available metric {key} has an availability reason"
                    )
            for key in ratio_metric_fields:
                reason = recomputed.ratio_availability.get(key)
                if reason is not None and availability.get(key) != reason:
                    errors.append(
                        f"{split_dir.name}: metric availability for {key} does not reconcile"
                    )
                elif reason is None and key in availability:
                    errors.append(
                        f"{split_dir.name}: available ratio {key} has an availability reason"
                    )
        expected_denominators = {
            key: value if value is None or math.isfinite(float(value)) else None
            for key, value in recomputed.ratio_denominators.items()
        }
        reported_denominators = metrics_report.get("metric_denominators")
        if not isinstance(reported_denominators, dict):
            errors.append(f"{split_dir.name}: metric_denominators must be an object")
            reported_denominators = {}
        reported_sample_counts = metrics_report.get("metric_sample_counts")
        if not isinstance(reported_sample_counts, dict):
            errors.append(f"{split_dir.name}: metric_sample_counts must be an object")
            reported_sample_counts = {}
        for key in ratio_metric_fields:
            if not _same_report_value(reported_denominators.get(key), expected_denominators[key]):
                errors.append(f"{split_dir.name}: metric denominator {key} does not reconcile")
            if not _same_report_value(
                reported_sample_counts.get(key), recomputed.ratio_sample_counts[key]
            ):
                errors.append(f"{split_dir.name}: metric sample count {key} does not reconcile")
    expected_activity = "ACTIVE" if recomputed.n_trades > 0 else "INACTIVE"
    if metrics_report.get("activity_status") != expected_activity:
        errors.append(f"{split_dir.name}: activity status does not match completed trades")

    final_equity = float(equity.iloc[-1])
    if not _same_number(metrics_report.get("initial_balance"), initial_balance):
        errors.append(f"{split_dir.name}: reported initial balance differs from config")
    if not _same_number(metrics_report.get("final_equity"), final_equity):
        errors.append(f"{split_dir.name}: metric final_equity differs from equity.csv")
    if not _same_number(final_equity - initial_balance, metrics_report.get("total_pnl")):
        errors.append(f"{split_dir.name}: PnL does not equal final equity minus initial balance")
    return errors


def _source_manifest_errors(
    source_manifest: dict[str, Any],
    reanalysis_manifest: dict[str, Any],
    *,
    source_config_sha256: Any,
    checkpoint_sha256: Any,
) -> list[str]:
    """Ensure copied provenance records still match the original run manifest."""
    errors: list[str] = []
    source_config = source_manifest.get("config")
    if not isinstance(source_config, dict) or source_config.get("sha256") != source_config_sha256:
        errors.append("source config SHA-256 differs from original run manifest")

    original_cache = source_manifest.get("feature_cache")
    replay_cache = reanalysis_manifest.get("source_feature_cache")
    if not isinstance(original_cache, dict) or not isinstance(replay_cache, dict):
        errors.append("source feature-cache record is missing from an original manifest")
    else:
        for key in ("identity", "sha256", "file_sha256"):
            if original_cache.get(key) != replay_cache.get(key):
                errors.append(f"source feature-cache {key} differs from original run manifest")

    original_datasets = source_manifest.get("datasets")
    replay_datasets = reanalysis_manifest.get("source_datasets")
    if not isinstance(original_datasets, dict) or not isinstance(replay_datasets, dict):
        errors.append("source dataset records are missing from an original manifest")
    elif set(original_datasets) != set(replay_datasets):
        errors.append("reanalysis source dataset set differs from original run manifest")
    else:
        for dataset_name in sorted(original_datasets):
            original_record = original_datasets[dataset_name]
            replay_record = replay_datasets[dataset_name]
            if (
                not isinstance(original_record, dict)
                or not isinstance(replay_record, dict)
                or original_record.get("sha256") != replay_record.get("sha256")
            ):
                errors.append(
                    f"source dataset SHA-256 differs from original run manifest: {dataset_name}"
                )

    original_checkpoint = source_manifest.get("checkpoint")
    if (
        reanalysis_manifest.get("checkpoint_manifest_hash_disposition") != "verified"
        or not isinstance(original_checkpoint, dict)
        or original_checkpoint.get("sha256") != checkpoint_sha256
    ):
        errors.append("checkpoint SHA-256 differs from original run manifest")

    schema_keys = ("action_schema", "observation_schema", "stop_candidate_schema")
    for schema_key in schema_keys:
        original_schema = source_manifest.get(schema_key)
        evaluated_schema = reanalysis_manifest.get(schema_key)
        original_contract: dict[str, Any] | None = None
        evaluated_contract: dict[str, Any] | None = None
        if not isinstance(original_schema, dict):
            errors.append(f"original run manifest {schema_key} is missing")
        if schema_key == "action_schema":
            if not isinstance(evaluated_schema, dict):
                errors.append("reanalysis action_schema is missing")
                continue
            if not isinstance(original_schema, dict):
                continue
            original_contract = original_schema
            evaluated_contract = {
                key: value
                for key, value in evaluated_schema.items()
                if key != "checkpoint_metadata"
            }
            if evaluated_schema.get("checkpoint_metadata") != "versioned":
                errors.append("reanalysis action schema metadata is not versioned")
            if reanalysis_manifest.get("action_schema_version") != evaluated_schema.get(
                "version"
            ) or reanalysis_manifest.get("action_layout_key") != evaluated_schema.get("key"):
                errors.append("reanalysis action schema summary fields disagree")
        else:
            if isinstance(original_schema, dict):
                original_contract = original_schema
            if isinstance(evaluated_schema, dict):
                evaluated_contract = evaluated_schema
        if original_contract is None or evaluated_contract is None:
            continue
        if original_contract != evaluated_contract:
            errors.append(f"reanalysis {schema_key} differs from original run manifest")
    if reanalysis_manifest.get("stop_schema_disposition") != "versioned":
        errors.append("stop-candidate schema was evaluated through a legacy opt-in")
    for opt_in_key in (
        "legacy_action_schema_opt_in",
        "legacy_observation_schema_opt_in",
        "legacy_stop_schema_opt_in",
    ):
        if reanalysis_manifest.get(opt_in_key) is not False:
            errors.append(f"reanalysis used an unsupported legacy schema opt-in: {opt_in_key}")

    original_protocol = source_manifest.get("execution_protocol")
    if not isinstance(original_protocol, dict) or original_protocol.get(
        "data_source"
    ) != reanalysis_manifest.get("training_data_source"):
        errors.append("training backend differs from original run manifest")
    original_metrics_protocol = source_manifest.get("metrics_protocol")
    if not isinstance(original_metrics_protocol, dict) or original_metrics_protocol.get(
        "execution_seed"
    ) != reanalysis_manifest.get("execution_seed"):
        errors.append("execution seed differs from original run manifest")
    return errors


def _evaluation_provenance_errors(value: Any) -> list[str]:
    """Require source and runtime identities for the replay that made a report."""
    if not isinstance(value, dict):
        return ["reanalysis manifest lacks evaluation_provenance"]
    errors: list[str] = []
    source_record = value.get("source")
    runtime_record = value.get("runtime")
    if (
        not isinstance(source_record, dict)
        or source_record.get("available") is not True
        or not isinstance(source_record.get("head"), str)
        or len(source_record["head"]) not in {40, 64}
        or any(character not in "0123456789abcdef" for character in source_record["head"].lower())
        or not isinstance(source_record.get("dirty_files"), list)
    ):
        errors.append("reanalysis source provenance is incomplete")
    else:
        for item in source_record["dirty_files"]:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("path"), str)
                or not item.get("path")
            ):
                errors.append("reanalysis dirty-source records are malformed")
                break
            if "sha256" in item:
                digest = item["sha256"]
                if (
                    not isinstance(digest, str)
                    or len(digest) != 64
                    or any(character not in "0123456789abcdef" for character in digest.lower())
                ):
                    errors.append("reanalysis dirty-source records are malformed")
                    break
            elif _deleted_dirty_source_record(item, source_record["head"]) is None:
                errors.append("reanalysis dirty-source records are malformed")
                break
    required_versions = (
        "python",
        "platform",
        "numpy",
        "pandas",
        "torch",
        "stable-baselines3",
        "gymnasium",
    )
    if (
        not isinstance(runtime_record, dict)
        or any(
            not isinstance(runtime_record.get(name), str) or not runtime_record[name]
            for name in required_versions
        )
        or not isinstance(value.get("python_executable"), str)
        or not value.get("python_executable")
    ):
        errors.append("reanalysis runtime provenance is incomplete")
    elif "python_hash_seed_env" not in runtime_record or (
        runtime_record["python_hash_seed_env"] is not None
        and not isinstance(runtime_record["python_hash_seed_env"], str)
    ):
        errors.append("reanalysis runtime provenance lacks a valid PYTHONHASHSEED record")
    return errors


def _deleted_source_records(value: Any) -> list[dict[str, str]]:
    """Return verified deletion records for dirty paths omitted from the replay tree."""
    if not isinstance(value, dict):
        return []
    source_record = value.get("source")
    if not isinstance(source_record, dict):
        return []
    head = source_record.get("head")
    files = source_record.get("dirty_files")
    if not isinstance(head, str) or not isinstance(files, list):
        return []
    records = []
    for item in files:
        if isinstance(item, dict) and "sha256" not in item:
            record = _deleted_dirty_source_record(item, head)
            if record is not None:
                records.append(record)
    return records


def _backend_parity_audit_errors(
    manifest: dict[str, Any], parity_report_paths: list[Path] | None
) -> tuple[list[str], list[dict[str, str]]]:
    """Bind cross-backend reports to passed frame/bundle parity audits per split."""
    disposition = manifest.get("backend_parity_disposition")
    if disposition == "same_backend":
        if (
            manifest.get("training_data_source") not in {"frames", "frame"}
            or manifest.get("evaluation_backend") != "frame"
        ):
            return ["same-backend disposition does not identify the frame backend"], []
        return [], []
    if disposition != "cross_backend_requires_checkpoint_parity":
        return ["training/evaluation backend disposition is unsupported"], []

    paths = parity_report_paths or []
    if len(paths) != 2:
        return ["cross-backend report requires train and test checkpoint parity audits"], []

    source_run = manifest.get("source_run")
    checkpoint_hash = manifest.get("checkpoint_sha256")
    source_config_hash = manifest.get("source_config_sha256")
    cache = manifest.get("source_feature_cache")
    cache_hash = cache.get("file_sha256") if isinstance(cache, dict) else None
    source_attempt_path = None
    source_attempt = None
    if isinstance(source_run, str):
        for parent in Path(source_run).resolve().parents:
            candidate = parent / "attempt_provenance.json"
            if candidate.is_file():
                source_attempt_path = candidate
                try:
                    source_attempt = _read_json(candidate)
                except (OSError, json.JSONDecodeError, ValueError):
                    source_attempt = None
                break
    errors: list[str] = []
    if source_attempt_path is None or source_attempt is None:
        errors.append("cross-backend report source attempt provenance is missing or invalid")
    source_manifest = None
    if isinstance(source_run, str):
        source_manifest_path = Path(source_run).resolve() / "run_manifest.json"
        try:
            source_manifest = _read_json(source_manifest_path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"cannot read source run manifest {source_manifest_path}: {exc}")

    def dataset_hashes_match(left: Any, right: Any) -> bool:
        """Return whether two dataset hash records agree on every recorded hash.

        Args:
            left: One dataset hash record: a mapping from dataset name to a mapping with a ``sha256`` string.
            right: The other dataset hash record, compared with ``left``.

        Returns:
            ``True`` when both records are mappings with the same dataset names and equal ``sha256`` strings for every dataset; otherwise ``False``.
        """
        return (
            isinstance(left, dict)
            and isinstance(right, dict)
            and set(left) == set(right)
            and all(
                isinstance(left.get(name), dict)
                and isinstance(right.get(name), dict)
                and isinstance(left[name].get("sha256"), str)
                and left[name].get("sha256") == right[name].get("sha256")
                for name in left
            )
        )

    records: list[dict[str, str]] = []
    seen_splits: set[str] = set()
    for report_path in paths:
        try:
            report = _read_json(report_path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"cannot read backend parity report {report_path}: {exc}")
            continue
        split_record = report.get("split")
        split_name = split_record.get("name") if isinstance(split_record, dict) else None
        label = str(split_name or report_path)
        if report.get("status") != "passed":
            errors.append(f"{label} backend parity audit did not pass")
        if report.get("artifact_role") != "historical_reanalysis_backend_parity":
            errors.append(f"{label} backend parity report has the wrong artifact role")
        if report.get("checkpoint_sha256") != checkpoint_hash:
            errors.append(f"{label} backend parity checkpoint differs from the numerical report")
        checkpoint_path = manifest.get("checkpoint")
        report_checkpoint_path = report.get("checkpoint")
        if not (
            isinstance(checkpoint_path, str)
            and isinstance(report_checkpoint_path, str)
            and Path(checkpoint_path).resolve() == Path(report_checkpoint_path).resolve()
        ):
            errors.append(
                f"{label} backend parity checkpoint path differs from the numerical report"
            )
        report_source_run = report.get("source_run")
        same_source_run = False
        if isinstance(source_run, str) and isinstance(report_source_run, str):
            same_source_run = Path(source_run).resolve() == Path(report_source_run).resolve()
        if not same_source_run:
            errors.append(f"{label} backend parity source run differs from the numerical report")
        if source_attempt_path is not None and (
            report.get("attempt_provenance") != str(source_attempt_path.resolve())
            or report.get("attempt_provenance_sha256") != _sha256(source_attempt_path)
        ):
            errors.append(f"{label} backend parity attempt provenance differs from the source run")
        if source_attempt is not None and (
            report.get("experiment_run_id") != source_attempt.get("experiment_run_id")
            or report.get("experiment_run_fingerprint")
            != source_attempt.get("experiment_run_fingerprint")
            or report.get("source_attempt") != source_attempt.get("attempt")
        ):
            errors.append(
                f"{label} backend parity experiment run identity differs from the source attempt"
            )
        if report.get("config_sha256") != source_config_hash:
            errors.append(f"{label} backend parity config differs from the numerical report")
        if report.get("feature_cache_sha256") != cache_hash:
            errors.append(f"{label} backend parity feature cache differs from the numerical report")
        if source_manifest is not None:
            training_protocol = source_manifest.get("training_protocol")
            source_cache = source_manifest.get("feature_cache")
            source_config = source_manifest.get("config")
            source_checkpoint = source_manifest.get("checkpoint")
            if not isinstance(training_protocol, dict) or report.get(
                "checkpoint_timesteps"
            ) != training_protocol.get("completed_steps"):
                errors.append(f"{label} backend parity step count differs from its source run")
            if not isinstance(training_protocol, dict) or report.get(
                "training_data_source"
            ) != training_protocol.get("data_source"):
                errors.append(
                    f"{label} backend parity training backend differs from its source run"
                )
            if not isinstance(source_cache, dict) or report.get(
                "feature_cache_sha256"
            ) != source_cache.get("file_sha256"):
                errors.append(f"{label} backend parity feature cache differs from its source run")
            if not isinstance(source_config, dict) or report.get(
                "config_sha256"
            ) != source_config.get("sha256"):
                errors.append(f"{label} backend parity config differs from its source run")
            if not isinstance(source_checkpoint, dict) or report.get(
                "checkpoint_sha256"
            ) != source_checkpoint.get("sha256"):
                errors.append(f"{label} backend parity checkpoint differs from its source run")
            source_datasets = source_manifest.get("datasets")
            if not dataset_hashes_match(source_datasets, manifest.get("source_datasets")):
                errors.append(f"{label} backend parity source datasets differ from source run")
            source_protocol = source_manifest.get("metrics_protocol")
            source_split = source_manifest.get("split")
            report_protocol = report.get("metrics_protocol")
            numerical_protocol = manifest.get("metrics_protocol")
            protocol_keys = (
                "annualization",
                "initial_balance",
                "frequency",
                "exposure_measure",
            )
            if (
                not isinstance(source_protocol, dict)
                or not isinstance(report_protocol, dict)
                or not isinstance(numerical_protocol, dict)
                or any(
                    report_protocol.get(key) != numerical_protocol.get(key)
                    or report_protocol.get(key) != source_protocol.get(key)
                    for key in protocol_keys
                )
            ):
                errors.append(f"{label} backend parity metrics protocol differs")
            if not isinstance(source_protocol, dict) or report.get(
                "execution_seed"
            ) != source_protocol.get("execution_seed"):
                errors.append(f"{label} backend parity execution seed differs from source run")
            if (
                not isinstance(source_split, dict)
                or not isinstance(split_record, dict)
                or any(
                    source_split.get(key) != manifest.get(key)
                    or split_record.get(key) != manifest.get(key)
                    for key in ("train_end", "test_start")
                )
            ):
                errors.append(f"{label} backend parity split dates differ from source run")
            expected_role = (
                {
                    "train": "in_sample_training",
                    "test": "previously_inspected_selection_acknowledged_test",
                }.get(split_name)
                if isinstance(split_name, str)
                else None
            )
            if (
                expected_role is None
                or not isinstance(split_record, dict)
                or split_record.get("role") != expected_role
            ):
                errors.append(f"{label} backend parity split role is incorrect")
        if not dataset_hashes_match(report.get("source_datasets"), manifest.get("source_datasets")):
            errors.append(f"{label} backend parity source datasets differ from numerical report")
        if not dataset_hashes_match(
            report.get("evaluated_datasets"), manifest.get("evaluated_datasets")
        ):
            errors.append(f"{label} backend parity evaluated datasets differ from numerical report")
        if report.get("execution_seed") != manifest.get("execution_seed"):
            errors.append(f"{label} backend parity execution seed differs from numerical report")
        if report.get("dataset_parity_disposition") != "verified":
            errors.append(f"{label} backend parity dataset identity is not verified")
        if report.get("checkpoint_manifest_hash_disposition") != "verified":
            errors.append(f"{label} backend parity checkpoint manifest hash is not verified")
        backends = report.get("backends")
        if backends != ["frames", "shared_bundle"]:
            errors.append(f"{label} backend parity report did not compare frames and shared bundle")
        comparisons = report.get("comparisons")
        if (
            not isinstance(comparisons, dict)
            or set(comparisons) != _PARITY_COMPARISONS
            or any(value is not True for value in comparisons.values())
        ):
            errors.append(f"{label} backend parity comparisons are not all equal")
        if not isinstance(split_name, str) or split_name not in {"train", "test"}:
            errors.append(f"{label} backend parity split must be train or test")
        elif split_name in seen_splits:
            errors.append(f"duplicate {split_name} backend parity audit")
        else:
            seen_splits.add(split_name)
        records.append({"path": str(report_path.resolve()), "sha256": _sha256(report_path)})

    if seen_splits != {"train", "test"}:
        errors.append(
            "cross-backend report requires exactly one passed train and one test parity audit"
        )
    if (
        manifest.get("training_data_source") != "bundle"
        or manifest.get("evaluation_backend") != "frame"
    ):
        errors.append("cross-backend parity disposition does not match bundle-to-frame evaluation")
    return errors, records


def verify_report_directory(
    run_dir: Path, *, backend_parity_reports: list[Path] | None = None
) -> dict[str, Any]:
    """Validate provenance gates and numerical artifacts for both evaluation splits.

    Args:
        run_dir: Reanalysis run directory. It must contain ``reanalysis_manifest.json``, ``report_export_timing.json``, and ``config.yaml``.
        backend_parity_reports: Optional cross-backend parity report paths. They are required when the manifest's backend-parity disposition is ``cross_backend_requires_checkpoint_parity``.

    Returns:
        Dict with ``schema_version``, ``status`` (``"passed"`` or ``"failed"``), ``evidence_class`` (always ``"historical_exploratory_not_confirmatory"``), ``run_dir``, ``checkpoint_sha256``, the verified deleted dirty source records and their count, ``backend_parity_reports``, and ``errors``. When a root artifact is missing, only ``status`` and ``errors`` are returned.

    Raises:
        TypeError: If the resolved config is not an object.
    """
    errors: list[str] = []
    manifest_path = run_dir / "reanalysis_manifest.json"
    timing_path = run_dir / "report_export_timing.json"
    config_path = run_dir / "config.yaml"
    if not manifest_path.is_file() or not timing_path.is_file() or not config_path.is_file():
        missing = [
            path.name for path in (manifest_path, timing_path, config_path) if not path.is_file()
        ]
        return {"status": "failed", "errors": [f"missing root artifacts {missing}"]}

    manifest = _read_json(manifest_path)
    export_record = _read_json(timing_path)
    cfg = OmegaConf.load(config_path)
    verified_deleted_source_records = _deleted_source_records(manifest.get("evaluation_provenance"))
    if not isinstance(cfg, DictConfig):
        errors.append("config.yaml is not a valid mapping")
    report_config_hash = manifest.get("reanalysis_config_sha256")
    if not isinstance(report_config_hash, str) or not report_config_hash:
        errors.append("reanalysis manifest is missing reanalysis_config_sha256")
    elif _sha256(config_path) != report_config_hash:
        errors.append("reanalysis config SHA-256 does not match its manifest")
    if manifest.get("artifact_role") != "historical_reanalysis":
        errors.append("reanalysis manifest has the wrong artifact role")
    if manifest.get("historical_holdout_inspected") is not True:
        errors.append("historical holdout exposure is not explicitly recorded")
    errors.extend(_policy_action_mode_errors(manifest))
    errors.extend(_evaluation_provenance_errors(manifest.get("evaluation_provenance")))
    if manifest.get("feature_cache_disposition") not in {
        "verified",
        "source_cache_replay_verified",
    }:
        errors.append("feature-cache provenance is not verified")
    source_cache = manifest.get("source_feature_cache")
    if not isinstance(source_cache, dict):
        errors.append("reanalysis manifest lacks the source feature-cache record")
    else:
        cache_pairs = (
            ("identity", manifest.get("feature_cache_identity")),
            ("sha256", manifest.get("feature_cache_hash")),
            ("file_sha256", manifest.get("feature_cache_file_sha256")),
        )
        for key, evaluated_value in cache_pairs:
            if (
                not isinstance(source_cache.get(key), str)
                or source_cache.get(key) != evaluated_value
            ):
                errors.append(f"source/evaluated feature-cache {key} values do not match")

    source_datasets = manifest.get("source_datasets")
    evaluated_datasets = manifest.get("evaluated_datasets")
    if (
        manifest.get("dataset_parity_disposition") != "verified"
        or not isinstance(source_datasets, dict)
        or not isinstance(evaluated_datasets, dict)
    ):
        errors.append("train/test dataset provenance is not verified")
    elif set(source_datasets) != set(evaluated_datasets):
        errors.append("source/evaluated train/test dataset names differ")
    else:
        for dataset_name in sorted(source_datasets):
            source_record = source_datasets[dataset_name]
            evaluated_record = evaluated_datasets[dataset_name]
            if (
                not isinstance(source_record, dict)
                or not isinstance(evaluated_record, dict)
                or not isinstance(source_record.get("sha256"), str)
                or source_record.get("sha256") != evaluated_record.get("sha256")
            ):
                errors.append(f"source/evaluated dataset SHA-256 does not match: {dataset_name}")
    if manifest.get("evaluation_backend") != "frame":
        errors.append("evaluation backend is not the frame backend")
    parity_errors, parity_records = _backend_parity_audit_errors(manifest, backend_parity_reports)
    errors.extend(parity_errors)
    if export_record.get("save_csv") is not True:
        errors.append("report export did not retain mandatory CSV artifacts")

    checkpoint_value = manifest.get("checkpoint")
    checkpoint_hash = manifest.get("checkpoint_sha256")
    if not isinstance(checkpoint_value, str) or not checkpoint_value:
        errors.append("reanalysis manifest is missing the checkpoint path")
    else:
        checkpoint = Path(checkpoint_value)
        if not checkpoint.is_file():
            errors.append(f"checkpoint is missing: {checkpoint}")
        elif _sha256(checkpoint) != checkpoint_hash:
            errors.append("checkpoint SHA-256 does not match reanalysis manifest")
    source_config_hash = manifest.get("source_config_sha256")
    source_run_value = manifest.get("source_run")
    if not isinstance(source_run_value, str) or not source_run_value:
        errors.append("reanalysis manifest is missing source_run")
    else:
        source_run = Path(source_run_value)
        source_config = source_run / "config.yaml"
        if not source_config.is_file():
            errors.append(f"source config is missing: {source_config}")
        elif _sha256(source_config) != source_config_hash:
            errors.append("source config SHA-256 does not match reanalysis manifest")
        else:
            try:
                original_config = OmegaConf.load(source_config)
                if (
                    not isinstance(cfg, DictConfig)
                    or not isinstance(original_config, DictConfig)
                    or not _same_resolved_config(original_config, cfg)
                ):
                    errors.append("reanalysis config does not match the resolved source-run config")
            except (OSError, ValueError, TypeError) as exc:
                errors.append(f"cannot compare source and reanalysis configs: {exc}")
        source_manifest_path = source_run / "run_manifest.json"
        if not source_manifest_path.is_file():
            errors.append(f"source run manifest is missing: {source_manifest_path}")
        else:
            source_manifest = _read_json(source_manifest_path)
            errors.extend(
                _source_manifest_errors(
                    source_manifest,
                    manifest,
                    source_config_sha256=source_config_hash,
                    checkpoint_sha256=checkpoint_hash,
                )
            )

    try:
        resolved_cfg = OmegaConf.to_container(cfg, resolve=True)
        if not isinstance(resolved_cfg, dict):
            raise TypeError("resolved config must be an object")
        initial_balance = float(cfg.account.initial_balance)
        periods_per_year = evaluation_periods_per_year(cast(dict[str, Any], resolved_cfg))
        evaluation_config = resolved_cfg.get("evaluation", {})
        if not isinstance(evaluation_config, dict):
            evaluation_config = {}
        annualization_convention = str(
            evaluation_config.get(
                "annualization_convention",
                "legacy M1 convention: 252 sessions/year x 390 bars/session",
            )
        )
    except (AttributeError, TypeError, ValueError) as exc:
        errors.append(f"cannot resolve metric protocol from config: {exc}")
        initial_balance, periods_per_year = 0.0, 0
        annualization_convention = ""
    metric_protocol = manifest.get("metrics_protocol")
    if not isinstance(metric_protocol, dict):
        errors.append("reanalysis manifest lacks metrics_protocol")
    else:
        annualization = metric_protocol.get("annualization")
        if not isinstance(annualization, dict):
            errors.append("metrics_protocol lacks annualization")
        else:
            if annualization.get("periods_per_year") != periods_per_year:
                errors.append("metrics protocol periods/year differs from config")
            if annualization.get("convention") != annualization_convention:
                errors.append("metrics protocol annualization convention differs from config")
        if not _same_number(metric_protocol.get("initial_balance"), initial_balance):
            errors.append("metrics protocol initial balance differs from config")
        if metric_protocol.get("exposure_measure") != (
            "fraction_of_evaluation_steps_with_position_at_bar_close"
        ):
            errors.append("metrics protocol has an unknown exposure definition")
        if metric_protocol.get("frequency") != "bar_close_equity":
            errors.append("metrics protocol has an unknown equity frequency")

    for split in _SPLITS:
        errors.extend(
            verify_split(
                run_dir / split,
                initial_balance=initial_balance,
                periods_per_year=periods_per_year,
            )
        )
    return {
        "schema_version": 1,
        "status": "passed" if not errors else "failed",
        "evidence_class": "historical_exploratory_not_confirmatory",
        "run_dir": str(run_dir.resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "verified_deleted_dirty_source_count": len(verified_deleted_source_records),
        "verified_deleted_dirty_sources": verified_deleted_source_records,
        "backend_parity_reports": parity_records,
        "errors": errors,
    }


def main() -> int:
    """Verify a numerical report directory and print the result.

    Returns:
        The process exit status.

    Raises:
        SystemExit: If argument parsing fails.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Historical checkpoint reanalysis directory")
    parser.add_argument(
        "--backend-parity-report",
        action="append",
        type=Path,
        default=None,
        help="Passed checkpoint frame/bundle parity report; provide train and test reports for bundle-trained runs",
    )
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    try:
        report = verify_report_directory(run_dir, backend_parity_reports=args.backend_parity_report)
    except (OSError, ValueError, TypeError, KeyError, pd.errors.ParserError) as exc:
        report = {
            "schema_version": 1,
            "status": "failed",
            "evidence_class": "historical_exploratory_not_confirmatory",
            "run_dir": str(run_dir),
            "errors": [f"verification could not complete: {type(exc).__name__}: {exc}"],
        }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
