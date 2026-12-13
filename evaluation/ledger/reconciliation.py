"""Reconcile an episode ledger with the account-state trace of the same run.

The account path is the per-step account-state trace written by the simulator.
The ledger should hold the same snapshots, the same final equity and the same
breach sessions. This module compares them and reports every disagreement. It
does not repair either side.

Outcomes:

- ``reconciled``: every comparison that could run agrees.
- ``mismatch``: at least one comparison disagrees. A mismatch takes precedence
  over incomplete evidence, because a disagreement is a finding in its own right.
- ``incomplete``: no disagreement was found, but a comparison could not run,
  for example because the trace is absent or the ledger declares it incomplete.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .reader import EpisodeLedger, open_episode_ledger
from .schema import EpisodeLedgerError

LedgerReconciliationStatus = Literal["reconciled", "mismatch", "incomplete"]

RECONCILIATION_SCHEMA_VERSION: Final = "qrl.ledger_account_reconciliation.v1"
_TRACE_COLUMNS: Final = ("session_id", "equity", "session_start_equity", "cumulative_payouts")
_NUMERIC_COLUMNS: Final = ("equity", "session_start_equity", "cumulative_payouts")


@dataclass(frozen=True)
class LedgerReconciliation:
    """Result of reconciling one ledger with one account-state trace.

    Attributes:
        schema_version: Reconciliation schema identifier.
        ledger_identity: SHA-256 of the reconciled ledger manifest.
        status: Overall outcome; see the module documentation.
        checks: Pass or fail per comparison that ran.
        failures: Names of the comparisons that failed, in run order.
        incomplete_reasons: Reasons a comparison could not run.
    """

    schema_version: str
    ledger_identity: str
    status: LedgerReconciliationStatus
    checks: dict[str, bool]
    failures: tuple[str, ...]
    incomplete_reasons: tuple[str, ...]


def reconcile_ledger_with_account_trace(
    directory: str | Path,
    trace: pd.DataFrame | None,
    *,
    breach_events: pd.DataFrame | None = None,
    tolerance: float = 1e-7,
) -> LedgerReconciliation:
    """Compare a committed ledger with the account-state trace of its run.

    Args:
        directory: Committed episode ledger directory.
        trace: Account-state trace rows in source order, or ``None`` when absent.
        breach_events: Breach events from the run, or ``None`` when not supplied.
        tolerance: Positive absolute tolerance for numeric comparisons.

    Returns:
        The reconciliation result.

    Raises:
        EpisodeLedgerError: If the ledger or a session identifier fails validation.
        ValueError: If the tolerance is not a positive finite number.
    """
    if isinstance(tolerance, bool) or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be a positive finite number")
    ledger = open_episode_ledger(directory)
    checks: dict[str, bool] = {}
    failures: list[str] = []
    reasons: list[str] = []

    if not ledger.spec.account_state_trace_complete:
        reasons.append("ledger_account_state_trace_incomplete")
    if trace is None:
        reasons.append("account_state_trace_absent")
    else:
        reasons.extend(f"trace_column_missing:{c}" for c in _TRACE_COLUMNS if c not in trace)
    if not reasons and trace is not None:
        _check_account_path(ledger, trace, tolerance, checks, failures)

    if breach_events is None:
        if ledger.breach_events_recorded:
            reasons.append("breach_events_not_supplied")
    else:
        _check_breaches(ledger, breach_events, checks, failures)

    status: LedgerReconciliationStatus
    if failures:
        status = "mismatch"
    elif reasons:
        status = "incomplete"
    else:
        status = "reconciled"
    return LedgerReconciliation(
        schema_version=RECONCILIATION_SCHEMA_VERSION,
        ledger_identity=ledger.identity,
        status=status,
        checks=checks,
        failures=tuple(failures),
        incomplete_reasons=tuple(reasons),
    )


def _check_account_path(
    ledger: EpisodeLedger,
    trace: pd.DataFrame,
    tolerance: float,
    checks: dict[str, bool],
    failures: list[str],
) -> None:
    """Run the row-level account-state and final-equity comparisons.

    Args:
        ledger: Opened episode ledger.
        trace: Account-state trace rows.
        tolerance: Absolute numeric tolerance.
        checks: Comparison outcomes, updated in place.
        failures: Failed comparison names, updated in place.
    """
    ledger_sessions, ledger_numbers = _ledger_account_columns(ledger)
    trace_sessions = _session_list(trace["session_id"].tolist(), "session_id")
    _record(
        checks,
        failures,
        "account_state_row_count",
        len(ledger_sessions) == len(trace),
    )
    if len(ledger_sessions) == len(trace):
        _record(checks, failures, "account_state_session_ids", trace_sessions == ledger_sessions)
        for name in _NUMERIC_COLUMNS:
            _record(
                checks,
                failures,
                f"account_state_{name}",
                _same_numbers(ledger_numbers[name], trace[name].tolist(), tolerance),
            )
    last_ledger = _last_ledger_equity(ledger)
    last_trace = trace["equity"].tolist()[-1] if len(trace) else None
    passed = (
        last_ledger is not None
        and last_trace is not None
        and _same_numbers([last_ledger], [last_trace], tolerance)
    )
    _record(checks, failures, "final_equity_matches_account_trace", passed)


def _check_breaches(
    ledger: EpisodeLedger,
    breach_events: pd.DataFrame,
    checks: dict[str, bool],
    failures: list[str],
) -> None:
    """Compare breach sessions in event order, or flag events the ledger does not hold.

    Args:
        ledger: Opened episode ledger.
        breach_events: Breach events from the run.
        checks: Comparison outcomes, updated in place.
        failures: Failed comparison names, updated in place.
    """
    run_values: list[Any] = (
        breach_events["session_id"].tolist() if "session_id" in breach_events else []
    )
    run_sessions = _session_list(run_values, "session_id")
    if not ledger.breach_events_recorded:
        _record(checks, failures, "breach_events_recorded_in_ledger", not run_sessions)
        return
    _record(
        checks, failures, "breach_event_sessions", run_sessions == _ledger_breach_sessions(ledger)
    )


def _record(checks: dict[str, bool], failures: list[str], name: str, passed: bool) -> None:
    """Store one comparison outcome and its failure name.

    Args:
        checks: Mapping of comparison name to outcome.
        failures: Failed comparison names.
        name: Comparison name.
        passed: Whether the comparison agreed.
    """
    checks[name] = passed
    if not passed:
        failures.append(name)


def _ledger_account_columns(
    ledger: EpisodeLedger,
) -> tuple[list[int | None], dict[str, list[float | None]]]:
    """Read the account-state table of a ledger into parallel columns.

    Args:
        ledger: Opened episode ledger.

    Returns:
        Session identifiers, and the numeric fields keyed by column name.
    """
    sessions: list[int | None] = []
    numbers: dict[str, list[float | None]] = {name: [] for name in _NUMERIC_COLUMNS}
    for batch in ledger.iter_batches("account_state"):
        sessions.extend(batch.column("session_id").to_pylist())
        for name in _NUMERIC_COLUMNS:
            numbers[name].extend(batch.column(name).to_pylist())
    return sessions, numbers


def _ledger_breach_sessions(ledger: EpisodeLedger) -> list[int | None]:
    """Read the breach session identifiers of a ledger in event order.

    Args:
        ledger: Opened episode ledger.

    Returns:
        Session identifier per breach event, with missing values as ``None``.
    """
    sessions: list[int | None] = []
    for batch in ledger.iter_batches("breach_events"):
        sessions.extend(batch.column("session_id").to_pylist())
    return sessions


def _last_ledger_equity(ledger: EpisodeLedger) -> float | None:
    """Return the final equity observation of a ledger.

    Args:
        ledger: Opened episode ledger.

    Returns:
        Last equity value, or ``None`` when the path is empty or the value is missing.
    """
    last: float | None = None
    for batch in ledger.iter_batches("equity"):
        values = batch.column("equity").to_pylist()
        if values:
            last = values[-1]
    return last


def _session_list(values: Sequence[Any], name: str) -> list[int | None]:
    """Convert session identifiers to integers, keeping missing values as ``None``.

    Args:
        values: Raw identifiers from a frame column.
        name: Column name used in the error message.

    Returns:
        Integer identifiers with ``None`` for missing values.

    Raises:
        EpisodeLedgerError: If an identifier is not integer-valued.
    """
    result: list[int | None] = []
    for value in values:
        if _missing(value):
            result.append(None)
            continue
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise EpisodeLedgerError(f"{name} must be integer-valued, got {value!r}") from exc
        if not number.is_integer():
            raise EpisodeLedgerError(f"{name} must be integer-valued, got {value!r}")
        result.append(int(number))
    return result


def _same_numbers(left: Sequence[Any], right: Sequence[Any], tolerance: float) -> bool:
    """Compare two numeric columns, treating matching missing values as equal.

    A non-numeric value on either side is a disagreement, never a match.

    Args:
        left: Values from the ledger.
        right: Values from the trace.
        tolerance: Absolute tolerance.

    Returns:
        ``True`` when both columns have equal length and every pair agrees.
    """
    if len(left) != len(right):
        return False
    try:
        a: NDArray[np.float64] = np.array(
            [math.nan if _missing(v) else float(v) for v in left], dtype=np.float64
        )
        b: NDArray[np.float64] = np.array(
            [math.nan if _missing(v) else float(v) for v in right], dtype=np.float64
        )
    except (TypeError, ValueError):
        return False
    return bool(np.allclose(a, b, rtol=0.0, atol=tolerance, equal_nan=True))


def _missing(value: Any) -> bool:
    """Return whether a value is a missing cell.

    Args:
        value: Cell value from a ledger or frame.

    Returns:
        ``True`` for ``None``, NaN, or pandas NA.
    """
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    return value is pd.NA
