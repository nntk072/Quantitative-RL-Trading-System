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
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from numbers import Real
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .reader import EpisodeLedger, open_episode_ledger
from .schema import EpisodeLedgerError

LedgerReconciliationStatus = Literal["reconciled", "mismatch", "incomplete"]
ShadowReconciliationStatus = Literal["matched", "discrepancy", "conflict"]
ShadowReconciliationCompleteness = Literal["reconciled", "incomplete", "discrepancy"]

RECONCILIATION_SCHEMA_VERSION: Final = "qrl.ledger_account_reconciliation.v1"
_TRACE_COLUMNS: Final = ("session_id", "equity", "session_start_equity", "cumulative_payouts")
_NUMERIC_COLUMNS: Final = ("equity", "session_start_equity", "cumulative_payouts")


@dataclass(frozen=True, slots=True)
class ShadowExecutionEvent:
    """One observed or replayed execution, with stable intent/submission identity.

    Quantities and positions are whole instrument contracts; prices and tick size use
    instrument price units; fees and PnL use the caller's account currency. Event times
    are timezone-aware ISO-8601 strings. A single event represents one fill.
    """

    intent_id: str
    submission_id: str
    side: Literal["BUY", "SELL"]
    quantity: float
    fill_quantity: float
    event_time: str
    fill_price: float
    tick_size: float
    fee: float
    pnl: float
    position_after: float
    fill_sequence: int

    def __post_init__(self) -> None:
        """Validate identity, event time, units, and finite execution values.

        Raises:
            ValueError: If an identity, timestamp, numeric value, or quantity is invalid.
        """
        if not self.intent_id.strip() or not self.submission_id.strip():
            raise ValueError("intent_id and submission_id must be non-empty")
        if self.side not in {"BUY", "SELL"}:
            raise ValueError("side must be BUY or SELL")
        try:
            stamp = pd.Timestamp(self.event_time)
        except (TypeError, ValueError) as exc:
            raise ValueError("event_time must be timezone-aware ISO-8601") from exc
        if pd.isna(stamp) or stamp.tzinfo is None:
            raise ValueError("event_time must be timezone-aware ISO-8601")
        for name in (
            "quantity",
            "fill_quantity",
            "fill_price",
            "tick_size",
            "fee",
            "pnl",
            "position_after",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a real numeric value")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.quantity <= 0:
            raise ValueError("quantity must be positive")
        if self.fill_quantity < 0 or self.fill_quantity > self.quantity:
            raise ValueError("fill_quantity must be between zero and quantity")
        for name in ("quantity", "fill_quantity", "position_after"):
            if not float(getattr(self, name)).is_integer():
                raise ValueError(f"{name} must be a whole number of contracts")
        if self.tick_size <= 0:
            raise ValueError("tick_size must be positive")
        if isinstance(self.fill_sequence, bool) or not isinstance(self.fill_sequence, int):
            raise ValueError("fill_sequence must be a nonnegative integer")
        if self.fill_sequence < 0:
            raise ValueError("fill_sequence must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class ShadowExecutionComparison:
    """Immutable one-to-one fill comparison; numeric values are observed minus replay."""

    intent_id: str
    submission_id: str
    status: ShadowReconciliationStatus
    fill_sequence: int
    observed_event: ShadowExecutionEvent | None = None
    replay_event: ShadowExecutionEvent | None = None
    quantity_delta: float | None = None
    fill_quantity_delta: float | None = None
    timing_delta_ms: float | None = None
    adverse_slippage_delta_ticks: float | None = None
    fee_delta: float | None = None
    pnl_delta: float | None = None
    position_delta: float | None = None


@dataclass(frozen=True, slots=True)
class ShadowExecutionReconciliation:
    """Deterministic event-level comparison with retained unmatched rows.

    ``matched_sample_count`` counts paired rows with a comparable slippage delta;
    conflicts and unpaired residuals are excluded. Numeric discrepancies remain in
    this sample because their slippage is comparable and should remain measurable.
    """

    schema_version: str
    status: ShadowReconciliationCompleteness
    comparisons: tuple[ShadowExecutionComparison, ...]
    unmatched_observed: tuple[ShadowExecutionEvent, ...]
    unmatched_replay: tuple[ShadowExecutionEvent, ...]
    observed_sample_count: int
    replay_sample_count: int
    matched_sample_count: int
    unmatched_observed_count: int
    unmatched_replay_count: int
    discrepancy_count: int
    provenance_conflict: bool
    observation_hash_mismatch: bool


SHADOW_RECONCILIATION_SCHEMA_VERSION: Final = "qrl.shadow_execution_reconciliation.v3"


@dataclass(frozen=True, slots=True)
class ShadowExecutionProvenance:
    """Frozen scope and lane identity for one shadow execution stream.

    The comparison scope fields bind two streams to the same experiment and market
    context. ``mode`` and source IDs identify a lane and are expected to differ
    between observed shadow and offline replay. ``observation_sha256`` is diagnostic:
    differing observations are reported while execution metrics remain comparable.
    Every digest is a lowercase SHA-256 hex string. ``contract_multiplier`` is
    accepted as a decimal string and canonicalized to fixed-point text; floats,
    non-finite values, and non-positive values are rejected.
    """

    comparison_id: str
    account_scope_sha256: str
    venue: str
    instrument_id: str
    price_currency: str
    account_currency: str
    model_sha256: str
    config_sha256: str
    data_manifest_sha256: str
    market_stream_sha256: str
    tape_sha256: str
    policy_sha256: str
    contract_multiplier: str
    mode: Literal["observed_shadow", "offline_replay"]
    source_run_id: str
    source_event_id: str
    source_fill_id: str
    source_cursor_id: str
    observation_sha256: str | None = None

    def __post_init__(self) -> None:
        """Reject absent scope/source identities and malformed content hashes."""
        for name in (
            "comparison_id",
            "venue",
            "instrument_id",
            "price_currency",
            "account_currency",
            "source_run_id",
            "source_event_id",
            "source_fill_id",
            "source_cursor_id",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.mode not in {"observed_shadow", "offline_replay"}:
            raise ValueError("mode must be observed_shadow or offline_replay")
        if not isinstance(self.contract_multiplier, str) or not self.contract_multiplier.strip():
            raise ValueError("contract_multiplier must be a non-empty decimal string")
        multiplier_text = self.contract_multiplier.strip()
        if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", multiplier_text) is None:
            raise ValueError("contract_multiplier must use decimal numeric syntax")
        try:
            multiplier = Decimal(multiplier_text)
        except (InvalidOperation, ValueError) as exc:
            raise ValueError("contract_multiplier must be a valid decimal string") from exc
        if not multiplier.is_finite() or multiplier <= 0:
            raise ValueError("contract_multiplier must be finite and positive")
        object.__setattr__(self, "contract_multiplier", format(multiplier.normalize(), "f"))
        for name in (
            "account_scope_sha256",
            "model_sha256",
            "config_sha256",
            "data_manifest_sha256",
            "market_stream_sha256",
            "tape_sha256",
            "policy_sha256",
        ):
            _validate_sha256(name, getattr(self, name))
        if self.observation_sha256 is not None:
            _validate_sha256("observation_sha256", self.observation_sha256)


def _validate_sha256(name: str, value: str) -> None:
    """Require a canonical SHA-256 digest.

    Args:
        name: Field name used in the validation error.
        value: Candidate lowercase hexadecimal digest.

    Raises:
        ValueError: If the value is not a 64-character lowercase SHA-256 digest.
    """
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")


def reconcile_shadow_executions(
    observed: Sequence[ShadowExecutionEvent],
    replay: Sequence[ShadowExecutionEvent],
    *,
    observed_provenance: ShadowExecutionProvenance,
    replay_provenance: ShadowExecutionProvenance,
) -> ShadowExecutionReconciliation:
    """Compare fills by caller-assigned sequence within stable intent/submission IDs.

    Provenance scope or lane-mode conflicts suppress all numeric deltas. A duplicate
    sequence on either side is emitted as a conflict with the original rows retained.
    Residual unpaired fills remain in the corresponding unmatched tuple.

    Args:
        observed: Fill events captured from the observed execution path.
        replay: Fill events produced by deterministic replay.
        observed_provenance: Frozen identity supplied by the observed lane.
        replay_provenance: Frozen identity supplied by the replay lane.

    Returns:
        A reconciliation containing paired comparisons, retained unmatched events,
        sample counts, discrepancy count, and overall completeness status.

    Raises:
        TypeError: If either sequence contains a value that is not a
            :class:`ShadowExecutionEvent`.
    """

    def group_events(
        events: Sequence[ShadowExecutionEvent], label: str
    ) -> dict[tuple[str, str], list[ShadowExecutionEvent]]:
        """Group validated events by intent and submission identity.

        Args:
            events: Observed or replayed execution events to group.
            label: Source label used in validation errors.

        Returns:
            Events grouped by ``(intent_id, submission_id)``.

        Raises:
            TypeError: If any input is not a shadow execution event.
        """
        grouped: dict[tuple[str, str], list[ShadowExecutionEvent]] = {}
        for event in events:
            if not isinstance(event, ShadowExecutionEvent):
                raise TypeError(f"{label} events must be ShadowExecutionEvent instances")
            key = (event.intent_id, event.submission_id)
            grouped.setdefault(key, []).append(event)
        return grouped

    if not isinstance(observed_provenance, ShadowExecutionProvenance) or not isinstance(
        replay_provenance, ShadowExecutionProvenance
    ):
        raise TypeError("both lanes require ShadowExecutionProvenance")

    scope_fields = (
        "comparison_id",
        "account_scope_sha256",
        "venue",
        "instrument_id",
        "price_currency",
        "account_currency",
        "model_sha256",
        "config_sha256",
        "data_manifest_sha256",
        "market_stream_sha256",
        "tape_sha256",
        "policy_sha256",
        "contract_multiplier",
    )
    provenance_conflict = (
        observed_provenance.mode != "observed_shadow"
        or replay_provenance.mode != "offline_replay"
        or any(
            getattr(observed_provenance, field) != getattr(replay_provenance, field)
            for field in scope_fields
        )
    )
    observation_hash_mismatch = (
        observed_provenance.observation_sha256 != replay_provenance.observation_sha256
    )

    observed_by_id = group_events(observed, "observed")
    replay_by_id = group_events(replay, "replay")
    comparisons: list[ShadowExecutionComparison] = []
    unmatched_observed: list[ShadowExecutionEvent] = []
    unmatched_replay: list[ShadowExecutionEvent] = []
    for key in sorted(observed_by_id.keys() | replay_by_id.keys()):
        actual_rows = observed_by_id.get(key, [])
        expected_rows = replay_by_id.get(key, [])
        actual_by_sequence: dict[int, list[ShadowExecutionEvent]] = {}
        expected_by_sequence: dict[int, list[ShadowExecutionEvent]] = {}
        for row in actual_rows:
            actual_by_sequence.setdefault(row.fill_sequence, []).append(row)
        for row in expected_rows:
            expected_by_sequence.setdefault(row.fill_sequence, []).append(row)
        conflicted_actual = {
            row for rows in actual_by_sequence.values() if len(rows) > 1 for row in rows
        }
        conflicted_expected = {
            row for rows in expected_by_sequence.values() if len(rows) > 1 for row in rows
        }
        for row in actual_rows:
            if row in conflicted_actual:
                comparisons.append(
                    ShadowExecutionComparison(
                        *key, "conflict", row.fill_sequence, observed_event=row
                    )
                )
        for row in expected_rows:
            if row in conflicted_expected:
                comparisons.append(
                    ShadowExecutionComparison(*key, "conflict", row.fill_sequence, replay_event=row)
                )
        actual_unique = {seq: rows[0] for seq, rows in actual_by_sequence.items() if len(rows) == 1}
        expected_unique = {
            seq: rows[0] for seq, rows in expected_by_sequence.items() if len(rows) == 1
        }
        for seq in sorted(actual_unique.keys() | expected_unique.keys()):
            actual = actual_unique.get(seq)
            expected = expected_unique.get(seq)
            if actual is None:
                if expected is not None:
                    unmatched_replay.append(expected)
                continue
            if expected is None:
                unmatched_observed.append(actual)
                continue
            if provenance_conflict:
                comparisons.append(
                    ShadowExecutionComparison(
                        *key, "conflict", seq, observed_event=actual, replay_event=expected
                    )
                )
                continue
            if actual.side != expected.side:
                comparisons.append(
                    ShadowExecutionComparison(
                        *key, "conflict", seq, observed_event=actual, replay_event=expected
                    )
                )
                continue
            if actual.tick_size != expected.tick_size:
                comparisons.append(
                    ShadowExecutionComparison(
                        *key, "conflict", seq, observed_event=actual, replay_event=expected
                    )
                )
                continue
            actual_time = pd.Timestamp(actual.event_time)
            expected_time = pd.Timestamp(expected.event_time)
            adverse_direction = 1.0 if actual.side == "BUY" else -1.0
            quantity_delta = actual.quantity - expected.quantity
            fill_quantity_delta = actual.fill_quantity - expected.fill_quantity
            timing_delta_ms = (actual_time - expected_time).total_seconds() * 1000.0
            adverse_slippage_delta_ticks = (
                (actual.fill_price - expected.fill_price) * adverse_direction / actual.tick_size
            )
            fee_delta = actual.fee - expected.fee
            pnl_delta = actual.pnl - expected.pnl
            position_delta = actual.position_after - expected.position_after
            comparison_status: ShadowReconciliationStatus = (
                "matched"
                if all(
                    value == 0.0
                    for value in (
                        quantity_delta,
                        fill_quantity_delta,
                        timing_delta_ms,
                        adverse_slippage_delta_ticks,
                        fee_delta,
                        pnl_delta,
                        position_delta,
                    )
                )
                else "discrepancy"
            )
            comparisons.append(
                ShadowExecutionComparison(
                    intent_id=key[0],
                    submission_id=key[1],
                    status=comparison_status,
                    fill_sequence=seq,
                    observed_event=actual,
                    replay_event=expected,
                    quantity_delta=quantity_delta,
                    fill_quantity_delta=fill_quantity_delta,
                    timing_delta_ms=timing_delta_ms,
                    adverse_slippage_delta_ticks=adverse_slippage_delta_ticks,
                    fee_delta=fee_delta,
                    pnl_delta=pnl_delta,
                    position_delta=position_delta,
                )
            )
    unmatched_observed_tuple = tuple(unmatched_observed)
    unmatched_replay_tuple = tuple(unmatched_replay)
    discrepancy_count = sum(item.status != "matched" for item in comparisons)
    has_conflicts = any(item.status == "conflict" for item in comparisons)
    reconciliation_status: ShadowReconciliationCompleteness = (
        "discrepancy"
        if discrepancy_count or has_conflicts or provenance_conflict
        else "incomplete"
        if unmatched_observed_tuple or unmatched_replay_tuple
        else "incomplete"
        if not observed or not replay
        else "reconciled"
    )
    return ShadowExecutionReconciliation(
        schema_version=SHADOW_RECONCILIATION_SCHEMA_VERSION,
        status=reconciliation_status,
        comparisons=tuple(comparisons),
        unmatched_observed=unmatched_observed_tuple,
        unmatched_replay=unmatched_replay_tuple,
        observed_sample_count=len(observed),
        replay_sample_count=len(replay),
        matched_sample_count=sum(
            item.adverse_slippage_delta_ticks is not None for item in comparisons
        ),
        unmatched_observed_count=len(unmatched_observed_tuple),
        unmatched_replay_count=len(unmatched_replay_tuple),
        discrepancy_count=discrepancy_count,
        provenance_conflict=provenance_conflict,
        observation_hash_mismatch=observation_hash_mismatch,
    )


def build_shadow_discrepancy_report(
    reconciliation: ShadowExecutionReconciliation,
    *,
    observed_rows: Sequence[Mapping[str, Any]] = (),
    replay_rows: Sequence[Mapping[str, Any]] = (),
    allowed_row_statuses: frozenset[str],
    minimum_matched_samples: int,
    maximum_p95_absolute_slippage_ticks: float,
    bootstrap_samples: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Summarize matched fill gaps and retain non-fill and unmatched outcomes.

    Invalid or incomplete reconciliations, insufficient matched samples, and a
    breached p95 tolerance block the software comparison decision. Observed and
    replay rows are preserved verbatim so refused and no-trade outcomes remain
    visible beside fill comparisons.

    Args:
        reconciliation: Matched-fill and unmatched-row result to summarize.
        observed_rows: Observed shadow rows whose statuses must be allowlisted.
        replay_rows: Offline replay rows whose statuses must be allowlisted.
        allowed_row_statuses: Explicit statuses accepted for both row sources.
        minimum_matched_samples: Minimum paired fills required for a descriptive result.
        maximum_p95_absolute_slippage_ticks: Nonnegative p95 absolute gap limit in ticks.
        bootstrap_samples: Number of bootstrap draws for the mean signed gap interval.
        seed: Random seed for the bootstrap resampling sequence.

    Returns:
        A JSON-compatible report of counts, slippage summaries, blockers, and status.
    """
    if not allowed_row_statuses or any(not item.strip() for item in allowed_row_statuses):
        raise ValueError("allowed_row_statuses must be a non-empty set of explicit statuses")
    if minimum_matched_samples <= 0 or bootstrap_samples <= 0:
        raise ValueError("sample counts must be positive")
    if (
        not math.isfinite(maximum_p95_absolute_slippage_ticks)
        or maximum_p95_absolute_slippage_ticks < 0
    ):
        raise ValueError("maximum p95 tolerance must be finite and nonnegative")
    slippage = np.asarray(
        [
            float(item.adverse_slippage_delta_ticks)
            for item in reconciliation.comparisons
            if item.adverse_slippage_delta_ticks is not None
        ],
        dtype=np.float64,
    )
    sample_count = int(slippage.size)
    p95 = float(np.percentile(np.abs(slippage), 95)) if sample_count else None
    signed_bias = float(np.mean(slippage)) if sample_count else None
    mean_absolute_gap = float(np.mean(np.abs(slippage))) if sample_count else None
    interval: list[float] | None = None
    if sample_count:
        rng = np.random.default_rng(seed)
        bootstrap_means = np.empty(bootstrap_samples, dtype=np.float64)
        for index in range(bootstrap_samples):
            bootstrap_means[index] = np.mean(rng.choice(slippage, size=sample_count, replace=True))
        interval = [float(value) for value in np.percentile(bootstrap_means, [2.5, 97.5])]
    unmatched_count = (
        reconciliation.unmatched_observed_count + reconciliation.unmatched_replay_count
    )
    total_count = reconciliation.observed_sample_count + reconciliation.replay_sample_count
    unmatched_rate = float(unmatched_count / total_count) if total_count else 0.0
    blockers: list[str] = []
    for lane, rows in (("observed_shadow", observed_rows), ("offline_replay", replay_rows)):
        for index, row in enumerate(rows):
            status = row.get("status")
            if not isinstance(status, str) or status not in allowed_row_statuses:
                blockers.append(f"{lane}_row_{index}_has_missing_or_unknown_status")
    if reconciliation.status == "incomplete":
        blockers.append("reconciliation_incomplete")
    if reconciliation.provenance_conflict:
        blockers.append("provenance_conflict")
    if sample_count < minimum_matched_samples:
        blockers.append("insufficient_matched_samples")
    if p95 is not None and p95 > maximum_p95_absolute_slippage_ticks:
        blockers.append("p95_slippage_tolerance_exceeded")
    blockers.append("acceptance_policy_unregistered")
    return {
        "schema_version": "qrl.shadow_execution_discrepancy_report.v1",
        "status": "blocked",
        "decision_type": "descriptive_only",
        "acceptance_policy_id": None,
        "allowed_row_statuses": sorted(allowed_row_statuses),
        "blockers": blockers,
        "metrics": {
            "matched_sample_count": sample_count,
            "mean_absolute_slippage_gap_ticks": mean_absolute_gap,
            "signed_slippage_bias_ticks": signed_bias,
            "p95_absolute_slippage_gap_ticks": p95,
            "signed_bias_95_percentile_interval_ticks": interval,
            "unmatched_event_count": unmatched_count,
            "unmatched_rate_over_both_lanes": unmatched_rate,
            "discrepancy_count": reconciliation.discrepancy_count,
            "reconciliation_status": reconciliation.status,
            "descriptive_minimum_matched_samples": minimum_matched_samples,
            "descriptive_maximum_p95_absolute_slippage_ticks": maximum_p95_absolute_slippage_ticks,
        },
        "comparisons": [asdict(item) for item in reconciliation.comparisons],
        "unmatched_observed": [asdict(item) for item in reconciliation.unmatched_observed],
        "unmatched_replay": [asdict(item) for item in reconciliation.unmatched_replay],
        "observed_rows": [dict(item) for item in observed_rows],
        "replay_rows": [dict(item) for item in replay_rows],
    }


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
