"""Evaluate one chunked episode ledger into a typed record.

The engine applies the same metric definitions as
:func:`evaluation.metrics.performance.compute_metrics` and reuses its
completed-position reduction, so one lifecycle rule has one implementation.
It differs from the existing path in two deliberate ways:

- Invalid episode data (missing, non-finite, or non-positive equity) yields an
  ``invalid`` record instead of an exception, so the outcome is preserved.
- Each episode carries explicit outcome flags (breached, incomplete, no-trade,
  negative). Nothing is filtered out by these flags.

Invalid run-level fields and structurally corrupt ledgers still raise, because
an unverifiable ledger cannot be evaluated at all.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from evaluation.metrics.performance import (
    METRIC_DEFINITION_VERSION,
    completed_position_trade_pnls,
)

from .accumulators import (
    PAYOUT_BOUNDARY_TOLERANCE,
    AccountTraceAccumulator,
    EquityPathAccumulator,
    float_column,
)
from .reader import DEFAULT_BATCH_ROWS, EpisodeLedger, open_episode_ledger
from .record import (
    ENGINE_VERSION,
    RECORD_SCHEMA_VERSION,
    EpisodeMetrics,
    EvaluationRecord,
    OutcomeStatus,
)


def evaluate_episode_ledger(
    directory: str | Path, *, batch_rows: int = DEFAULT_BATCH_ROWS
) -> EvaluationRecord:
    """Evaluate one committed episode ledger.

    Every table is streamed in full, so chunk checksums and index contiguity
    are verified even for tables a given outcome does not use.

    Args:
        directory: Committed episode ledger directory.
        batch_rows: Maximum rows decoded per batch for the equity table.

    Returns:
        Typed record for the episode, with its status, flags, and metrics when valid.

    Raises:
        EpisodeLedgerError: If the manifest or a chunk fails validation.
    """
    ledger = open_episode_ledger(directory)
    equity = EquityPathAccumulator(initial_balance=float(ledger.spec.initial_balance))
    for batch in ledger.iter_batches("equity", batch_rows=batch_rows):
        equity.add(float_column(batch, "equity"))

    trace = AccountTraceAccumulator()
    for batch in ledger.iter_batches("account_state"):
        trace.add(batch)

    trade_rows: list[dict[str, Any]] = []
    for batch in ledger.iter_batches("trades"):
        trade_rows.extend(batch.to_pylist())

    breach_rows: list[dict[str, Any]] = []
    for batch in ledger.iter_batches("breach_events"):
        breach_rows.extend(batch.to_pylist())
    breach_events: list[dict[str, Any]] | None = (
        breach_rows if ledger.breach_events_recorded else None
    )

    if not ledger.trades_completion_marker_recorded:
        # Legacy rows carry no marker. Dropping the key lets the shared reduction infer
        # completion from the events exactly as it does for legacy records.
        for row in trade_rows:
            row.pop("position_complete", None)

    pnls, fill_count, incomplete_positions = completed_position_trade_pnls(trade_rows)
    return _classify_and_assemble(
        ledger,
        equity=equity,
        trace=trace if ledger.spec.account_state_trace_complete else None,
        trade_pnls=pnls,
        fill_count=fill_count,
        incomplete_positions=incomplete_positions,
        breach_events=breach_events,
    )


def _classify_and_assemble(
    ledger: EpisodeLedger,
    *,
    equity: EquityPathAccumulator,
    trace: AccountTraceAccumulator | None,
    trade_pnls: list[float],
    fill_count: int,
    incomplete_positions: int,
    breach_events: Sequence[Mapping[str, Any]] | None,
) -> EvaluationRecord:
    """Assign the outcome flags and status, and compute metrics for valid episodes.

    Args:
        ledger: Opened ledger, used for run-level fields and identity.
        equity: Accumulated equity path.
        trace: Accumulated account trace, or ``None`` when the trace is incomplete.
        trade_pnls: PnLs of completed positions, in position order.
        fill_count: Realized fill rows contributing to completed positions.
        incomplete_positions: Positions opened but never finally closed.
        breach_events: Breach events, or ``None`` when breaches were not recorded.

    Returns:
        The episode record.
    """
    spec = ledger.spec
    breach_total = len(breach_events) if breach_events is not None else 0
    is_breached = spec.breach_count > 0 or breach_total > 0
    incomplete_reasons: list[str] = []
    if spec.completed_data_split is not True:
        incomplete_reasons.append("completed_data_split_not_true")
    if incomplete_positions > 0:
        incomplete_reasons.append("positions_open_without_final_close")
    is_incomplete = bool(incomplete_reasons)
    is_no_trade = fill_count == 0
    n_trades = len(trade_pnls)

    if equity.invalid_reason is not None or equity.curve_length == 0:
        invalid_reason = equity.invalid_reason or "no_equity_observations"
        return _record(
            ledger,
            status="invalid",
            reasons=(invalid_reason,),
            is_breached=is_breached,
            is_incomplete=is_incomplete,
            is_no_trade=is_no_trade,
            is_negative=None,
            trade_statistics_defined=False,
            metrics=None,
        )

    metrics = _episode_metrics(
        breach_count=spec.breach_count,
        n_breach_sessions=spec.n_breach_sessions,
        n_sessions=spec.n_sessions,
        periods_per_year=spec.periods_per_year,
        initial_balance=float(spec.initial_balance),
        completed_data_split=spec.completed_data_split,
        equity=equity,
        trade_pnls=trade_pnls,
        fill_count=fill_count,
        incomplete_positions=incomplete_positions,
        trace=trace,
        breach_events=breach_events,
    )
    status: OutcomeStatus
    if is_breached:
        status = "breached"
    elif is_incomplete:
        status = "incomplete"
    elif is_no_trade:
        status = "no_trade"
    else:
        status = "complete"
    reasons: list[str] = []
    if is_breached:
        reasons.append("breach_recorded")
    reasons.extend(incomplete_reasons)
    return _record(
        ledger,
        status=status,
        reasons=tuple(reasons),
        is_breached=is_breached,
        is_incomplete=is_incomplete,
        is_no_trade=is_no_trade,
        is_negative=metrics.total_pnl < 0.0,
        trade_statistics_defined=n_trades > 0,
        metrics=metrics,
    )


def _record(
    ledger: EpisodeLedger,
    *,
    status: OutcomeStatus,
    reasons: tuple[str, ...],
    is_breached: bool,
    is_incomplete: bool,
    is_no_trade: bool,
    is_negative: bool | None,
    trade_statistics_defined: bool,
    metrics: EpisodeMetrics | None,
) -> EvaluationRecord:
    """Build the record envelope shared by every outcome.

    Args:
        ledger: Source ledger.
        status: Primary outcome label.
        reasons: Machine-readable reasons.
        is_breached: Hard-breach flag.
        is_incomplete: Incomplete-outcome flag.
        is_no_trade: No-realized-fill flag.
        is_negative: Negative-PnL flag, or ``None`` when invalid.
        trade_statistics_defined: Whether any completed position exists.
        metrics: Metrics, or ``None`` for an invalid episode.

    Returns:
        The evaluation record.
    """
    return EvaluationRecord(
        schema_version=RECORD_SCHEMA_VERSION,
        engine_version=ENGINE_VERSION,
        metric_definition_version=METRIC_DEFINITION_VERSION,
        ledger_identity=ledger.identity,
        ledger_rows=dict(ledger.table_rows),
        status=status,
        reasons=reasons,
        is_invalid=status == "invalid",
        is_breached=is_breached,
        is_incomplete=is_incomplete,
        is_no_trade=is_no_trade,
        is_negative=is_negative,
        trade_statistics_defined=trade_statistics_defined,
        metrics=metrics,
    )


def _episode_metrics(
    *,
    breach_count: int,
    n_breach_sessions: int | None,
    n_sessions: int,
    periods_per_year: int,
    initial_balance: float,
    completed_data_split: bool | None,
    equity: EquityPathAccumulator,
    trade_pnls: list[float],
    fill_count: int,
    incomplete_positions: int,
    trace: AccountTraceAccumulator | None,
    breach_events: Sequence[Mapping[str, Any]] | None,
) -> EpisodeMetrics:
    """Compute the standard metric set for a valid episode.

    Args:
        breach_count: Caller-supplied breach count.
        n_breach_sessions: Distinct breached sessions when known.
        n_sessions: Number of sessions in the run.
        periods_per_year: Annualisation basis.
        initial_balance: Balance before the first bar.
        completed_data_split: Whether the declared split end was reached.
        equity: Accumulated equity path, valid by construction.
        trade_pnls: PnLs of completed positions.
        fill_count: Realized fill rows.
        incomplete_positions: Open positions without a final close.
        trace: Complete account trace, or ``None``.
        breach_events: Breach events, or ``None``.

    Returns:
        The episode metrics.
    """
    last_equity = equity.last_equity
    if last_equity is None:  # pragma: no cover - guarded by the caller's curve-length check
        raise ValueError("equity path has no observations")
    total_pnl = float(last_equity - initial_balance)
    returns = equity.returns
    years = returns.count / periods_per_year
    if years > 0:
        annualised_log = (math.log(last_equity) - math.log(initial_balance)) / years
        try:
            annualised = math.expm1(annualised_log)
        except OverflowError:
            annualised = math.inf if annualised_log > 0.0 else -1.0
    else:
        annualised = 0.0
    max_drawdown = equity.finalize_drawdown()
    if max_drawdown > 0.0:
        calmar: float | None = float(annualised / max_drawdown)
    elif annualised > 0.0:
        calmar = math.inf
    else:
        calmar = None

    sharpe: float | None = None
    sortino: float | None = None
    if returns.count >= 2:
        std = math.sqrt(returns.m2 / (returns.count - 1))
        if math.isfinite(std) and std != 0.0:
            sharpe = float(returns.mean / std * math.sqrt(periods_per_year))
        downside_std = math.sqrt(returns.downside_sq_sum / returns.count)
        if not math.isfinite(downside_std):
            sortino = None
        elif downside_std == 0.0:
            if returns.mean > 0.0:
                sortino = math.inf
        else:
            sortino = float(returns.mean / downside_std * math.sqrt(periods_per_year))

    pnls = np.asarray(trade_pnls, dtype=float)
    profit_factor, win_rate, expectancy = _trade_statistics(pnls)
    breach = _breach_fields(
        breach_events,
        breach_count=breach_count,
        n_breach_sessions=n_breach_sessions,
        n_sessions=n_sessions,
    )
    path = _account_path_fields(
        trace,
        breach_events,
        breach_count=breach_count,
        completed_data_split=completed_data_split,
    )
    return EpisodeMetrics(
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        max_drawdown=max_drawdown,
        total_return_pct=float(total_pnl / initial_balance * 100.0),
        total_pnl=total_pnl,
        profit_factor=profit_factor,
        win_rate=win_rate,
        expectancy=expectancy,
        n_trades=int(pnls.size),
        fill_count=fill_count,
        incomplete_positions=incomplete_positions,
        breach_count=breach_count,
        breach_event_count=breach["breach_event_count"],
        breach_event_count_availability=breach["breach_event_count_availability"],
        breach_session_count=breach["breach_session_count"],
        breach_rate=breach["breach_rate"],
        breach_rate_availability=breach["breach_rate_availability"],
        turnover=float(pnls.size / equity.curve_length),
        max_consec_loss=_max_consecutive_losses(pnls),
        avg_trade=expectancy,
        daily_return_count=path["daily_return_count"],
        daily_return_mean_pct=path["daily_return_mean_pct"],
        daily_return_std_pct=path["daily_return_std_pct"],
        daily_return_min_pct=path["daily_return_min_pct"],
        daily_return_max_pct=path["daily_return_max_pct"],
        daily_return_availability=path["daily_return_availability"],
        time_to_ruin_sessions=path["time_to_ruin_sessions"],
        ruin_event_observed=path["ruin_event_observed"],
        ruin_time_censored=path["ruin_time_censored"],
        time_to_ruin_availability=path["time_to_ruin_availability"],
        periods_per_year=periods_per_year,
    )


def _trade_statistics(pnls: NDArray[np.float64]) -> tuple[float | None, float, float]:
    """Return profit factor, win rate, and expectancy with the existing conventions.

    An empty set of completed positions reports ``None`` profit factor and zero
    win rate/expectancy, and a set with no losses reports an infinite profit factor
    (``None`` when there are also no gains).

    Args:
        pnls: PnLs of completed positions.

    Returns:
        Profit factor, win rate, and expectancy.
    """
    count = int(pnls.size)
    if count == 0:
        return None, 0.0, 0.0
    gains = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    gross_loss = float(-losses.sum())
    profit_factor: float | None
    if gross_loss == 0.0:
        profit_factor = math.inf if gains.size else None
    else:
        profit_factor = float(gains.sum() / gross_loss)
    return profit_factor, float(gains.size / count), float(pnls.mean())


def _max_consecutive_losses(pnls: NDArray[np.float64]) -> int:
    """Return the longest run of consecutive negative PnLs.

    Args:
        pnls: PnLs of completed positions in order.

    Returns:
        Length of the longest losing streak.
    """
    longest = current = 0
    for value in pnls.tolist():
        if value < 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _breach_fields(
    breach_events: Sequence[Mapping[str, Any]] | None,
    *,
    breach_count: int,
    n_breach_sessions: int | None,
    n_sessions: int,
) -> dict[str, Any]:
    """Derive breach counts, session counts, and rates with their availability reasons.

    Args:
        breach_events: Breach events, or ``None`` when not recorded.
        breach_count: Caller-supplied breach count.
        n_breach_sessions: Caller-supplied distinct breached session count.
        n_sessions: Number of sessions in the run.

    Returns:
        Mapping with the breach metric keys of :class:`EpisodeMetrics`.
    """
    session_count: int | None = n_breach_sessions
    rate_availability: str | None = None
    event_count: int | None = None
    event_availability: str | None = "breach_event_history_unavailable"
    if breach_events is None and breach_count == 0:
        event_count = 0
        event_availability = None
    elif breach_events is not None:
        event_count = len(breach_events)
        event_availability = None
        session_ids: set[int] = set()
        sessions_valid = True
        for event in breach_events:
            session_id = event.get("session_id")
            if session_id is None:
                sessions_valid = False
                continue
            session_ids.add(int(session_id))
        if not sessions_valid:
            session_count = None
            rate_availability = "breach_event_session_id_missing_or_invalid"
        elif n_breach_sessions is not None and n_breach_sessions != len(session_ids):
            session_count = None
            rate_availability = "breach_session_count_disagrees_with_events"
        else:
            session_count = len(session_ids)

    if rate_availability is None:
        if session_count is None:
            rate_availability = "distinct_breach_session_count_unavailable"
        elif n_sessions == 0:
            rate_availability = "no_sessions_for_denominator"
        elif session_count > n_sessions:
            session_count = None
            rate_availability = "breach_session_count_exceeds_session_count"
    rate = session_count / n_sessions if session_count is not None and n_sessions > 0 else None
    return {
        "breach_event_count": event_count,
        "breach_event_count_availability": event_availability,
        "breach_session_count": session_count,
        "breach_rate": rate,
        "breach_rate_availability": rate_availability,
    }


def _account_path_fields(
    trace: AccountTraceAccumulator | None,
    breach_events: Sequence[Mapping[str, Any]] | None,
    *,
    breach_count: int,
    completed_data_split: bool | None,
) -> dict[str, Any]:
    """Derive session returns and right-censored time-to-ruin from the account trace.

    Daily returns are unavailable when the trace is missing or invalid, when a
    payout crosses a session boundary without unambiguous attribution, or when a
    closed session has a non-positive opening or closing value. Time-to-ruin is
    the number of observed sessions through the first breach, or is censored at
    the observed session count for a path with no breach.

    Args:
        trace: Accumulated account trace, or ``None`` when it is not complete.
        breach_events: Ordered breach events, or ``None`` when not recorded.
        breach_count: Caller-supplied breach count.
        completed_data_split: Whether the declared split end was reached.

    Returns:
        Mapping with the account-path keys of :class:`EpisodeMetrics`.
    """
    unavailable: dict[str, Any] = {
        "daily_return_count": None,
        "daily_return_mean_pct": None,
        "daily_return_std_pct": None,
        "daily_return_min_pct": None,
        "daily_return_max_pct": None,
        "time_to_ruin_sessions": None,
        "ruin_event_observed": None,
        "ruin_time_censored": None,
        "daily_return_availability": "account_state_trace_missing_or_invalid",
        "time_to_ruin_availability": "account_state_trace_missing_or_invalid",
    }
    if trace is None or trace.invalid_reason is not None or not trace.groups:
        return unavailable
    groups = trace.groups
    result = dict(unavailable)
    result["time_to_ruin_availability"] = "breach_event_history_unavailable"

    ambiguous = not math.isclose(groups[0].first_payout, 0.0, abs_tol=PAYOUT_BOUNDARY_TOLERANCE)
    for previous, current in zip(groups, groups[1:], strict=False):
        if not math.isclose(
            previous.last_payout,
            current.first_payout,
            rel_tol=0.0,
            abs_tol=PAYOUT_BOUNDARY_TOLERANCE,
        ):
            ambiguous = True

    daily: list[float] = []
    if not ambiguous:
        complete_count = len(groups) if completed_data_split is True else len(groups) - 1
        for group in groups[: max(0, complete_count)]:
            opening = group.first_start + group.first_payout
            closing = group.last_equity + group.last_payout
            if opening <= 0.0 or closing <= 0.0:
                return dict(
                    unavailable, time_to_ruin_availability="breach_event_history_unavailable"
                )
            daily.append((closing / opening - 1.0) * 100.0)
        result["daily_return_availability"] = None if daily else "no_complete_session_outcomes"
    else:
        result["daily_return_availability"] = "payout_boundary_attribution_ambiguous"

    result["daily_return_count"] = len(daily)
    if daily:
        values = np.asarray(daily, dtype=float)
        result["daily_return_mean_pct"] = float(values.mean())
        result["daily_return_min_pct"] = float(values.min())
        result["daily_return_max_pct"] = float(values.max())
        if values.size >= 2:
            result["daily_return_std_pct"] = float(values.std(ddof=1))

    if breach_events is None:
        return result
    if breach_events:
        positions = trace.positions
        event_positions: list[int] = []
        for event in breach_events:
            session_id = event.get("session_id")
            if session_id is None:
                result["time_to_ruin_availability"] = "breach_event_session_id_missing_or_invalid"
                return result
            position = positions.get(int(session_id))
            if position is None:
                result["time_to_ruin_availability"] = "breach_session_not_in_account_trace"
                return result
            event_positions.append(position)
        result["time_to_ruin_sessions"] = min(event_positions) + 1
        result["ruin_event_observed"] = True
        result["ruin_time_censored"] = False
        result["time_to_ruin_availability"] = None
    else:
        if breach_count > 0:
            result["time_to_ruin_availability"] = "breach_count_without_event_timing"
            return result
        result["time_to_ruin_sessions"] = len(groups)
        result["ruin_event_observed"] = False
        result["ruin_time_censored"] = True
        result["time_to_ruin_availability"] = None
    return result
