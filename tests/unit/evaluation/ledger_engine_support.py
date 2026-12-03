"""Shared fixture ledgers for the episode-ledger engine tests.

Every fixture is plain Python data. The same data is written to a chunked
ledger for the engine and handed to the existing pandas adapter for the
differential check, so both paths see identical inputs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evaluation.ledger import EpisodeLedgerSpec, write_episode_ledger
from evaluation.metrics.performance import (
    PerformanceMetrics,
    account_path_metric_inputs,
    calculate_metrics,
)


@dataclass(frozen=True)
class Fixture:
    """One episode expressed as ledger tables and run-level fields.

    Attributes:
        name: Stable identifier used in test ids.
        spec: Run-level fields.
        equity: End-of-bar equity values.
        trades: Position lifecycle rows.
        account_state: Account snapshot rows.
        breach_events: Breach rows, or ``None`` when breaches were not recorded.
        extra: Optional keyword overrides for the ledger writer.
    """

    name: str
    spec: EpisodeLedgerSpec
    equity: Sequence[float | None]
    trades: Sequence[Mapping[str, Any]] = ()
    account_state: Sequence[Mapping[str, Any]] = ()
    breach_events: Sequence[Mapping[str, Any]] | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)


def spec(
    *,
    initial: float = 100.0,
    periods_per_year: int = 4,
    n_sessions: int = 2,
    n_breach_sessions: int | None = 0,
    breach_count: int = 0,
    completed: bool | None = True,
    trace_complete: bool = True,
) -> EpisodeLedgerSpec:
    """Build a run-level spec with fixture defaults.

    Args:
        initial: Initial balance.
        periods_per_year: Annualisation basis.
        n_sessions: Session count.
        n_breach_sessions: Breached sessions when known.
        breach_count: Caller-supplied breach count.
        completed: Declared split completion.
        trace_complete: Whether the account trace is complete.

    Returns:
        The spec.
    """
    return EpisodeLedgerSpec(
        initial_balance=initial,
        periods_per_year=periods_per_year,
        n_sessions=n_sessions,
        n_breach_sessions=n_breach_sessions,
        breach_count=breach_count,
        completed_data_split=completed,
        account_state_trace_complete=trace_complete,
    )


def lifecycle(
    position_id: str | None,
    event_type: str,
    *,
    pnl: float | None = None,
    net_pnl: float | None = None,
    complete: bool | None = None,
    position_net: float | None = None,
) -> dict[str, Any]:
    """Build one position lifecycle row.

    Args:
        position_id: Position identifier, or ``None`` for a legacy row.
        event_type: Event type such as ``open`` or ``close``.
        pnl: Realized PnL of the fill.
        net_pnl: Net PnL of the fill.
        complete: Explicit completion marker.
        position_net: Position-level net PnL summary.

    Returns:
        The row mapping.
    """
    return {
        "position_id": position_id,
        "type": event_type,
        "pnl": pnl,
        "net_pnl": net_pnl,
        "position_complete": complete,
        "position_net_pnl": position_net,
    }


def snapshot(
    session: int | None,
    equity: float | None,
    start: float | None,
    payouts: float | None = 0.0,
) -> dict[str, Any]:
    """Build one account snapshot row.

    Args:
        session: Session identifier.
        equity: Equity at the snapshot.
        start: Session opening equity.
        payouts: Cumulative payouts.

    Returns:
        The row mapping.
    """
    return {
        "session_id": session,
        "equity": equity,
        "session_start_equity": start,
        "cumulative_payouts": payouts,
    }


def write(fixture: Fixture, root: Path, *, chunk_rows: int = 1_000_000) -> Path:
    """Write a fixture as a chunked ledger.

    Args:
        fixture: Fixture to write.
        root: Parent directory; the ledger is created at ``root / fixture.name``.
        chunk_rows: Maximum rows per chunk.

    Returns:
        The ledger directory.
    """
    directory = root / fixture.name
    write_episode_ledger(
        directory,
        fixture.spec,
        equity=fixture.equity,
        trades=fixture.trades,
        account_state=fixture.account_state,
        breach_events=fixture.breach_events,
        chunk_rows=chunk_rows,
        **dict(fixture.extra),
    )
    return directory


def existing_metrics(fixture: Fixture) -> PerformanceMetrics:
    """Compute the fixture through the existing pandas adapter.

    The breach count is aligned with the adapter, which uses the breached session
    count as the compatibility count. Fixtures that set them differently must be
    compared through :func:`existing_compute_metrics` instead.

    Args:
        fixture: Fixture to evaluate.

    Returns:
        The existing metric set.

    Raises:
        ValueError: Propagated from the existing path when the equity is invalid.
    """
    trades = pd.DataFrame(list(fixture.trades)) if fixture.trades else None
    trace = pd.DataFrame(list(fixture.account_state)) if fixture.account_state else None
    result: dict[str, Any] = {
        "account_state_trace": trace,
        "account_state_trace_complete": fixture.spec.account_state_trace_complete,
        "breach_events": None if fixture.breach_events is None else list(fixture.breach_events),
        "completed_data_split": fixture.spec.completed_data_split,
    }
    return calculate_metrics(
        pd.Series(list(fixture.equity), dtype=float),
        trades=trades,
        n_sessions=fixture.spec.n_sessions,
        n_breach_sessions=fixture.spec.n_breach_sessions,
        periods_per_year=fixture.spec.periods_per_year,
        initial_balance=fixture.spec.initial_balance,
        **account_path_metric_inputs(result),
    )


def existing_compute_metrics(fixture: Fixture) -> PerformanceMetrics:
    """Compute the fixture through the lower-level existing ``compute_metrics``.

    Args:
        fixture: Fixture to evaluate.

    Returns:
        The existing metric set with the fixture's own breach count.

    Raises:
        ValueError: Propagated from the existing path when the equity is invalid.
    """
    from evaluation.metrics.performance import completed_position_trade_pnls, compute_metrics

    records = [dict(row) for row in fixture.trades]
    pnls, _, _ = completed_position_trade_pnls(records)
    trace = [dict(row) for row in fixture.account_state] if fixture.account_state else None
    if not fixture.spec.account_state_trace_complete:
        trace = None
    return compute_metrics(
        np.asarray(list(fixture.equity), dtype=float),
        initial_balance=fixture.spec.initial_balance,
        trade_pnls=pnls,
        periods_per_year=fixture.spec.periods_per_year,
        breach_count=fixture.spec.breach_count,
        n_sessions=fixture.spec.n_sessions,
        n_breach_sessions=fixture.spec.n_breach_sessions,
        account_state_trace=trace,
        breach_events=None if fixture.breach_events is None else list(fixture.breach_events),
        completed_data_split=fixture.spec.completed_data_split,
    )


def same_value(left: object, right: object, *, rel: float = 1e-12) -> bool:
    """Compare two metric values, treating equal infinities and NaNs as equal.

    Args:
        left: Value from one path.
        right: Value from the other path.
        rel: Relative tolerance for finite floats.

    Returns:
        Whether the values agree.
    """
    if left is None or right is None:
        return left is right
    if isinstance(left, float) and isinstance(right, float):
        if math.isnan(left) or math.isnan(right):
            return math.isnan(left) and math.isnan(right)
        if math.isinf(left) or math.isinf(right):
            return left == right
        return math.isclose(left, right, rel_tol=rel, abs_tol=1e-12)
    if isinstance(left, bool) or isinstance(right, bool):
        return bool(left) == bool(right)
    return left == right
