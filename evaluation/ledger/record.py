"""Typed evaluation record produced by the episode-ledger engine.

Metric fields share their names with :class:`evaluation.metrics.performance.PerformanceMetrics`
so the two paths can be compared field by field. ``None`` means the value is
undefined or unavailable for that episode; a value is never zero-filled to
stand in for missing evidence. Trade statistics that the existing definitions
report as ``0.0`` for an episode with no completed trade are kept as those
values, and ``trade_statistics_defined`` states that they are conventions.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Final, Literal

OutcomeStatus = Literal["complete", "breached", "incomplete", "no_trade", "invalid"]

RECORD_SCHEMA_VERSION: Final = "qrl.evaluation_record.v1"
ENGINE_VERSION: Final = "qrl.evaluation_engine.v1"


@dataclass(frozen=True)
class EpisodeMetrics:
    """Standard metric set for one valid episode.

    Attributes:
        sharpe: Annualised Sharpe ratio of bar returns.
        sortino: Annualised Sortino ratio of bar returns.
        calmar: Annualised log-return divided by maximum drawdown.
        max_drawdown: Largest peak-to-trough decline as a fraction in ``[0, 1]``.
        total_return_pct: Final PnL as a percentage of the initial balance.
        total_pnl: Final equity minus the initial balance.
        profit_factor: Gross gains over gross losses of completed positions.
        win_rate: Fraction of completed positions with positive PnL.
        expectancy: Mean PnL of completed positions.
        n_trades: Number of completed positions.
        fill_count: Realized fill rows contributing to completed positions.
        incomplete_positions: Positions opened but without a final close.
        breach_count: Caller-supplied breach count retained for compatibility.
        breach_event_count: Number of breach events, when the history is recorded.
        breach_event_count_availability: Reason the event count is unavailable.
        breach_session_count: Distinct sessions with a breach, when known.
        breach_rate: Breached sessions divided by sessions, when known.
        breach_rate_availability: Reason the breach rate is unavailable, or ``None``.
        turnover: Completed positions per equity observation.
        max_consec_loss: Longest streak of negative completed-position PnLs.
        avg_trade: Same value as ``expectancy``, kept for consumers of the old name.
        daily_return_count: Number of closed sessions with a daily return.
        daily_return_mean_pct: Mean daily return in percent.
        daily_return_std_pct: Sample standard deviation of daily returns in percent.
        daily_return_min_pct: Smallest daily return in percent.
        daily_return_max_pct: Largest daily return in percent.
        daily_return_availability: Reason daily returns are unavailable, or ``None``.
        time_to_ruin_sessions: Sessions through the first breach, or right-censored count.
        ruin_event_observed: Whether a hard breach ended the observed path.
        ruin_time_censored: Whether the path survived and time-to-ruin is censored.
        time_to_ruin_availability: Reason time-to-ruin is unavailable, or ``None``.
        periods_per_year: Annualisation basis used for the ratios.
    """

    sharpe: float | None
    sortino: float | None
    calmar: float | None
    max_drawdown: float
    total_return_pct: float
    total_pnl: float
    profit_factor: float | None
    win_rate: float
    expectancy: float
    n_trades: int
    fill_count: int
    incomplete_positions: int
    breach_count: int
    breach_event_count: int | None
    breach_event_count_availability: str | None
    breach_session_count: int | None
    breach_rate: float | None
    breach_rate_availability: str | None
    turnover: float
    max_consec_loss: int
    avg_trade: float
    daily_return_count: int | None
    daily_return_mean_pct: float | None
    daily_return_std_pct: float | None
    daily_return_min_pct: float | None
    daily_return_max_pct: float | None
    daily_return_availability: str | None
    time_to_ruin_sessions: int | None
    ruin_event_observed: bool | None
    ruin_time_censored: bool | None
    time_to_ruin_availability: str | None
    periods_per_year: int


@dataclass(frozen=True)
class EvaluationRecord:
    """Outcome of evaluating one episode ledger, including non-scientific outcomes.

    Every flag is set independently, so a breached episode with no trades is
    both ``is_breached`` and ``is_no_trade``. ``status`` picks one label with the
    precedence invalid, breached, incomplete, no_trade, complete. No record is
    dropped for any status.

    Attributes:
        schema_version: Record schema identifier.
        engine_version: Engine identifier that produced the record.
        metric_definition_version: Version of the metric definitions applied.
        ledger_identity: SHA-256 of the ledger manifest, pinning all chunks.
        ledger_rows: Declared row count per ledger table.
        status: Primary outcome label.
        reasons: Machine-readable reasons for invalid or incomplete outcomes.
        is_invalid: Whether the episode data cannot support valid metrics.
        is_breached: Whether a hard breach was recorded.
        is_incomplete: Whether the split was not completed or positions remained open.
        is_no_trade: Whether the ledger holds no realized fill.
        is_negative: Whether final PnL is negative; ``None`` when the episode is invalid.
        trade_statistics_defined: Whether at least one completed position exists.
        metrics: Standard metrics, or ``None`` for an invalid episode.
    """

    schema_version: str
    engine_version: str
    metric_definition_version: str
    ledger_identity: str
    ledger_rows: Mapping[str, int]
    status: OutcomeStatus
    reasons: tuple[str, ...]
    is_invalid: bool
    is_breached: bool
    is_incomplete: bool
    is_no_trade: bool
    is_negative: bool | None
    trade_statistics_defined: bool
    metrics: EpisodeMetrics | None

    def to_dict(self) -> dict[str, Any]:
        """Return a plain mapping with JSON-compatible scalar types.

        Returns:
            Nested dictionary; ``metrics`` is ``None`` for invalid episodes.
        """
        payload = asdict(self)
        payload["reasons"] = list(self.reasons)
        payload["ledger_rows"] = dict(self.ledger_rows)
        return payload
