"""Pure risk, reward and observation rules shared by the contenders.

Both the minimal engine and the NautilusTrader adapter call these functions for
the account-level decisions. Only the fill mechanics differ between them. The
account arithmetic comes from ``trading.account.limits``.
"""

from __future__ import annotations

import math

from trading.account.limits import (
    daily_floor,
    remaining_account_capacity,
    remaining_daily_capacity,
)

from .contract import RiskOutcome, SpikeConfig

BREACH_MAX_LOSS = "max_loss"
BREACH_DAILY_LOSS = "daily_loss"


def requested_risk(cfg: SpikeConfig) -> float:
    """Return the account-currency loss of one fixed entry at its stop.

    Args:
        cfg: Shared configuration.

    Returns:
        ``lots * stop_distance * contract_size * point_value``.
    """
    return float(cfg.lots * cfg.stop_distance * cfg.contract_size * cfg.point_value)


def remaining_capacity(cfg: SpikeConfig, equity: float, session_start_equity: float) -> float:
    """Return the smaller of remaining daily and remaining account capacity.

    Args:
        cfg: Shared configuration.
        equity: Current equity.
        session_start_equity: Equity anchor of the current session.

    Returns:
        Nonnegative capacity in account currency.
    """
    return float(
        min(
            remaining_daily_capacity(session_start_equity, equity, cfg.daily_loss_limit),
            remaining_account_capacity(equity, cfg.account_floor),
        )
    )


def breach_reason(cfg: SpikeConfig, equity: float, session_start_equity: float) -> str | None:
    """Return the floor breached at ``equity``, checking the account floor first.

    A breach is strictly below the floor.

    Args:
        cfg: Shared configuration.
        equity: Current equity.
        session_start_equity: Equity anchor of the current session.

    Returns:
        ``"max_loss"``, ``"daily_loss"`` or ``None``.
    """
    if equity < cfg.account_floor:
        return BREACH_MAX_LOSS
    if equity < daily_floor(session_start_equity, cfg.daily_loss_limit):
        return BREACH_DAILY_LOSS
    return None


def step_reward(cfg: SpikeConfig, prev_equity: float, equity: float, breached: bool) -> float:
    """Return the scalar reward of one valuation.

    Args:
        cfg: Shared configuration.
        prev_equity: Equity at the previous valuation.
        equity: Equity at this valuation.
        breached: Whether a floor breach was recorded at this valuation.

    Returns:
        ``breach_reward`` on a breach or non-positive equity, else log growth.
    """
    if breached or prev_equity <= 0.0 or equity <= 0.0:
        return float(cfg.breach_reward)
    return float(math.log(equity / prev_equity))


def close_log_return(closes: tuple[float, float] | None) -> float:
    """Return the log return of the valuation close against the previous close.

    Args:
        closes: ``(previous_close, close)`` or ``None`` for the first bar.

    Returns:
        ``ln(close / previous_close)``, or ``0.0`` for the first bar.
    """
    if closes is None:
        return 0.0
    return float(math.log(closes[1] / closes[0]))


def observation_vector(
    cfg: SpikeConfig,
    direction: int,
    open_lots: float,
    equity: float,
    open_pnl: float,
    capacity: float,
    latched: bool,
    closes: tuple[float, float] | None,
) -> tuple[float, ...]:
    """Assemble the fixed observation vector in :data:`contract.OBSERVATION_FIELDS` order.

    Args:
        cfg: Shared configuration.
        direction: Open position direction, ``+1``, ``-1`` or ``0``.
        open_lots: Open lots, ``0`` when flat.
        equity: Current equity.
        open_pnl: Unrealised P&L.
        capacity: Remaining capacity from :func:`remaining_capacity`.
        latched: Whether the breach latch is set.
        closes: Previous and current close, or ``None`` for the first bar.

    Returns:
        Seven floats.
    """
    init = cfg.initial_balance
    return (
        float(direction),
        float(open_lots),
        (equity - init) / init,
        open_pnl / init,
        capacity / init,
        1.0 if latched else 0.0,
        close_log_return(closes),
    )


def entry_refusal(
    cfg: SpikeConfig,
    flat: bool,
    latched: bool,
    equity: float,
    session_start_equity: float,
    margin_price: float,
) -> RiskOutcome | None:
    """Return why an entry is refused at a decision, or ``None`` when it is allowed.

    Args:
        cfg: Shared configuration.
        flat: Whether no position is open.
        latched: Whether the breach latch is set.
        equity: Current equity.
        session_start_equity: Equity anchor of the current session.
        margin_price: Price used for the margin check (the close).

    Returns:
        ``rejected_masked``, ``rejected_latched``, ``rejected_capacity``,
        ``rejected_margin`` or ``None``.
    """
    if not flat:
        return "rejected_masked"
    if latched:
        return "rejected_latched"
    if requested_risk(cfg) > remaining_capacity(cfg, equity, session_start_equity):
        return "rejected_capacity"
    if equity < margin_price * cfg.lots * cfg.contract_size * cfg.margin_pct:
        return "rejected_margin"
    return None


__all__ = [
    "BREACH_DAILY_LOSS",
    "BREACH_MAX_LOSS",
    "breach_reason",
    "close_log_return",
    "entry_refusal",
    "observation_vector",
    "remaining_capacity",
    "requested_risk",
    "step_reward",
]
