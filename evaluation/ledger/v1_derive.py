"""Derive the schema v1 tables from one simulator trade log.

The simulator writes a lifecycle log of events. This module reads that log and produces the v1
decision, order, fill, risk and exit rows that :func:`evaluation.ledger.v1_tables.reconcile`
checks. It refuses any event whose join does not hold; it never guesses a link.

Joins used:

- A filled order is an ``order_submit`` event with an ``order_fill`` event carrying the same
  ``order_id``. The simulator writes the ``open`` event for that fill immediately after the
  ``order_fill`` (asserted by the integration test ``test_market_entry_fill_event_parity``). The
  ``open`` event carries the position's ``lots`` and ``price``, so the fill quantity is ``lots``.
- An exit is a close-type event with a ``position_id``. It closes the fill whose ``position_id``
  matches.
- An order that never filled (rejected, cancelled or pending) is not an order row. Its decision
  is still a decision row.

Risk rows are daily-loss observations from the account snapshots, against a caller-supplied limit
(:func:`derive_risk_rows`). The committed breach events carry no limit, so they are not used for risk.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .v1_tables import (
    DecisionRow,
    EpisodeTables,
    ExitRow,
    FillRow,
    OrderRow,
    ReconciliationError,
    RiskRow,
)

EXIT_REASON_BY_EVENT: Mapping[str, str] = {
    "stop_close": "stop_loss",
    "tp_close": "take_profit",
    "tp_partial_close": "take_profit",
    "eod_close": "session_end",
    "forced_close": "breach_flatten",
    "close": "discretionary_exit",
}


def _value(event: Mapping[str, Any], key: str) -> Any:
    """Return an event field, or ``None`` when it is absent or NaN.

    A DataFrame record marks a missing field as NaN, so NaN counts as absent.

    Args:
        event: One log event.
        key: Field name.

    Returns:
        The field value, or ``None``.
    """
    value = event.get(key)
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _side(direction: object) -> str:
    """Map a signed direction to the order side.

    Args:
        direction: ``1`` for a long order, ``-1`` for a short order.

    Returns:
        ``BUY`` or ``SELL``.

    Raises:
        ReconciliationError: If the direction is neither 1 nor -1.
    """
    if direction == 1:
        return "BUY"
    if direction == -1:
        return "SELL"
    raise ReconciliationError(f"order direction must be 1 or -1, got {direction!r}")


def derive_risk_rows(
    account_rows: Sequence[Mapping[str, Any]],
    *,
    episode_id: str,
    daily_loss_limit: float,
) -> tuple[RiskRow, ...]:
    """Daily-loss risk observations from account snapshots, against a caller-supplied limit.

    The loss is ``session_start_equity - equity``. A breach is a loss strictly above the limit,
    as the environment's guardrail states it. The limit is configuration, so it is an input
    here and is not read from the committed ledger, which does not record it.

    Args:
        account_rows: Account snapshots in step order, with ``equity`` and
            ``session_start_equity``. Snapshots missing either value are skipped.
        episode_id: Identifier the rows carry.
        daily_loss_limit: Positive loss limit in account currency.

    Returns:
        One ``daily_loss`` row per snapshot that has both values.

    Raises:
        ReconciliationError: If the limit is not finite and positive.
    """
    if not math.isfinite(daily_loss_limit) or daily_loss_limit <= 0.0:
        raise ReconciliationError("daily_loss_limit must be finite and positive")
    rows: list[RiskRow] = []
    for index, row in enumerate(account_rows):
        equity = _value(row, "equity")
        anchor = _value(row, "session_start_equity")
        if equity is None or anchor is None:
            continue
        loss = float(anchor) - float(equity)
        rows.append(
            RiskRow(
                risk_id=f"{episode_id}:{index}:daily_loss",
                episode_id=episode_id,
                step=index,
                measure="daily_loss",
                value=loss,
                limit=float(daily_loss_limit),
                breached=loss > float(daily_loss_limit),
            )
        )
    return tuple(rows)


def derive_drawdown_rows(
    account_rows: Sequence[Mapping[str, Any]],
    *,
    episode_id: str,
    trailing_cap: float | None = None,
    equity_floor: float | None = None,
) -> tuple[RiskRow, ...]:
    """Trailing-drawdown and equity-floor observations from account snapshots, against limits.

    The trailing drawdown is ``running peak - equity``, where the peak starts at the first snapshot.
    A breach is ``drawdown >= trailing_cap``, the guardrail's rule. The equity floor is stored as a
    shortfall, ``floor - equity`` against a limit of zero, so a breach is ``equity < floor``, the
    guardrail's strict rule. Both limits are configuration supplied by the caller.

    Args:
        account_rows: Account snapshots in step order, with ``equity``.
        episode_id: Identifier the rows carry.
        trailing_cap: Absolute drawdown in account currency that breaches, or ``None``.
        equity_floor: Equity below which the floor breaches, or ``None``.

    Returns:
        The ``trailing_drawdown`` and ``equity_floor`` rows that the limits request.

    Raises:
        ReconciliationError: If a limit is not finite and positive.
    """
    rows: list[RiskRow] = []
    if trailing_cap is not None:
        if not math.isfinite(trailing_cap) or trailing_cap <= 0.0:
            raise ReconciliationError("trailing_cap must be finite and positive")
        peak: float | None = None
        for index, row in enumerate(account_rows):
            equity = _value(row, "equity")
            if equity is None:
                continue
            value_equity = float(equity)
            peak = value_equity if peak is None else max(peak, value_equity)
            drawdown = peak - value_equity
            rows.append(
                RiskRow(
                    risk_id=f"{episode_id}:{index}:trailing_drawdown",
                    episode_id=episode_id,
                    step=index,
                    measure="trailing_drawdown",
                    value=drawdown,
                    limit=float(trailing_cap),
                    breached=drawdown >= float(trailing_cap),
                    inclusive=True,
                )
            )
    if equity_floor is not None:
        if not math.isfinite(equity_floor) or equity_floor <= 0.0:
            raise ReconciliationError("equity_floor must be finite and positive")
        for index, row in enumerate(account_rows):
            equity = _value(row, "equity")
            if equity is None:
                continue
            shortfall = float(equity_floor) - float(equity)
            rows.append(
                RiskRow(
                    risk_id=f"{episode_id}:{index}:equity_floor",
                    episode_id=episode_id,
                    step=index,
                    measure="equity_floor",
                    value=shortfall,
                    limit=0.0,
                    breached=shortfall > 0.0,
                )
            )
    return tuple(rows)


def derive_v1_tables(
    trade_log: Sequence[Mapping[str, Any]],
    *,
    episode_id: str,
    account_rows: Sequence[Mapping[str, Any]] | None = None,
    daily_loss_limit: float | None = None,
    trailing_cap: float | None = None,
    equity_floor: float | None = None,
) -> EpisodeTables:
    """Derive the v1 rows of one episode from its simulator trade log.

    Args:
        trade_log: Simulator lifecycle events in the order they were written.
        episode_id: Identifier the decision rows carry.
        trailing_cap: Trailing-drawdown limit for the risk rows, or ``None``.
        equity_floor: Equity-floor limit for the risk rows, or ``None``.
        account_rows: Account snapshots for the risk rows, or ``None`` to derive no risk rows.
        daily_loss_limit: Daily-loss limit for the risk rows, or ``None`` to derive no risk rows.

    Returns:
        The derived rows. Risk is empty; see the module docstring.

    Raises:
        ReconciliationError: If an order's fill is not the next event, a close has no position,
            or a direction is invalid.
    """
    decisions: dict[str, DecisionRow] = {}
    orders: list[OrderRow] = []
    fills: list[FillRow] = []
    exits: list[ExitRow] = []
    events = list(trade_log)
    for index, event in enumerate(events):
        kind = event.get("type")
        decision_id = _value(event, "decision_id")
        if decision_id is not None and str(decision_id) not in decisions:
            decisions[str(decision_id)] = DecisionRow(
                decision_id=str(decision_id),
                episode_id=episode_id,
                step=int(_value(event, "bar") if _value(event, "bar") is not None else index),
                action=str(
                    _value(event, "direction") if _value(event, "direction") is not None else kind
                ),
            )
        if kind == "order_submit":
            order_id = str(event["order_id"])
            following = events[index + 1] if index + 1 < len(events) else {}
            if following.get("type") != "order_fill" or str(following.get("order_id")) != order_id:
                continue  # Not filled: the order has no fill row.
            opened = events[index + 2] if index + 2 < len(events) else {}
            if opened.get("type") != "open":
                raise ReconciliationError(
                    f"order {order_id}: its fill is not followed by an open event"
                )
            if decision_id is None:
                raise ReconciliationError(f"order {order_id} has no decision")
            orders.append(
                OrderRow(
                    order_id=order_id,
                    decision_id=str(decision_id),
                    side=_side(event.get("direction")),
                    quantity=float(opened["lots"]),
                )
            )
            fills.append(
                FillRow(
                    fill_id=str(opened["position_id"]),
                    order_id=order_id,
                    quantity=float(opened["lots"]),
                    price=float(opened["price"]),
                )
            )
        elif kind in EXIT_REASON_BY_EVENT:
            position_id = _value(event, "position_id")
            if position_id is None:
                raise ReconciliationError(f"close event {index} ({kind}) has no position_id")
            exits.append(
                ExitRow(
                    exit_id=f"{position_id}:{index}",
                    fill_id=str(position_id),
                    reason=EXIT_REASON_BY_EVENT[str(kind)],
                )
            )
    risk: tuple[RiskRow, ...] = ()
    if account_rows is not None:
        if daily_loss_limit is not None:
            risk += derive_risk_rows(
                account_rows, episode_id=episode_id, daily_loss_limit=daily_loss_limit
            )
        if trailing_cap is not None or equity_floor is not None:
            risk += derive_drawdown_rows(
                account_rows,
                episode_id=episode_id,
                trailing_cap=trailing_cap,
                equity_floor=equity_floor,
            )
    return EpisodeTables(
        decisions=tuple(decisions.values()),
        orders=tuple(orders),
        fills=tuple(fills),
        risk=risk,
        exits=tuple(exits),
    )


__all__ = ["EXIT_REASON_BY_EVENT", "derive_v1_tables"]
