"""Long holds sized to the account loss rules, with and without overnight carry.

The lot is chosen on the training path only. ``simulate_hold`` keeps one
continuous long from the first traded bar's ask until the last bid, the
$10,000 max loss, or the $5,000 daily loss, and charges the MT5 points swap
per night with Wednesday counted three times. ``simulate_session_hold``
opens a long in each session and closes it at that session's last bid, so
nothing is carried overnight and no swap applies; the daily loss then ends
only that session, and the $10,000 max loss ends the run. Margin is checked
at 1:50 during the session and 1:15 while a position is carried overnight.

Every account, contract and cost figure is a required argument, so the caller
supplies the configured values. ``swap_usd_per_lot`` converts an MT5 swap in
points to account currency.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from trading.account.drawdown import max_drawdown_fraction


def swap_usd_per_lot(swap_points: float, point_size: float, contract_size: float) -> float:
    """Convert an MT5 swap in points to dollars per lot per night.

    Args:
        swap_points: Swap in MT5 points for one night.
        point_size: Price increment of one point.
        contract_size: Contract size per lot.

    Returns:
        ``swap_points * point_size * contract_size``; negative is a charge.
    """
    return float(swap_points) * float(point_size) * float(contract_size)


def _slice_from_warmup(bars: pd.DataFrame, obs_window: int) -> pd.DataFrame:
    """Drop the first ``obs_window`` bars, which the environment never trades.

    Args:
        bars: Market bars in time order.
        obs_window: Number of leading warm-up bars to skip.

    Returns:
        ``bars`` from position ``obs_window`` onward.

    Raises:
        ValueError: If ``bars`` has no more than ``obs_window`` rows.
    """
    if len(bars) <= obs_window:
        raise ValueError("need bars after the observation window")
    return bars.iloc[obs_window:]


def _night_multiplier(previous_day: pd.Timestamp) -> int:
    """Return how many nights of swap are charged when leaving ``previous_day``.

    MT5 posts three nights of swap on Wednesday.

    Args:
        previous_day: Calendar day the position is carried out of.

    Returns:
        3 for a Wednesday, else 1.
    """
    return 3 if int(previous_day.dayofweek) == 2 else 1


def fit_hold_lots(
    bars: pd.DataFrame,
    *,
    max_loss_usd: float,
    daily_loss_usd: float,
    swap_per_lot: float,
    spread: float,
    obs_window: int,
) -> dict[str, float]:
    """Lot size whose train path reaches, and does not pass, the loss caps.

    Args:
        bars: Training bars. The entry is the first bar after ``obs_window``.
        max_loss_usd: Account loss from the initial balance.
        daily_loss_usd: Loss allowed from the session's starting equity.
        swap_per_lot: Overnight charge per lot in account currency.
        spread: Bid/ask width in price units. Close is the bid.
        obs_window: Bars skipped before the first fill.

    Returns:
        Lots and the train moves that set them. The used lot is the tighter
        of the max-loss lot and the daily-loss lot.

    Raises:
        ValueError: If ``bars`` has no more than ``obs_window`` rows, or the
            training path never trades below the entry price.
    """
    path = _slice_from_warmup(bars, obs_window)
    per_lot = float(swap_per_lot)
    charge = abs(per_lot)
    ts = pd.DatetimeIndex(path.index).tz_convert("Etc/GMT-3")
    entry = float(path["close"].iloc[0]) + spread
    low = path["low"].astype(float).to_numpy()
    worst_i = int(np.argmin(low))
    adverse = entry - float(low[worst_i])
    nights_to_worst = _nights_between(ts[0], ts[worst_i])
    worst_day = _worst_session_drop(path, ts)
    if adverse <= 0.0:
        raise ValueError("training path has no adverse move to size against")
    lots_max = max_loss_usd / (adverse + charge * nights_to_worst)
    lots_day = daily_loss_usd / (worst_day + charge) if worst_day + charge > 0.0 else lots_max
    return {
        "lots": float(min(lots_max, lots_day)),
        "lots_from_max_loss": float(lots_max),
        "lots_from_daily_loss": float(lots_day),
        "adverse_points": float(adverse),
        "nights_to_worst": float(nights_to_worst),
        "worst_day_points": float(worst_day),
        "swap_usd_per_lot": float(per_lot),
    }


def simulate_hold(
    bars: pd.DataFrame,
    lots: float,
    *,
    initial_balance: float,
    max_loss_usd: float,
    daily_loss_usd: float,
    swap_per_lot: float,
    spread: float,
    obs_window: int,
    leverage_intraday: int,
    leverage_swing: int,
    contract_size: float,
) -> dict[str, Any]:
    """Mark a fixed-lot long from the first traded ask to the last bid.

    The position closes early when the bar-low equity has fallen by
    ``max_loss_usd`` from ``initial_balance``, or by ``daily_loss_usd`` from
    that session's starting equity. Both comparisons are inclusive (``>=``),
    so a loss exactly at the limit closes the position. The maximum-loss
    check runs first.

    Args:
        bars: Market bars in time order with ``close`` and ``low`` columns.
        lots: Fixed position size in lots.
        initial_balance: Starting balance in account currency.
        max_loss_usd: Maximum loss from ``initial_balance``.
        daily_loss_usd: Maximum loss from the session's starting equity.
        swap_per_lot: Overnight charge per lot in account currency.
        spread: Bid/ask width in price units; entry fills at close plus spread.
        obs_window: Bars skipped before the first fill.
        leverage_intraday: Leverage applied to the margin check within a session.
        leverage_swing: Leverage applied once the position is carried overnight.
        contract_size: Contract size per lot, used by the margin check.

    Returns:
        Entry and exit prices, exit ``reason`` (``held_to_end``, ``max_loss``
        or ``daily_loss``), price, swap, and total P&L, return percent,
        maximum margin, ``margin_ok`` (strictly below ``initial_balance``),
        ``n_trades``, ``breach_count``, the index return percent, and
        ``max_drawdown_pct`` on bar-low equity marks.

    Raises:
        ValueError: If ``bars`` has no more than ``obs_window`` rows.
    """
    path = _slice_from_warmup(bars, obs_window)
    per_lot = float(swap_per_lot)
    ts = pd.DatetimeIndex(path.index).tz_convert("Etc/GMT-3")
    close = path["close"].astype(float).to_numpy()
    low = path["low"].astype(float).to_numpy()
    entry = float(close[0]) + spread
    balance = float(initial_balance)
    day_key = ts[0].normalize()
    day_start_equity = balance
    swap_total = 0.0
    max_margin = 0.0
    carried_overnight = False
    reason = "held_to_end"
    exit_price = float(close[-1])
    closed = False
    equity_path = [float(initial_balance)]
    for i in range(len(path)):
        stamp = ts[i]
        this_day = stamp.normalize()
        if this_day != day_key:
            mult = _night_multiplier(day_key)
            swap = per_lot * lots * mult
            balance += swap
            swap_total += swap
            carried_overnight = True
            day_key = this_day
            day_start_equity = balance + (float(close[i - 1]) - entry) * lots
        equity_low = balance + (float(low[i]) - entry) * lots
        equity_path.append(equity_low)
        leverage = leverage_swing if carried_overnight else leverage_intraday
        max_margin = max(max_margin, _margin(float(close[i]), lots, leverage, contract_size))
        if initial_balance - equity_low >= max_loss_usd:
            exit_price = entry + (initial_balance - max_loss_usd - balance) / lots
            reason = "max_loss"
            closed = True
            break
        if day_start_equity - equity_low >= daily_loss_usd:
            exit_price = entry + (day_start_equity - daily_loss_usd - balance) / lots
            reason = "daily_loss"
            closed = True
            break
    if not closed:
        exit_price = float(close[-1])
        balance += (exit_price - entry) * lots
    else:
        balance += (exit_price - entry) * lots
    price_pnl = (exit_price - entry) * lots
    net = price_pnl + swap_total
    return {
        "lots": float(lots),
        "entry": float(entry),
        "exit": float(exit_price),
        "reason": reason,
        "price_pnl": float(price_pnl),
        "swap_pnl": float(swap_total),
        "total_pnl": float(net),
        "total_return_pct": float(net / initial_balance * 100.0),
        "max_margin_usd": float(max_margin),
        "margin_ok": bool(max_margin < initial_balance),
        "n_trades": 1,
        "breach_count": int(reason != "held_to_end"),
        "index_return_pct": float((float(close[-1]) / float(close[0]) - 1.0) * 100.0),
        "max_drawdown_pct": 100.0 * max_drawdown_fraction(np.asarray(equity_path)),
    }


def simulate_session_hold(
    bars: pd.DataFrame,
    lots: float,
    *,
    initial_balance: float,
    max_loss_usd: float,
    daily_loss_usd: float,
    spread: float,
    obs_window: int,
) -> dict[str, Any]:
    """Hold a fixed-lot long from each session's first ask to its last bid.

    Each session opens at its first close plus ``spread`` and closes at its last
    close, so nothing is carried overnight and no swap is charged. A session
    closes early when the bar-low equity falls ``daily_loss_usd`` below that
    session's starting equity; trading resumes the next session. A fall of
    ``max_loss_usd`` below ``initial_balance`` closes the position and ends the run.

    Args:
        bars: Market bars in time order with ``close`` and ``low`` columns.
        lots: Fixed position size in lots.
        initial_balance: Starting balance in account currency.
        max_loss_usd: Maximum loss from ``initial_balance``.
        daily_loss_usd: Maximum loss from each session's starting equity.
        spread: Bid/ask width in price units.
        obs_window: Bars skipped before the first fill.

    Returns:
        Lots, sessions traded, total P&L, return percent, ``breach_count`` (daily
        and maximum-loss exits), ``max_drawdown_pct`` on bar-low marks, and the
        largest fall below the initial balance and below a session's start equity.

    Raises:
        ValueError: If ``bars`` has no more than ``obs_window`` rows.
    """
    path = _slice_from_warmup(bars, obs_window)
    ts = pd.DatetimeIndex(path.index).tz_convert("Etc/GMT-3")
    days = ts.normalize()
    close = path["close"].astype(float).to_numpy()
    low = path["low"].astype(float).to_numpy()
    balance = float(initial_balance)
    equity_path = [balance]
    worst_fall = 0.0
    worst_session_fall = 0.0
    breaches = 0
    sessions = 0
    for day in pd.unique(days):
        idx = np.flatnonzero(days == day)
        sessions += 1
        entry = float(close[idx[0]]) + spread
        day_start = balance
        reason = "session_end"
        exit_price = float(close[idx[-1]])
        for i in idx:
            equity_low = balance + (float(low[i]) - entry) * lots
            equity_path.append(equity_low)
            worst_fall = max(worst_fall, initial_balance - equity_low)
            worst_session_fall = max(worst_session_fall, day_start - equity_low)
            if initial_balance - equity_low >= max_loss_usd:
                exit_price = entry + (initial_balance - max_loss_usd - balance) / lots
                reason = "max_loss"
                break
            if day_start - equity_low >= daily_loss_usd:
                exit_price = entry + (day_start - daily_loss_usd - balance) / lots
                reason = "daily_loss"
                break
        balance += (exit_price - entry) * lots
        if reason != "session_end":
            breaches += 1
        if reason == "max_loss":
            break
    total_pnl = balance - initial_balance
    return {
        "lots": float(lots),
        "sessions": sessions,
        "total_pnl": float(total_pnl),
        "total_return_pct": float(total_pnl / initial_balance * 100.0),
        "breach_count": breaches,
        "max_drawdown_pct": 100.0 * max_drawdown_fraction(np.asarray(equity_path)),
        "worst_fall_usd": float(worst_fall),
        "worst_session_fall_usd": float(worst_session_fall),
    }


def fit_session_hold_lots(
    bars: pd.DataFrame,
    *,
    initial_balance: float,
    max_loss_usd: float,
    daily_loss_usd: float,
    spread: float,
    obs_window: int,
) -> dict[str, float]:
    """Lot size whose training path, held session by session, reaches the loss caps.

    P&L is linear in lots until a cap binds, so the worst falls are measured
    once with one lot and no stops, then scaled to each cap.

    Args:
        bars: Training bars. The first session is taken after ``obs_window``.
        initial_balance: Starting balance in account currency.
        max_loss_usd: Maximum fall below the initial balance.
        daily_loss_usd: Maximum fall below a session's starting equity.
        spread: Bid/ask width in price units.
        obs_window: Bars skipped before the first fill.

    Returns:
        The lot used (tighter of the two caps) and the lots each cap alone allows.

    Raises:
        ValueError: If the training path has no adverse move.
    """
    unit = simulate_session_hold(
        bars,
        1.0,
        initial_balance=initial_balance,
        max_loss_usd=float("inf"),
        daily_loss_usd=float("inf"),
        spread=spread,
        obs_window=obs_window,
    )
    if unit["worst_fall_usd"] <= 0.0:
        raise ValueError("training path has no adverse move to size against")
    lots_max = max_loss_usd / unit["worst_fall_usd"]
    lots_day = (
        daily_loss_usd / unit["worst_session_fall_usd"]
        if unit["worst_session_fall_usd"] > 0.0
        else lots_max
    )
    return {
        "lots": float(min(lots_max, lots_day)),
        "lots_from_max_loss": float(lots_max),
        "lots_from_daily_loss": float(lots_day),
    }


def _nights_between(start: pd.Timestamp, end: pd.Timestamp) -> int:
    """Count swap nights between two timestamps, weighting Wednesday three times.

    Args:
        start: Entry timestamp.
        end: Later timestamp, in the same timezone as ``start``.

    Returns:
        Sum of ``_night_multiplier`` over each calendar day from ``start`` up
        to but excluding the day of ``end``.
    """
    days = pd.date_range(start.normalize(), end.normalize(), freq="D", tz=start.tz)
    total = 0
    for day in days[:-1]:
        total += _night_multiplier(day)
    return int(total)


def _worst_session_drop(path: pd.DataFrame, ts: pd.DatetimeIndex) -> float:
    """Return the largest per-day drop from the day's first close to its lowest low.

    Args:
        path: Bars with ``close`` and ``low`` columns.
        ts: Local timestamps aligned to ``path`` rows, used to group by day.

    Returns:
        Largest drop in price units, floored at 0.0.
    """
    day = ts.normalize()
    worst = 0.0
    for _, group in path.groupby(day):
        start = float(group["close"].iloc[0])
        drop = start - float(group["low"].min())
        worst = max(worst, drop)
    return float(worst)


def _margin(price: float, lots: float, leverage: int, contract_size: float) -> float:
    """Return the margin in account currency required for ``lots`` at ``price``.

    Args:
        price: Instrument price.
        lots: Position size in lots.
        leverage: Account leverage divisor.
        contract_size: Contract size per lot.

    Returns:
        ``price * lots * contract_size / leverage``.
    """
    return float(price) * float(lots) * float(contract_size) / float(leverage)
