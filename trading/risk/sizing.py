"""Risk-based SL/TP/lot sizing calculations.

Computes stop loss, take profit, and lot sizes based on trade structure
and equity risk parameters, following MT5-style risk management.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def stop_loss_risk_usd(
    stop_distance: float,
    lots: float,
    contract_size: float,
    point_value: float = 1.0,
) -> float:
    """Return the account-currency loss at a stop for the requested position.

    Args:
        stop_distance: Entry-to-stop distance in price units.
        lots: Position size in lots.
        contract_size: Units represented by one lot.
        point_value: Account-currency value per price unit per contract-size unit.

    Returns:
        ``abs(stop_distance) * lots * contract_size * point_value``, never negative.
    """
    return abs(float(stop_distance)) * float(lots) * float(contract_size) * float(point_value)


def compute_sl_tp_long(
    entry_price: float,
    last_swing_low: float,
    buffer_pts: float = 1.0,
    rr_ratio: float = 2.0,
) -> tuple[float, float]:
    """Compute SL and TP for a long trade.

    Args:
        entry_price (float): Entry fill price.
        last_swing_low (float): Most recent confirmed swing low price.
        buffer_pts (float): Buffer below swing low for SL placement (in price points).
        rr_ratio (float): Risk:reward ratio (e.g. 2.0 means TP distance = 2 × SL distance).

    Returns:
        tuple[float, float]: (sl_price, tp_price)

    Raises:
        ValueError: If ``last_swing_low`` is not strictly below ``entry_price``.
    """
    if last_swing_low >= entry_price:
        raise ValueError(
            f"Invalid long structure: swing low {last_swing_low} must be below entry {entry_price}"
        )
    sl_price = last_swing_low - buffer_pts
    r = entry_price - sl_price
    tp_price = entry_price + rr_ratio * r
    return sl_price, tp_price


def compute_sl_tp_short(
    entry_price: float,
    last_swing_high: float,
    buffer_pts: float = 1.0,
    rr_ratio: float = 2.0,
) -> tuple[float, float]:
    """Compute SL and TP for a short trade.

    Args:
        entry_price (float): Entry fill price.
        last_swing_high (float): Most recent confirmed swing high price.
        buffer_pts (float): Buffer above swing high for SL placement (in price points).
        rr_ratio (float): Risk:reward ratio.

    Returns:
        tuple[float, float]: (sl_price, tp_price)

    Raises:
        ValueError: If ``last_swing_high`` is not strictly above ``entry_price``.
    """
    if last_swing_high <= entry_price:
        raise ValueError(
            f"Invalid short structure: swing high {last_swing_high} must be above entry {entry_price}"
        )
    sl_price = last_swing_high + buffer_pts
    r = sl_price - entry_price
    tp_price = entry_price - rr_ratio * r
    return sl_price, tp_price


def compute_lots(
    equity: float,
    risk_frac: float,
    entry_price: float,
    sl_price: float,
    contract_size: float = 1.0,
    point_value: float = 1.0,
    min_lot: float = 0.01,
    max_lot: float = 100.0,
    max_loss_cap: float | None = None,
    risk_usd: float | None = None,
) -> float:
    """Compute lot size from risk budget and SL distance.

    A stop distance under ``1e-8`` returns ``min_lot`` without sizing. The
    result is not rounded to a broker lot step.

    Args:
        equity (float): Current account equity. Ignored when ``risk_usd`` is given.
        risk_frac (float): Fraction of equity at risk (e.g. 0.01 for 1%). Ignored when ``risk_usd``
            is given, so a caller asking for a fixed dollar risk cannot have it
            silently scaled to zero by a ``risk_frac`` of 0.
        entry_price (float): Entry price.
        sl_price (float): Stop loss price.
        contract_size (float): Contract multiplier (default 1.0).
        point_value (float): Account-currency value per price unit per contract-size unit.
        min_lot (float): Minimum lot size to trade.
        max_lot (float): Maximum lot size to trade.
        max_loss_cap (float | None): If set, cap the USD loss at this amount (e.g. 100 for $100). Ignored when
            ``risk_usd`` is given: that cap is a guard rail for fractional sizing, and
            letting it apply would silently override the caller's explicit request
            (a $500 ask was clamped to the $100 default, so no trade could ever risk
            $500).
        risk_usd (float | None): Explicit dollar risk for this trade. When set it takes precedence over
            ``equity * risk_frac`` and makes 1R a known constant independent of
            account equity and of the agent's chosen fraction.

    Returns:
        float: Computed lot size, clipped to [min_lot, max_lot].
    """
    budget = float(risk_usd) if risk_usd is not None else float(equity) * float(risk_frac)
    sl_distance = abs(entry_price - sl_price)

    if sl_distance < 1e-8:
        return min_lot

    lots = budget / (sl_distance * contract_size * point_value)

    # Apply safety cap if configured. An explicit risk_usd states the intended
    # risk, so the fractional-sizing cap must not shrink it.
    if max_loss_cap is not None and risk_usd is None:
        max_lots_from_cap = max_loss_cap / (sl_distance * contract_size * point_value)
        lots = min(lots, max_lots_from_cap)

    lots = np.clip(lots, min_lot, max_lot)

    return float(lots)


def compute_lots_with_execution_reserve(
    *,
    total_risk_budget_usd: float,
    equity: float,
    risk_frac: float,
    entry_price: float,
    sl_price: float,
    contract_size: float,
    execution_reserve_per_lot: float,
    min_lot: float = 0.01,
    max_lot: float = 100.0,
    point_value: float = 1.0,
    lot_step: float = 0.01,
) -> float:
    """Size the stop exposure so stop risk plus per-lot costs fit the budget.

    Each lot costs its stop risk plus ``execution_reserve_per_lot``; the budget
    is split in that proportion and the lots are rounded down to ``lot_step``.
    Total risk equal to the budget is affordable.

    Args:
        total_risk_budget_usd: Total dollar budget for stop risk plus execution reserve.
        equity: Current account equity in account currency.
        risk_frac: Equity risk fraction passed through to ``compute_lots``
            (ignored there because an explicit dollar risk is supplied).
        entry_price: Proposed entry price.
        sl_price: Stop price.
        contract_size: Units represented by one lot.
        execution_reserve_per_lot: Modeled execution cost per lot in dollars.
        min_lot: Smallest tradable size.
        max_lot: Largest tradable size.
        point_value: Account-currency value of one price unit per contract-size unit.
        lot_step: Broker volume increment. The result is rounded down to this step.

    Returns:
        Affordable lots rounded down to ``lot_step``; ``0.0`` when the budget,
        stop distance or all-in risk is not positive, or the result is below ``min_lot``.

    Raises:
        ValueError: If ``lot_step`` is not finite and positive.
    """
    stop_risk_per_lot = stop_loss_risk_usd(
        float(entry_price) - float(sl_price), 1.0, contract_size, point_value
    )
    if not np.isfinite(lot_step) or lot_step <= 0.0:
        raise ValueError("lot_step must be finite and positive")
    if total_risk_budget_usd <= 0.0 or stop_risk_per_lot <= 0.0:
        return 0.0

    all_in_risk_per_lot = stop_risk_per_lot + float(execution_reserve_per_lot)
    if all_in_risk_per_lot <= 0.0:
        return 0.0

    stop_risk_budget = total_risk_budget_usd * stop_risk_per_lot / all_in_risk_per_lot
    lots = compute_lots(
        equity,
        risk_frac,
        entry_price,
        sl_price,
        contract_size=contract_size,
        min_lot=min_lot,
        max_lot=max_lot,
        max_loss_cap=None,
        risk_usd=stop_risk_budget,
        point_value=point_value,
    )
    lots_at_budget = total_risk_budget_usd / all_in_risk_per_lot
    if lots_at_budget < min_lot:
        return 0.0
    affordable_lots = min(lots, lots_at_budget, max_lot)
    # Never add an epsilon before floor here: at a budget such as 0.8999999999,
    # doing so can incorrectly round 0.89 lots up to 0.90 and exceed the cap.
    stepped_lots = np.floor(affordable_lots / lot_step) * lot_step
    if stepped_lots < min_lot:
        return 0.0
    return float(stepped_lots)


def compute_sl_tp_from_structure(
    *,
    direction: int,
    entry_price: float,
    structure_level: float,
    rr_ratio: float,
    buffer_pts: float = 0.0,
) -> tuple[float, float]:
    """Compute structural stop-loss and take-profit prices for a trade.

    Long: SL = structure_level - buffer. Short: SL = structure_level + buffer.
    ``buffer_pts=0.0`` implements the ``sl_mode: exact`` configuration;
    a positive buffer implements ``sl_mode: buffered``.

    Args:
        direction: Signed trade direction: 1 for long and -1 for short.
        entry_price: Price at which the position was opened.
        structure_level: Swing level the stop is anchored to.
        rr_ratio: Reward-to-risk multiple that sets the take-profit distance.
        buffer_pts: Buffer beyond the structure level, in price points.

    Returns:
        ``(sl_price, tp_price)``.

    Raises:
        ValueError: If ``direction`` is not +/-1 or the geometry is invalid (the level is
            on the wrong side of the entry), so a backwards stop is never created.
    """
    if direction == 1:
        return compute_sl_tp_long(entry_price, structure_level, buffer_pts, rr_ratio)
    if direction == -1:
        return compute_sl_tp_short(entry_price, structure_level, buffer_pts, rr_ratio)
    raise ValueError(f"direction must be +1 or -1, got {direction}")


_TARGET_LEVELS: dict[str, dict[int, tuple[str, ...]]] = {
    "buyside_liquidity": {1: ("sweep_high_level", "london_high", "asian_high"), -1: ()},
    "sellside_liquidity": {1: (), -1: ("sweep_low_level", "london_low", "asian_low")},
    "previous_day_high_low": {1: ("prev_day_high",), -1: ("prev_day_low",)},
}


def _structural_target(
    direction: int, target_mode: str, row: pd.Series, entry_price: float
) -> float:
    """Return a valid structural target for the direction, or NaN.

    ``_TARGET_LEVELS`` lists the level columns probed for each mode in priority
    order. The first finite level strictly beyond the entry wins; missing
    columns are skipped.

    Args:
        direction: Signed trade direction: 1 for long and -1 for short.
        target_mode: Key of ``_TARGET_LEVELS``.
        row: Feature row holding the level columns.
        entry_price: Proposed entry price.

    Returns:
        The level price, or NaN when no probed column qualifies.

    Raises:
        ValueError: If ``target_mode`` is not a key of ``_TARGET_LEVELS``.
    """
    per_dir = _TARGET_LEVELS.get(target_mode)
    if not per_dir:
        raise ValueError(f"unknown target_mode: {target_mode!r}")
    for col in per_dir.get(direction, ()):
        if col in row.index:
            level = float(row[col])
            if np.isfinite(level) and (
                level > entry_price if direction == 1 else level < entry_price
            ):
                return level
    return float("nan")


def resolve_tp_target(
    *,
    direction: int,
    entry_price: float,
    sl_price: float,
    rr_ratio: float,
    target_mode: str,
    row: pd.Series,
) -> float:
    """Resolve the take-profit price for a trade.

    Supported modes: ``rr``, ``buyside_liquidity``, ``sellside_liquidity``,
    ``previous_day_high_low``. Structural targets that are NaN or on the
    wrong side of the entry fall back to the RR target (``rr_fallback``
    policy) — an invalid TP is never silently created.

    Args:
        direction: Signed trade direction: 1 for long and -1 for short.
        entry_price: Price at which the position was opened.
        sl_price: Stop price.
        rr_ratio: Reward-to-risk multiple for the RR target and fallback.
        target_mode: ``rr`` or a key of ``_TARGET_LEVELS``.
        row: Feature row holding the structural level columns.

    Returns:
        The take-profit price: the RR price in ``rr`` mode, else the first
        valid structural level, else the RR price.

    Raises:
        ValueError: If ``target_mode`` is unknown or the RR fallback itself is invalid.
    """
    risk = (entry_price - sl_price) if direction == 1 else (sl_price - entry_price)
    rr_tp = entry_price + direction * rr_ratio * risk
    fallback_ok = bool(risk > 0 and direction in (1, -1))

    if target_mode == "rr":
        if not fallback_ok:
            raise ValueError(f"invalid RR geometry: risk {risk} must be positive")
        return rr_tp

    level = _structural_target(direction, target_mode, row, entry_price)
    if np.isfinite(level):
        return level
    if not fallback_ok:
        raise ValueError(
            f"invalid target {target_mode!r} and RR fallback unavailable (risk {risk})"
        )
    return rr_tp
