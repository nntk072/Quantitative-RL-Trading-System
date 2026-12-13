"""Episode equity diagnostics shared by simulation and training reports."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def equity_slope(equity: pd.Series | np.ndarray[Any, Any]) -> float:
    """Return the least-squares slope of equity against bar order.

    Args:
        equity: Equity path in account currency, one value per step.

    Returns:
        Slope in account currency per step; ``0.0`` for fewer than two points or any non-finite value.
    """
    y = np.asarray(equity, dtype=float)
    if y.size < 2 or not np.isfinite(y).all():
        return 0.0
    x = np.arange(y.size, dtype=float)
    slope = float(np.polyfit(x, y, 1)[0])
    return slope


def assess_equity_snapshot(
    *,
    end_equity: float,
    initial: float,
    slope: float,
    max_peak_trailing_dd: float,
    breached: bool,
    peak_trailing_dd_limit: float = 0.0,
    peak_eod_trailing_dd_limit_usd: float = 0.0,
    max_peak_eod_trailing_dd_usd: float = 0.0,
) -> dict[str, Any]:
    """Report policy fit and hard-risk survival separately, with equity diagnostics.

    A rule is checked only when its limit is positive. The result is ``ok`` when the percentage
    peak-drawdown rule, the dollar end-of-day peak-drawdown rule (inclusive of the limit) and
    the hard-risk (no breach) condition all hold; ``reason`` lists the failures.

    Args:
        end_equity: Final equity in account currency.
        initial: Starting equity in account currency.
        slope: Equity slope from :func:`equity_slope`.
        max_peak_trailing_dd: Largest peak-to-trough drawdown as a fraction of the peak.
        breached: Whether a hard risk breach occurred.
        peak_trailing_dd_limit: Percentage peak-drawdown limit; ``0`` disables the rule.
        peak_eod_trailing_dd_limit_usd: Dollar end-of-day drawdown limit; ``0`` disables the rule.
        max_peak_eod_trailing_dd_usd: Largest observed end-of-day drawdown in dollars.

    Returns:
        Dict with ``ok``, equity and drawdown values, the per-rule enabled and ok flags,
        ``breached`` and a comma-joined ``reason`` (``"ok"`` when nothing failed).
    """
    end = float(end_equity)
    start = float(initial)
    drawdown = float(max_peak_trailing_dd)
    drawdown_limit = float(peak_trailing_dd_limit)
    peak_dd_policy_enabled = drawdown_limit > 0.0
    peak_dd_policy_ok = not peak_dd_policy_enabled or drawdown <= drawdown_limit
    hard_risk_ok = not breached
    reasons: list[str] = []
    if not peak_dd_policy_ok:
        reasons.append("peak_trailing_dd")
    if not hard_risk_ok:
        reasons.append("max_loss_stopped_trading")
    eod_dd_limit = float(peak_eod_trailing_dd_limit_usd)
    eod_dd_observed = float(max_peak_eod_trailing_dd_usd)
    eod_dd_ok = eod_dd_limit <= 0.0 or eod_dd_observed <= eod_dd_limit
    if not eod_dd_ok:
        reasons.append("peak_eod_trailing_dd")
    return {
        "ok": not reasons,
        "end_equity": end,
        "equity_delta": end - start,
        "slope": float(slope),
        "max_peak_trailing_dd": drawdown,
        "peak_trailing_dd_limit": drawdown_limit,
        "peak_dd_policy_enabled": peak_dd_policy_enabled,
        "peak_dd_policy_ok": peak_dd_policy_ok,
        "hard_risk_ok": hard_risk_ok,
        "max_peak_eod_trailing_dd_usd": eod_dd_observed,
        "peak_eod_trailing_dd_limit_usd": eod_dd_limit,
        "peak_eod_dd_policy_enabled": eod_dd_limit > 0.0,
        "peak_eod_dd_policy_ok": eod_dd_ok,
        "breached": bool(breached),
        "reason": "ok" if not reasons else ",".join(reasons),
    }


def assess_train_equity(
    equity: pd.Series,
    *,
    initial: float,
    breached: bool,
    peak_trailing_dd_limit: float = 0.0,
    peak_eod_trailing_dd_limit_usd: float = 0.0,
    max_peak_eod_trailing_dd_usd: float = 0.0,
) -> dict[str, Any]:
    """Return policy-fit and hard-risk diagnostics plus PnL and drawdown metrics for an equity path.

    ``peak_trailing_dd_limit`` activates the intraday percentage rule, while
    ``peak_eod_trailing_dd_limit_usd`` activates the fixed-dollar end-of-day rule. A zero limit
    disables that rule. A policy miss is a diagnostic, not a reason to stop PPO optimization.

    Args:
        equity: Equity path in account currency.
        initial: Starting equity in account currency.
        breached: Whether a hard risk breach occurred.
        peak_trailing_dd_limit: Percentage peak-drawdown limit; ``0`` disables the rule.
        peak_eod_trailing_dd_limit_usd: Dollar end-of-day drawdown limit; ``0`` disables the rule.
        max_peak_eod_trailing_dd_usd: Largest observed end-of-day drawdown in dollars.

    Returns:
        The mapping produced by :func:`assess_equity_snapshot`; for an empty path, a not-ok
        mapping with reason ``empty_equity``.
    """
    if equity is None or len(equity) == 0:
        return {
            "ok": False,
            "end_equity": float(initial),
            "equity_delta": 0.0,
            "slope": 0.0,
            "max_peak_trailing_dd": 0.0,
            "peak_trailing_dd_limit": float(peak_trailing_dd_limit),
            "peak_dd_policy_enabled": float(peak_trailing_dd_limit) > 0.0,
            "peak_dd_policy_ok": float(peak_trailing_dd_limit) <= 0.0,
            "hard_risk_ok": not bool(breached),
            "breached": bool(breached),
            "reason": "empty_equity",
        }
    end = float(np.asarray(equity, dtype=float)[-1])
    return assess_equity_snapshot(
        end_equity=end,
        initial=float(initial),
        slope=equity_slope(equity),
        max_peak_trailing_dd=_max_peak_trailing_dd(equity),
        peak_trailing_dd_limit=float(peak_trailing_dd_limit),
        peak_eod_trailing_dd_limit_usd=float(peak_eod_trailing_dd_limit_usd),
        max_peak_eod_trailing_dd_usd=float(max_peak_eod_trailing_dd_usd),
        breached=bool(breached),
    )


def _max_peak_trailing_dd(equity: pd.Series | np.ndarray[Any, Any]) -> float:
    """Return the largest peak-to-trough drawdown on the path as a fraction of the running peak.

    Args:
        equity: Equity path in account currency.

    Returns:
        Maximum fractional drawdown; ``0.0`` for an empty path.
    """
    y = np.asarray(equity, dtype=float)
    if y.size == 0:
        return 0.0
    peak = np.maximum.accumulate(y)
    return float(np.max((peak - y) / np.maximum(peak, 1e-9)))
