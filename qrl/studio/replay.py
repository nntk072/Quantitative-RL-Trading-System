"""Interactive bar-replay, manual/auto paper trading, and backtest valuation engine."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from decimal import ROUND_FLOOR, Decimal
from typing import Any, Literal, cast

from artifacts.invariants import (
    InvariantViolationError,
    require,
    require_finite,
    require_positive,
    require_present,
)
from qrl.studio.instruments import paper_instrument_terms
from qrl.studio.risk import StudioRiskLedger
from trading.orders.execution_algos import OcoBracketState


@dataclass(frozen=True, slots=True)
class TradeRecord:
    """One closed trade produced by either manual chart trading or auto-model replay."""

    trade_id: int
    mode: Literal["manual", "auto"]
    side: Literal["long", "short"]
    entry_idx: int
    exit_idx: int
    entry_time: int
    exit_time: int
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: float
    qty: float
    pnl_usd: float
    r_multiple: float
    exit_reason: str
    feed_identity: dict[str, str] | None = None
    feed_bar_count: int | None = None
    decision_id: str | None = None


@dataclass
class _OpenPosition:
    """Internal mutable state for an active paper position with OCO protection."""

    trade_id: int
    mode: Literal["manual", "auto"]
    side: Literal["long", "short"]
    entry_idx: int
    entry_time: int
    entry_price: float
    qty: float
    bracket: OcoBracketState
    point_value: float = 1.0
    initial_stop_price: float | None = None
    feed_identity: dict[str, str] | None = None
    feed_bar_count: int | None = None
    decision_id: str | None = None


def compute_valuation_metrics(
    initial_equity: float,
    equity_curve: Sequence[float],
    trades: Sequence[TradeRecord],
) -> dict[str, Any]:
    """Compute portfolio valuation and risk-adjusted metrics from an equity curve and trades.

    Args:
        initial_equity: Positive starting account equity in USD.
        equity_curve: Chronological equity values in USD.
        trades: Closed trade records belonging to the evaluated curve.

    Returns:
        Dictionary with return, drawdown, Sharpe, win rate, profit factor,
        expectancy, average R-multiple, and deterministic SHA-256 digest.
    """
    init_eq = require_positive(initial_equity, "initial_equity")
    final_equity = float(equity_curve[-1]) if equity_curve else init_eq
    net_pnl = final_equity - init_eq
    return_pct = (net_pnl / init_eq) * 100.0

    peak = init_eq
    max_dd_pct = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        if peak > 0.0:
            dd = (peak - eq) / peak * 100.0
            if dd > max_dd_pct:
                max_dd_pct = dd

    returns: list[float] = []
    for idx in range(1, len(equity_curve)):
        prev = equity_curve[idx - 1]
        if prev > 0.0:
            returns.append((equity_curve[idx] - prev) / prev)
    sharpe = 0.0
    if len(returns) >= 2:
        mean_r = sum(returns) / len(returns)
        var_r = sum((r - mean_r) ** 2 for r in returns) / (len(returns) - 1)
        std_r = math.sqrt(var_r)
        if std_r > 1e-12:
            sharpe = (mean_r / std_r) * math.sqrt(252.0)

    count = len(trades)
    wins = [t for t in trades if t.pnl_usd > 0.0]
    losses = [t for t in trades if t.pnl_usd < 0.0]
    gross_profit = sum(t.pnl_usd for t in wins)
    gross_loss = abs(sum(t.pnl_usd for t in losses))
    profit_factor = (
        gross_profit / gross_loss if gross_loss > 0.0 else (99.0 if gross_profit > 0.0 else 0.0)
    )
    win_rate = (len(wins) / count * 100.0) if count > 0 else 0.0
    expectancy = (sum(t.pnl_usd for t in trades) / count) if count > 0 else 0.0
    avg_r = (sum(t.r_multiple for t in trades) / count) if count > 0 else 0.0

    payload: dict[str, Any] = {
        "initial_equity": round(init_eq, 2),
        "final_equity": round(final_equity, 2),
        "net_pnl_usd": round(net_pnl, 2),
        "return_pct": round(return_pct, 4),
        "max_drawdown_pct": round(max_dd_pct, 4),
        "sharpe_ratio": round(sharpe, 4),
        "trade_count": count,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 4),
        "expectancy_usd": round(expectancy, 2),
        "avg_r_multiple": round(avg_r, 4),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload["valuation_sha256"] = digest
    return payload


def _unrealized_pnl(pos: _OpenPosition, mark_price: float) -> float:
    """Compute mark-to-market unrealized PnL for an open position.

    Args:
        pos: Active open position.
        mark_price: Current candle price.

    Returns:
        Signed unrealized PnL in USD.
    """
    direction = 1.0 if pos.side == "long" else -1.0
    return (mark_price - pos.entry_price) * direction * pos.qty * pos.point_value


def _close_position(
    pos: _OpenPosition,
    *,
    exit_idx: int,
    exit_time: int,
    exit_price: float,
    reason: str,
    cost_usd: float = 0.0,
) -> TradeRecord:
    """Finalize an open position into an immutable :class:`TradeRecord`.

    Args:
        pos: Active open position being closed.
        exit_idx: Bar index where the exit occurred.
        exit_time: Exit candle UTC epoch timestamp.
        exit_price: Executed exit price.
        reason: Exit reason tag (``stop``, ``target``, ``manual_close``, ``eod``).
        cost_usd: Total execution costs charged to this close.

    Returns:
        Completed :class:`TradeRecord`.
    """
    direction = 1.0 if pos.side == "long" else -1.0
    pnl = (exit_price - pos.entry_price) * direction * pos.qty * pos.point_value - cost_usd
    stop = pos.initial_stop_price if pos.initial_stop_price is not None else pos.bracket.stop_price
    risk_per_unit = abs(pos.entry_price - stop) * pos.qty * pos.point_value
    r_mult = pnl / risk_per_unit if risk_per_unit > 0.0 else 0.0
    return TradeRecord(
        trade_id=pos.trade_id,
        mode=pos.mode,
        side=pos.side,
        entry_idx=pos.entry_idx,
        exit_idx=exit_idx,
        entry_time=pos.entry_time,
        exit_time=exit_time,
        entry_price=round(pos.entry_price, 4),
        exit_price=round(exit_price, 4),
        stop_price=round(pos.bracket.stop_price, 4),
        target_price=round(pos.bracket.target_price, 4),
        qty=round(pos.qty, 4),
        pnl_usd=round(pnl, 2),
        r_multiple=round(r_mult, 4),
        exit_reason=reason,
        feed_identity=pos.feed_identity,
        feed_bar_count=pos.feed_bar_count,
        decision_id=pos.decision_id,
    )


def _check_oco_hit(pos: _OpenPosition, bar: Mapping[str, Any]) -> tuple[str, float] | None:
    """Check whether a bar's high/low conservatively triggers the position's stop or target.

    Stop is checked before target when both touch inside the same bar (worst-case
    fill assumption to prevent optimistic backtest inflation).

    Args:
        pos: Active open position.
        bar: OHLC candle mapping.

    Returns:
        ``(reason, exit_price)`` when triggered, else ``None``.
    """
    high = float(bar["high"])
    low = float(bar["low"])
    opening = float(bar.get("open", bar["close"]))
    if pos.side == "long":
        if opening <= pos.bracket.stop_price:
            pos.bracket.trigger_stop()
            return "stop", opening
        if opening >= pos.bracket.target_price:
            pos.bracket.trigger_target()
            return "target", opening
        if low <= pos.bracket.stop_price:
            pos.bracket.trigger_stop()
            return "stop", pos.bracket.stop_price
        if high >= pos.bracket.target_price:
            pos.bracket.trigger_target()
            return "target", pos.bracket.target_price
    else:
        if opening >= pos.bracket.stop_price:
            pos.bracket.trigger_stop()
            return "stop", opening
        if opening <= pos.bracket.target_price:
            pos.bracket.trigger_target()
            return "target", opening
        if high >= pos.bracket.stop_price:
            pos.bracket.trigger_stop()
            return "stop", pos.bracket.stop_price
        if low <= pos.bracket.target_price:
            pos.bracket.trigger_target()
            return "target", pos.bracket.target_price
    return None


def _drawdown_curve(initial_equity: float, equity_curve: Sequence[float]) -> list[float]:
    """Compute percentage drawdown series aligned with ``equity_curve``.

    Args:
        initial_equity: Starting equity.
        equity_curve: Chronological equity values.

    Returns:
        Non-positive drawdown percentages aligned with ``equity_curve``.
    """
    peak = initial_equity
    out: list[float] = []
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = -((peak - eq) / peak * 100.0) if peak > 0.0 else 0.0
        out.append(round(dd, 4))
    return out


def run_auto_strategy_backtest(
    candles: Sequence[Mapping[str, Any]],
    *,
    strategy: str = "ema_fvg",
    initial_equity: float = 100_000.0,
    risk_per_trade_pct: float = 0.01,
    rr_ratio: float = 2.0,
    point_value: float = 1.0,
) -> dict[str, Any]:
    """Run a deterministic causal bar-by-bar auto-model backtest on ``candles``.

    Args:
        candles: Chronologically ordered OHLCV bar dicts.
        strategy: Policy mode (``ema_fvg`` or ``breakout``).
        initial_equity: Positive starting account equity in USD.
        risk_per_trade_pct: Fraction of equity risked per trade in ``(0, 0.2]``.
        rr_ratio: Positive reward-to-risk target multiplier.
        point_value: Dollar value per 1.0 price point per unit quantity.

    Returns:
        Dictionary with ``trades``, ``markers``, ``equity_curve``, ``drawdown_curve``,
        and ``valuation`` metrics.
    """
    require(len(candles) >= 5, "at least 5 candles are required for backtest")
    init_eq = require_positive(initial_equity, "initial_equity")
    risk_frac = require_positive(risk_per_trade_pct, "risk_per_trade_pct")
    require(
        risk_frac <= 0.2,
        "risk_per_trade_pct must be <= 0.2",
        context={"risk_per_trade_pct": risk_frac},
    )
    rr = require_positive(rr_ratio, "rr_ratio")
    pv = require_positive(point_value, "point_value")
    strat = strategy.strip().lower()
    require(
        strat in {"ema_fvg", "breakout", "mean_reversion"},
        "unsupported strategy",
        context={"strategy": strat},
    )

    balance = init_eq
    equity_curve: list[float] = []
    trades: list[TradeRecord] = []
    markers: list[dict[str, Any]] = []
    open_pos: _OpenPosition | None = None
    next_id = 1
    ema_fast = float(candles[0]["close"])
    ema_slow = float(candles[0]["close"])
    alpha_fast = 2.0 / 10.0
    alpha_slow = 2.0 / 22.0

    for idx, bar in enumerate(candles):
        close = float(bar["close"])
        high = float(bar["high"])
        low = float(bar["low"])
        stamp = int(bar["time"])

        ema_fast = alpha_fast * close + (1.0 - alpha_fast) * ema_fast
        ema_slow = alpha_slow * close + (1.0 - alpha_slow) * ema_slow

        if open_pos is not None and idx > open_pos.entry_idx:
            hit = _check_oco_hit(open_pos, bar)
            if hit is not None:
                reason, exit_price = hit
                trade = _close_position(
                    open_pos,
                    exit_idx=idx,
                    exit_time=stamp,
                    exit_price=exit_price,
                    reason=reason,
                )
                balance += trade.pnl_usd
                trades.append(trade)
                markers.append(
                    {
                        "idx": idx,
                        "time": stamp,
                        "price": round(exit_price, 4),
                        "kind": "exit",
                        "side": open_pos.side,
                        "text": f"EXIT {reason.upper()} ({trade.pnl_usd:+.0f}$)",
                    }
                )
                open_pos = None

        if open_pos is None and idx >= 3 and idx < len(candles) - 2:
            signal: Literal["long", "short"] | None = None
            if strat == "ema_fvg":
                prev2 = candles[idx - 2]
                if ema_fast > ema_slow and low > float(prev2["high"]):
                    signal = "long"
                elif ema_fast < ema_slow and high < float(prev2["low"]):
                    signal = "short"
            elif strat == "mean_reversion":
                window = [float(b["close"]) for b in candles[max(0, idx - 19) : idx + 1]]
                mean_c = sum(window) / len(window)
                var_c = sum((x - mean_c) ** 2 for x in window) / len(window)
                std_c = math.sqrt(var_c)
                if std_c > 0.0:
                    if close < mean_c - 1.8 * std_c:
                        signal = "long"
                    elif close > mean_c + 1.8 * std_c:
                        signal = "short"
            else:
                recent = candles[max(0, idx - 5) : idx]
                hi_prev = max(float(b["high"]) for b in recent)
                lo_prev = min(float(b["low"]) for b in recent)
                if close > hi_prev:
                    signal = "long"
                elif close < lo_prev:
                    signal = "short"

            if signal is not None:
                bar_range = max(high - low, close * 0.001)
                stop_dist = max(bar_range * 1.2, close * 0.001)
                qty = max(0.01, (balance * risk_frac) / (stop_dist * pv))
                if signal == "long":
                    stop_p = close - stop_dist
                    target_p = close + stop_dist * rr
                    direction: Literal[1, -1] = 1
                else:
                    stop_p = close + stop_dist
                    target_p = close - stop_dist * rr
                    direction = -1
                bracket = OcoBracketState(
                    entry_price=close,
                    stop_price=stop_p,
                    target_price=target_p,
                    direction=direction,
                )
                open_pos = _OpenPosition(
                    trade_id=next_id,
                    mode="auto",
                    side=signal,
                    entry_idx=idx,
                    entry_time=stamp,
                    entry_price=close,
                    qty=qty,
                    bracket=bracket,
                    point_value=pv,
                )
                next_id += 1
                markers.append(
                    {
                        "idx": idx,
                        "time": stamp,
                        "price": round(close, 4),
                        "kind": "entry",
                        "side": signal,
                        "text": f"AUTO {signal.upper()}",
                    }
                )

        mtm = balance + (_unrealized_pnl(open_pos, close) if open_pos is not None else 0.0)
        equity_curve.append(round(mtm, 2))

    if open_pos is not None:
        last_idx = len(candles) - 1
        last_bar = candles[last_idx]
        trade = _close_position(
            open_pos,
            exit_idx=last_idx,
            exit_time=int(last_bar["time"]),
            exit_price=float(last_bar["close"]),
            reason="eod",
        )
        balance += trade.pnl_usd
        trades.append(trade)
        equity_curve[-1] = round(balance, 2)
        markers.append(
            {
                "idx": last_idx,
                "time": int(last_bar["time"]),
                "price": round(float(last_bar["close"]), 4),
                "kind": "exit",
                "side": open_pos.side,
                "text": f"EOD ({trade.pnl_usd:+.0f}$)",
            }
        )

    return {
        "strategy": strat,
        "trades": [asdict(t) for t in trades],
        "markers": markers,
        "equity_curve": equity_curve,
        "drawdown_curve": _drawdown_curve(init_eq, equity_curve),
        "valuation": compute_valuation_metrics(init_eq, equity_curve, trades),
    }


def compute_paper_position_size(
    *,
    mode: str,
    amount: float,
    equity: float,
    entry_price: float,
    stop_price: float,
    point_value: float,
    quantity_step: float,
    max_quantity: float,
) -> dict[str, float]:
    """Size a paper order in account units, rounding down to the allowed increment.

    Args:
        mode: Sizing mode for cash risk, equity percentage, or notional value.
        amount: Requested cash risk, equity percentage, or notional value.
        equity: Current paper account equity in dollars.
        entry_price: Proposed entry price in source price units.
        stop_price: Proposed stop price in source price units.
        point_value: Dollar value of one price unit for one unit of quantity.
        quantity_step: Minimum permitted quantity increment.
        max_quantity: Maximum permitted quantity, or zero when uncapped.

    Returns:
        Quantity, risk, notional value, and point value after rounding.
    """
    eq = require_positive(equity, "equity")
    entry = require_positive(entry_price, "entry_price")
    stop = require_positive(stop_price, "stop_price")
    pv = require_positive(point_value, "point_value")
    step = require_positive(quantity_step, "quantity_step")
    value = require_positive(amount, "amount")
    cap = require_finite(max_quantity, "max_quantity")
    distance = abs(entry - stop)
    require(distance > 0, "entry_price and stop_price must differ")
    require(mode in {"cash_risk", "percent_risk", "notional"}, "unknown sizing mode")
    if mode == "percent_risk":
        require(value <= 10, "risk_pct must be <= 10%")
    raw = (
        value / (entry * pv)
        if mode == "notional"
        else ((eq * value / 100 if mode == "percent_risk" else value) / (distance * pv))
    )
    if cap > 0:
        raw = min(raw, cap)
    units = (Decimal(str(raw)) / Decimal(str(step))).to_integral_value(rounding=ROUND_FLOOR)
    qty = float(units * Decimal(str(step)))
    return {
        "qty": qty,
        "risk_usd": round(qty * distance * pv, 2),
        "notional_usd": round(qty * entry * pv, 2),
        "point_value": pv,
    }


def compute_position_size(
    *,
    equity: float,
    risk_pct: float,
    entry_price: float,
    stop_price: float,
    point_value: float = 1.0,
) -> dict[str, Any]:
    """Calculate disciplined position size from account equity and stop distance.

    Args:
        equity: Positive account equity in USD.
        risk_pct: Risk percentage in ``(0, 10]`` (for example ``1.0`` for 1%).
        entry_price: Planned entry price.
        stop_price: Protective stop-loss price.
        point_value: Dollar value per 1.0 price point per unit quantity.

    Returns:
        Dictionary with ``risk_usd``, ``stop_distance``, and recommended ``qty``.
    """
    eq = require_positive(equity, "equity")
    rp = require_positive(risk_pct, "risk_pct")
    require(rp <= 10.0, "risk_pct must be <= 10%")
    entry = require_finite(entry_price, "entry_price")
    stop = require_finite(stop_price, "stop_price")
    pv = require_positive(point_value, "point_value")
    stop_dist = abs(entry - stop)
    require(stop_dist > 1e-9, "entry_price and stop_price must differ")
    risk_usd = eq * (rp / 100.0)
    qty = risk_usd / (stop_dist * pv)
    return {
        "equity": round(eq, 2),
        "risk_pct": round(rp, 4),
        "risk_usd": round(risk_usd, 2),
        "stop_distance": round(stop_dist, 4),
        "qty": round(qty, 4),
    }


_ACCOUNT_PRESETS: dict[str, dict[str, Any]] = {
    "50k_combine": {
        "account_name": "Demo $50K Combine",
        "initial_equity": 50_000.0,
        "daily_loss_limit_usd": 1_000.0,
        "trailing_max_dd_usd": 2_000.0,
        "profit_target_usd": 3_000.0,
    },
    "100k_combine": {
        "account_name": "Demo $100K Combine",
        "initial_equity": 100_000.0,
        "daily_loss_limit_usd": 2_000.0,
        "trailing_max_dd_usd": 3_000.0,
        "profit_target_usd": 6_000.0,
    },
    "150k_express": {
        "account_name": "Demo $150K Express",
        "initial_equity": 150_000.0,
        "daily_loss_limit_usd": 3_000.0,
        "trailing_max_dd_usd": 4_500.0,
        "profit_target_usd": 9_000.0,
    },
}


class StudioPaperSession:
    """Stateful interactive paper-trading session with TopstepX demo-account risk rules."""

    def __init__(
        self,
        *,
        initial_equity: float = 100_000.0,
        enforce_risk_limits: bool = True,
        risk_config: Any = None,
    ) -> None:
        """Initialize a clean paper-trading session.

        Args:
            initial_equity: Positive starting cash balance in USD.
            enforce_risk_limits: Whether DLL/MLL breach latches auto-flatten and lock orders.
            risk_config: Optional canonical training configuration for an enforced policy ledger.
        """
        self.risk_ledger = StudioRiskLedger(risk_config) if risk_config is not None else None
        if self.risk_ledger is not None:
            require(enforce_risk_limits, "configured account risk cannot be disabled")
        if self.risk_ledger is not None:
            initial_equity = self.risk_ledger.initial
        self.initial_equity: float = initial_equity
        self.enforce_risk_limits: bool = enforce_risk_limits
        self.account_name: str = "Demo $100K Combine"
        self.account_preset: str = "100k_combine"
        self.daily_loss_limit_usd: float = 2_000.0
        self.trailing_max_dd_usd: float = 3_000.0
        self.profit_target_usd: float = 6_000.0
        self.lock_on_profit_target: bool = False
        self.account_id: str = "acc_100k"
        self.max_position_size: float = 0.0
        self.blocked_symbols: list[str] = []
        self.dll_action: str = "liquidate_block"
        self.allowed_hours_utc: str = ""
        self.timed_lockout_until_utc: str | None = None
        self.reset(initial_equity=initial_equity)

    def reset(self, *, initial_equity: float | None = None) -> None:
        """Clear all positions, pending orders, trades, breach latches, and equity history.

        Args:
            initial_equity: Optional positive starting cash balance in USD.
        """
        require(
            self.risk_ledger is None or not hasattr(self, "balance"),
            "configured account ledger cannot be reset",
        )
        eq = self.initial_equity if initial_equity is None else initial_equity
        self.initial_equity = require_positive(eq, "initial_equity")
        if self.risk_ledger is not None:
            require(
                self.initial_equity == self.risk_ledger.initial,
                "configured balance cannot be changed",
            )
            self.risk_ledger.reset()
        self.balance = self.initial_equity
        self.peak_equity = self.initial_equity
        self.realized_pnl_usd = 0.0
        self.last_price = 0.0
        self.cursor_idx = 0
        self._last_replay_idx = -1
        self._last_replay_bar: tuple[int, float, float, float, float] | None = None
        self.open_position: _OpenPosition | None = None
        self.pending_orders: list[dict[str, Any]] = []
        self.order_rejections: list[dict[str, Any]] = []
        self.trailing_distance: float = 0.0
        self.commission_per_unit: float = (
            2 * self.risk_ledger.costs["commission_per_lot"] if self.risk_ledger else 0.0
        )
        self.spread_points: float = (
            max(self.risk_ledger.costs["spread_us100"], self.risk_ledger.costs["spread_us500"])
            if self.risk_ledger
            else 0.0
        )
        self.slippage_points: float = (
            2 * self.risk_ledger.costs["slippage_points"] if self.risk_ledger else 0.0
        )
        self.lockout_active: bool = False
        self.lockout_reason: str = ""
        self.breach_type: str = ""
        self.trades: list[TradeRecord] = []
        self.equity_curve: list[float] = [round(self.initial_equity, 2)]
        self.next_trade_id = 1
        self.execution_namespace = uuid.uuid4().hex
        self._next_pending_id = 1
        self.instrument_symbol: str | None = None
        self.feed_identity: dict[str, str] | None = None
        self.feed_bar_count: int | None = None
        self.chart_cache: dict[str, Any] | None = None
        self._replay_snapshots: dict[int, dict[str, Any]] = {}
        self._replay_branches: list[dict[str, Any]] = []

    def configure_account(
        self,
        *,
        account_name: str | None = None,
        account_preset: str | None = None,
        initial_equity: float | None = None,
        daily_loss_limit_usd: float | None = None,
        trailing_max_dd_usd: float | None = None,
        profit_target_usd: float | None = None,
        lock_on_profit_target: bool | None = None,
        reset_session: bool = False,
    ) -> dict[str, Any]:
        """Update TopstepX demo account preset or risk limits, optionally resetting state.

        Args:
            account_name: Display label for the demo account.
            account_preset: Preset key (``50k_combine``, ``100k_combine``, ``150k_express``, ``custom``).
            initial_equity: Starting balance in USD (used on reset or preset change).
            daily_loss_limit_usd: Positive daily loss limit threshold in USD.
            trailing_max_dd_usd: Positive trailing maximum drawdown limit in USD.
            profit_target_usd: Positive profit target in USD.
            lock_on_profit_target: Optional toggle to auto-lock when profit target is reached.
            reset_session: Whether to clear trades, positions, and breach latches.

        Returns:
            Updated session snapshot including enriched ``account`` metrics.
        """
        require(
            self.risk_ledger is None
            or all(
                value is None
                for value in (
                    initial_equity,
                    daily_loss_limit_usd,
                    trailing_max_dd_usd,
                    profit_target_usd,
                    lock_on_profit_target,
                )
            )
            and not account_preset,
            "configured policy limits cannot be overridden",
        )
        require(
            self.risk_ledger is None or not reset_session,
            "configured account ledger cannot be reset",
        )
        if lock_on_profit_target is not None:
            self.lock_on_profit_target = bool(lock_on_profit_target)
        preset_key = (account_preset or "").strip().lower()
        should_reset = bool(reset_session)
        if preset_key in _ACCOUNT_PRESETS:
            spec = _ACCOUNT_PRESETS[preset_key]
            self.account_preset = preset_key
            self.account_name = account_name.strip() if account_name else spec["account_name"]
            self.daily_loss_limit_usd = float(
                spec["daily_loss_limit_usd"]
                if daily_loss_limit_usd is None
                else daily_loss_limit_usd
            )
            self.trailing_max_dd_usd = float(
                spec["trailing_max_dd_usd"] if trailing_max_dd_usd is None else trailing_max_dd_usd
            )
            self.profit_target_usd = float(
                spec["profit_target_usd"] if profit_target_usd is None else profit_target_usd
            )
            next_eq = float(spec["initial_equity"] if initial_equity is None else initial_equity)
            if should_reset or abs(next_eq - self.initial_equity) > 1e-6:
                self.reset(initial_equity=next_eq)
        else:
            if preset_key:
                self.account_preset = preset_key
            if account_name and account_name.strip():
                self.account_name = account_name.strip()
            if daily_loss_limit_usd is not None:
                self.daily_loss_limit_usd = require_positive(
                    daily_loss_limit_usd, "daily_loss_limit_usd"
                )
            if trailing_max_dd_usd is not None:
                self.trailing_max_dd_usd = require_positive(
                    trailing_max_dd_usd, "trailing_max_dd_usd"
                )
            if profit_target_usd is not None:
                self.profit_target_usd = require_positive(profit_target_usd, "profit_target_usd")
            if should_reset:
                self.reset(initial_equity=initial_equity)
        return self.snapshot()

    def _is_timed_lockout_active(self) -> bool:
        """Check whether a personal timed lockout deadline is still in the future.

        Returns:
            ``True`` while the current UTC time precedes ``timed_lockout_until_utc``.
        """
        if not self.timed_lockout_until_utc:
            return False
        try:
            until = datetime.fromisoformat(self.timed_lockout_until_utc)
            if until.tzinfo is None:
                until = until.replace(tzinfo=UTC)
            return datetime.now(tz=UTC) < until
        except ValueError:
            return False

    def configure_risk_rules(
        self,
        *,
        max_position_size: float | None = None,
        blocked_symbols: Sequence[str] | None = None,
        dll_action: str | None = None,
        allowed_hours_utc: str | None = None,
        timed_lockout_minutes: int | None = None,
        daily_loss_limit_usd: float | None = None,
        profit_target_usd: float | None = None,
        lock_on_profit_target: bool | None = None,
    ) -> dict[str, Any]:
        """Configure TopstepX-style personal risk guardrails and optional timed lockout.

        Args:
            max_position_size: Optional max contract/lot cap (``0`` disables the cap).
            blocked_symbols: Optional list of symbol names blocked from trading.
            dll_action: Action on DLL hit (``liquidate_block``, ``liquidate_only``, ``warn``).
            allowed_hours_utc: Optional UTC trading window string (e.g. ``13:00-21:00``).
            timed_lockout_minutes: If positive, hard-locks order entry for N minutes.
            daily_loss_limit_usd: Optional updated personal daily loss limit in USD.
            profit_target_usd: Optional updated personal daily profit target in USD.
            lock_on_profit_target: Optional auto-lock on reaching profit target.

        Returns:
            Updated session snapshot.
        """
        require(
            self.risk_ledger is None
            or all(
                value is None
                for value in (
                    daily_loss_limit_usd,
                    profit_target_usd,
                    lock_on_profit_target,
                    dll_action,
                )
            ),
            "configured policy limits cannot be overridden",
        )
        if max_position_size is not None:
            val = require_finite(max_position_size, "max_position_size")
            require(val >= 0.0, "max_position_size must be non-negative")
            self.max_position_size = val
        if blocked_symbols is not None:
            self.blocked_symbols = sorted(
                {str(s).strip().upper() for s in blocked_symbols if str(s).strip()}
            )
        if dll_action is not None:
            act = str(dll_action).strip().lower()
            require(
                act in ("liquidate_block", "liquidate_only", "warn"),
                "dll_action must be liquidate_block, liquidate_only, or warn",
            )
            self.dll_action = act
        if allowed_hours_utc is not None:
            self.allowed_hours_utc = str(allowed_hours_utc).strip()
        if daily_loss_limit_usd is not None:
            self.daily_loss_limit_usd = require_positive(
                daily_loss_limit_usd, "daily_loss_limit_usd"
            )
        if profit_target_usd is not None:
            self.profit_target_usd = require_positive(profit_target_usd, "profit_target_usd")
        if lock_on_profit_target is not None:
            self.lock_on_profit_target = bool(lock_on_profit_target)
        if timed_lockout_minutes is not None and timed_lockout_minutes > 0:
            until = datetime.now(tz=UTC) + timedelta(minutes=int(timed_lockout_minutes))
            self.timed_lockout_until_utc = until.isoformat()
            self.lockout_active = True
            self.lockout_reason = f"timed_lockout_{int(timed_lockout_minutes)}m"
        return self.snapshot()

    def set_lockout(self, locked: bool, reason: str = "manual_lockout") -> dict[str, Any]:
        """Toggle personal risk lockout; refuses to unlock an active breach or timed lockout.

        Args:
            locked: ``True`` to lock order placement, ``False`` to unlock.
            reason: Audit reason recorded when locking.

        Returns:
            Updated session snapshot.
        """
        if locked:
            self.lockout_active = True
            self.lockout_reason = reason.strip() or "manual_lockout"
        else:
            require(
                not self.breach_type,
                f"cannot unlock breached account ({self.breach_type}); reset demo account first",
            )
            require(
                not self._is_timed_lockout_active(),
                f"cannot unlock during active timed lockout until {self.timed_lockout_until_utc}",
            )
            self.timed_lockout_until_utc = None
            self.lockout_active = False
            self.lockout_reason = ""
        return self.snapshot()

    def _record_close(
        self, *, price: float, timestamp: int, bar_idx: int, reason: str, record_equity: bool = True
    ) -> None:
        """Record a paper position close and update the account ledger.

        Args:
            price: Executable paper price used for marking or closing.
            timestamp: Timestamp of the observation or event.
            bar_idx: Index of the current executable bar.
            reason: Reason recorded for the terminal state.
            record_equity: Whether to append the close to the equity history.
        """
        pos = self.open_position
        if pos is None:
            raise InvariantViolationError("no open position")
        trade = _close_position(
            pos,
            exit_idx=bar_idx,
            exit_time=timestamp,
            exit_price=price,
            reason=reason,
            cost_usd=self._effective_cost_usd(pos.qty, pos.point_value),
        )
        self.balance += trade.pnl_usd
        if self.risk_ledger is not None:
            self.risk_ledger.close(trade.pnl_usd)
        self.realized_pnl_usd += trade.pnl_usd
        self.trades.append(trade)
        self.open_position = None
        self.trailing_distance = 0.0
        if record_equity:
            self.equity_curve.append(round(self.balance, 2))

    def _evaluate_risk_limits(
        self, *, mark_price: float, timestamp: int, bar_idx: int, record_equity: bool = True
    ) -> None:
        """Check DLL and trailing MLL against mark-to-market equity; auto-flatten on breach.

        Args:
            mark_price: Latest market price used for unrealized PnL.
            timestamp: UTC epoch timestamp for any forced liquidation.
            bar_idx: Current bar index for any forced liquidation.
            record_equity: Whether a forced close records an equity observation immediately.
        """
        unrealized = (
            _unrealized_pnl(self.open_position, mark_price)
            if self.open_position is not None
            else 0.0
        )
        equity = self.balance + unrealized
        if equity > self.peak_equity:
            self.peak_equity = equity
        if self.risk_ledger is not None:
            if (
                self.risk_ledger.session_id is None
                or self.risk_ledger.policy.daily_loss_reset_source == "prague_midnight"
            ):
                self.risk_ledger.advance(
                    timestamp, None, open_position=self.open_position is not None
                )
            breach = self.risk_ledger.mark(unrealized, timestamp)
            if not self.enforce_risk_limits or self.breach_type:
                return
            if breach:
                if self.open_position is not None:
                    self._record_close(
                        price=mark_price,
                        timestamp=timestamp,
                        bar_idx=bar_idx,
                        reason=f"breach_{breach}",
                        record_equity=record_equity,
                    )
                self.pending_orders.clear()
                self.breach_type = breach
                self.lockout_active = True
                self.lockout_reason = breach
            elif self.open_position is None:
                payout = self.risk_ledger.payout(timestamp)
                if payout:
                    self.balance = self.risk_ledger.account.balance
                    self.peak_equity = max(self.peak_equity, self.balance)
            return
        if not self.enforce_risk_limits or self.breach_type:
            return
        daily_pnl = equity - self.initial_equity
        if (
            self.lock_on_profit_target
            and not self.lockout_active
            and self.profit_target_usd > 0.0
            and daily_pnl >= self.profit_target_usd
        ):
            if self.open_position is not None:
                self._record_close(
                    bar_idx=bar_idx,
                    timestamp=timestamp,
                    price=mark_price,
                    reason="profit_target_lock",
                    record_equity=record_equity,
                )
            self.pending_orders.clear()
            self.lockout_active = True
            self.lockout_reason = "profit_target_reached"
            return
        drawdown = max(0.0, self.peak_equity - equity)
        breach = ""
        if self.daily_loss_limit_usd > 0.0 and (
            daily_pnl <= -self.daily_loss_limit_usd
            or math.isclose(daily_pnl, -self.daily_loss_limit_usd, rel_tol=0.0, abs_tol=1e-8)
        ):
            breach = "daily_loss_limit"
        elif self.trailing_max_dd_usd > 0.0 and (
            drawdown >= self.trailing_max_dd_usd
            or math.isclose(drawdown, self.trailing_max_dd_usd, rel_tol=0.0, abs_tol=1e-8)
        ):
            breach = "trailing_max_drawdown"
        if not breach:
            return
        if self.open_position is not None:
            self._record_close(
                bar_idx=bar_idx,
                timestamp=timestamp,
                price=mark_price,
                reason=f"breach_{breach}",
                record_equity=record_equity,
            )
        self.pending_orders.clear()
        self.breach_type = breach
        self.lockout_active = True
        self.lockout_reason = breach

    def set_cost_model(
        self,
        *,
        commission_per_unit: float = 0.0,
        spread_points: float = 0.0,
        slippage_points: float = 0.0,
    ) -> dict[str, Any]:
        """Configure realistic round-trip commission, spread, and slippage assumptions.

        Args:
            commission_per_unit: Non-negative USD fee per unit closed.
            spread_points: Non-negative full bid-ask spread in price points.
            slippage_points: Non-negative expected execution slippage in points.

        Returns:
            Updated session snapshot.
        """
        require(self.risk_ledger is None, "configured execution costs cannot be overridden")
        comm = require_finite(commission_per_unit, "commission_per_unit")
        spr = require_finite(spread_points, "spread_points")
        slp = require_finite(slippage_points, "slippage_points")
        require(comm >= 0.0 and spr >= 0.0 and slp >= 0.0, "cost parameters must be non-negative")
        self.commission_per_unit = comm
        self.spread_points = spr
        self.slippage_points = slp
        return self.snapshot()

    def bind_instrument(self, symbol: str) -> None:
        """Apply the configured execution costs for the selected paper instrument.

        Args:
            symbol: Instrument symbol for the paper or market-data operation.
        """
        require(
            not (self.open_position or self.pending_orders) or self.instrument_symbol == symbol,
            "paper positions belong to another symbol",
        )
        if self.risk_ledger is not None:
            self.commission_per_unit, self.spread_points, self.slippage_points = (
                self.risk_ledger.instrument_costs(symbol)
            )
        self.instrument_symbol = symbol

    def _effective_cost_usd(self, qty: float, point_value: float) -> float:
        """Compute total transaction cost in USD for closing ``qty`` units.

        Args:
            qty: Position size closed.
            point_value: Dollar value per price point per unit.

        Returns:
            Non-negative USD cost deduction.
        """
        return (
            self.commission_per_unit + (self.spread_points + self.slippage_points) * point_value
        ) * qty

    def place_pending_order(
        self,
        *,
        side: Literal["long", "short"],
        order_type: Literal["limit", "stop"],
        trigger_price: float,
        stop_price: float,
        target_price: float,
        qty: float,
        trailing_distance: float = 0.0,
        point_value: float | None = None,
    ) -> dict[str, Any]:
        """Queue a pending Limit or Stop entry order evaluated during replay/ticks.

        Args:
            side: ``"long"`` or ``"short"``.
            order_type: ``"limit"`` or ``"stop"``.
            trigger_price: Price level that activates the entry.
            stop_price: Protective stop-loss price once filled.
            target_price: Protective take-profit price once filled.
            qty: Positive position quantity.
            trailing_distance: Optional non-negative trailing stop distance in points.
            point_value: Optional paper value per price unit.

        Returns:
            Updated session snapshot containing the queued pending order.
        """
        require(
            not self.lockout_active and not self._is_timed_lockout_active(),
            f"account locked: {self.lockout_reason or 'risk_lockout'}",
        )
        require(side in ("long", "short"), "side must be 'long' or 'short'")
        require(order_type in ("limit", "stop"), "order_type must be 'limit' or 'stop'")
        trig = require_finite(trigger_price, "trigger_price")
        sl = require_finite(stop_price, "stop_price")
        tp = require_finite(target_price, "target_price")
        q = require_positive(qty, "qty")
        if point_value is not None:
            require(self.risk_ledger is None, "configured point value cannot be overridden")
            point_value = require_positive(point_value, "point_value")
        if self.risk_ledger is not None:
            pv = self.risk_ledger.point_value
            risk = abs(trig - sl) * q * pv + self._effective_cost_usd(q, pv)
            require(
                self.risk_ledger.permits_stop_risk(risk), "pending order exceeds configured risk"
            )
        require(
            self.max_position_size <= 0.0 or q <= self.max_position_size,
            f"qty {q} exceeds personal max_position_size ({self.max_position_size})",
        )
        tr = require_finite(trailing_distance, "trailing_distance")
        require(tr >= 0.0, "trailing_distance must be non-negative")
        require(
            sl < trig < tp if side == "long" else tp < trig < sl,
            "pending bracket must surround the trigger price",
        )
        order = {
            "order_id": f"P{self._next_pending_id}",
            "side": side,
            "order_type": order_type,
            "trigger_price": round(trig, 4),
            "stop_price": round(sl, 4),
            "target_price": round(tp, 4),
            "qty": round(q, 4),
            "trailing_distance": round(tr, 4),
        }
        if point_value is not None:
            order["point_value"] = point_value
        self._next_pending_id += 1
        self.pending_orders.append(order)
        return self.snapshot()

    def cancel_pending_order(self, order_id: str) -> dict[str, Any]:
        """Cancel a queued pending order by identifier.

        Args:
            order_id: Pending order identifier (for example ``P1``).

        Returns:
            Updated session snapshot.
        """
        self.pending_orders = [o for o in self.pending_orders if o["order_id"] != order_id.strip()]
        return self.snapshot()

    def cancel_all_pending_orders(self) -> dict[str, Any]:
        """Cancel every queued pending Limit/Stop order.

        Returns:
            Updated session snapshot.
        """
        self.pending_orders.clear()
        return self.snapshot()

    def update_pending_order(self, order_id: str, *, trigger_price: float) -> dict[str, Any]:
        """Drag-move a pending Limit/Stop order to a new trigger price, shifting its bracket.

        Args:
            order_id: Pending order identifier (for example ``P1``).
            trigger_price: New trigger price level.

        Returns:
            Updated session snapshot.
        """
        target_id = order_id.strip()
        new_trig = require_finite(trigger_price, "trigger_price")
        for order in self.pending_orders:
            if order["order_id"] == target_id:
                require(new_trig > 0, "trigger price must be positive")
                old_trig = float(order["trigger_price"])
                delta = new_trig - old_trig
                require(
                    float(order["stop_price"]) + delta > 0
                    and float(order["target_price"]) + delta > 0,
                    "shifted brackets must be positive",
                )
                order["trigger_price"] = round(new_trig, 4)
                order["stop_price"] = round(float(order["stop_price"]) + delta, 4)
                order["target_price"] = round(float(order["target_price"]) + delta, 4)
                return self.snapshot()
        raise InvariantViolationError(f"pending order not found: {target_id}")

    def update_open_brackets(
        self,
        *,
        stop_price: float | None = None,
        target_price: float | None = None,
    ) -> dict[str, Any]:
        """Modify the active position's protective stop-loss and/or take-profit levels.

        Args:
            stop_price: Optional new stop-loss price.
            target_price: Optional new take-profit price.

        Returns:
            Updated session snapshot.
        """
        if self.open_position is None:
            raise InvariantViolationError("no open position to modify brackets")
        pos = self.open_position
        next_sl = (
            pos.bracket.stop_price
            if stop_price is None
            else require_finite(stop_price, "stop_price")
        )
        next_tp = (
            pos.bracket.target_price
            if target_price is None
            else require_finite(target_price, "target_price")
        )
        mark = self.last_price or pos.entry_price
        require(
            next_sl > 0
            and next_tp > 0
            and (next_sl <= mark < next_tp if pos.side == "long" else next_tp < mark <= next_sl),
            "brackets must surround the current price",
        )
        if self.risk_ledger is not None:
            direction = 1 if pos.side == "long" else -1
            risk = max(0.0, (pos.entry_price - next_sl) * direction) * pos.qty * pos.point_value
            cost = self._effective_cost_usd(pos.qty, pos.point_value)
            risk += cost
            require(self.risk_ledger.permits_stop_risk(risk), "bracket exceeds configured risk")
            floors = list(self.risk_ledger.floors())
            trailing = float(self.risk_ledger.guardrails.trailing_dd_limit)
            if trailing > 0:
                floors.append(self.risk_ledger.account.peak_equity - trailing * self.initial_equity)
            stop_equity = (
                self.balance
                + (next_sl - pos.entry_price) * direction * pos.qty * pos.point_value
                - cost
            )
            require(stop_equity > max(floors), "bracket crosses a configured loss floor")
        pos.bracket.stop_price, pos.bracket.target_price = next_sl, next_tp
        return self.snapshot()

    def move_stop_to_breakeven(self) -> dict[str, Any]:
        """Move the active position's protective stop loss to its entry price.

        Returns:
            Updated session snapshot.
        """
        if self.open_position is None:
            raise InvariantViolationError("no open position to move to breakeven")
        return self.update_open_brackets(stop_price=self.open_position.entry_price)

    def partial_close_open_position(
        self,
        *,
        fraction: float,
        bar_idx: int,
        exit_time: int,
        exit_price: float,
    ) -> dict[str, Any]:
        """Close a fraction of the open position (for example ``0.5`` for 50% scale-out).

        Args:
            fraction: Fraction in ``(0, 1)`` to close immediately.
            bar_idx: Current bar index.
            exit_time: Exit UTC epoch timestamp.
            exit_price: Fill price for the partial close.

        Returns:
            Updated session snapshot with realized partial trade and reduced open qty.
        """
        if self.open_position is None:
            raise InvariantViolationError("no open position for partial close")
        frac = require_positive(fraction, "fraction")
        require(frac < 1.0, "fraction must be strictly < 1.0; use close for full flatten")
        pos = self.open_position
        close_qty = float(Decimal(str(pos.qty)) * Decimal(str(frac)))
        partial_pos = _OpenPosition(
            trade_id=self.next_trade_id,
            mode=pos.mode,
            side=pos.side,
            entry_idx=pos.entry_idx,
            entry_time=pos.entry_time,
            entry_price=pos.entry_price,
            qty=close_qty,
            bracket=pos.bracket,
            point_value=pos.point_value,
            initial_stop_price=pos.initial_stop_price,
            feed_identity=pos.feed_identity,
            feed_bar_count=pos.feed_bar_count,
            decision_id=pos.decision_id,
        )
        self.next_trade_id += 1
        trade = _close_position(
            partial_pos,
            exit_idx=bar_idx,
            exit_time=exit_time,
            exit_price=require_finite(exit_price, "exit_price"),
            reason="partial_close",
            cost_usd=self._effective_cost_usd(close_qty, pos.point_value),
        )
        adj_pnl = trade.pnl_usd
        self.balance += adj_pnl
        self.realized_pnl_usd += adj_pnl
        self.trades.append(trade)
        pos.qty = float(Decimal(str(pos.qty)) - Decimal(str(close_qty)))
        if self.risk_ledger is not None:
            self.risk_ledger.close(adj_pnl, _unrealized_pnl(pos, float(exit_price)))
        self.last_price = float(exit_price)
        self._evaluate_risk_limits(
            mark_price=self.last_price, timestamp=exit_time, bar_idx=bar_idx, record_equity=False
        )
        remaining = (
            _unrealized_pnl(self.open_position, self.last_price) if self.open_position else 0.0
        )
        self.equity_curve.append(round(self.balance + remaining, 2))
        return self.snapshot()

    def place_manual_order(
        self,
        *,
        side: Literal["long", "short"],
        bar_idx: int,
        entry_time: int,
        entry_price: float,
        stop_price: float,
        target_price: float,
        qty: float,
        point_value: float | None = None,
    ) -> dict[str, Any]:
        """Open a validated manual Long/Short setup with OCO stop and target protection.

        Args:
            side: ``"long"`` or ``"short"``.
            bar_idx: Candle index where the order is submitted.
            entry_time: Candle UTC epoch timestamp.
            entry_price: Entry fill price.
            stop_price: Protective stop-loss price.
            target_price: Protective take-profit price.
            qty: Positive position size.
            point_value: Dollar value per point per unit quantity.

        Returns:
            Serialized session snapshot including the active position.
        """
        return self._place_manual_order(
            side=side,
            bar_idx=bar_idx,
            entry_time=entry_time,
            entry_price=entry_price,
            stop_price=stop_price,
            target_price=target_price,
            qty=qty,
            point_value=point_value,
        )

    def _place_manual_order(
        self,
        *,
        side: Literal["long", "short"],
        bar_idx: int,
        entry_time: int,
        entry_price: float,
        stop_price: float,
        target_price: float,
        qty: float,
        point_value: float | None = None,
        _resting_trigger: float | None = None,
    ) -> dict[str, Any]:
        """Open a validated manual Long/Short setup with OCO stop and target protection.

        Args:
            side: ``"long"`` or ``"short"``.
            bar_idx: Candle index where the order is submitted.
            entry_time: Candle UTC epoch timestamp.
            entry_price: Entry fill price.
            stop_price: Protective stop-loss price.
            target_price: Protective take-profit price.
            qty: Positive position size.
            point_value: Dollar value per point per unit quantity.
            _resting_trigger: Validated trigger for an already resting order.

        Returns:
            Serialized session snapshot including the active position.
        """
        require(
            not self.lockout_active and not self._is_timed_lockout_active(),
            f"account locked: {self.lockout_reason or 'risk_lockout'}",
        )
        require(
            self.open_position is None, "close the existing open position before adding another"
        )
        require(side in ("long", "short"), "side must be 'long' or 'short'", context={"side": side})
        entry_v = require_finite(entry_price, "entry_price")
        stop_v = require_finite(stop_price, "stop_price")
        target_v = require_finite(target_price, "target_price")
        qty_v = require_positive(qty, "qty")
        require(
            self.max_position_size <= 0.0 or qty_v <= self.max_position_size,
            f"qty {qty_v} exceeds personal max_position_size ({self.max_position_size})",
        )
        if self.risk_ledger is not None:
            require(
                point_value is None or point_value == self.risk_ledger.point_value,
                "configured point value cannot be overridden",
            )
        pv_v = require_positive(
            point_value
            if point_value is not None
            else (self.risk_ledger.point_value if self.risk_ledger else 1.0),
            "point_value",
        )
        if self.risk_ledger is not None and _resting_trigger is None:
            risk = abs(entry_v - stop_v) * qty_v * pv_v + self._effective_cost_usd(qty_v, pv_v)
            require(self.risk_ledger.permits_stop_risk(risk), "order exceeds configured risk")
        direction: Literal[1, -1] = 1 if side == "long" else -1
        bracket = OcoBracketState(
            entry_price=entry_v if _resting_trigger is None else _resting_trigger,
            stop_price=stop_v,
            target_price=target_v,
            direction=direction,
        )
        bracket.entry_price = entry_v
        self.open_position = _OpenPosition(
            trade_id=self.next_trade_id,
            mode="manual",
            side=side,
            entry_idx=bar_idx,
            entry_time=entry_time,
            entry_price=entry_v,
            qty=qty_v,
            bracket=bracket,
            point_value=pv_v,
            initial_stop_price=stop_v,
            feed_identity=dict(self.feed_identity) if self.feed_identity else None,
            feed_bar_count=self.feed_bar_count,
            decision_id=hashlib.sha256(
                f"{self.account_id}:{self.next_trade_id}:{entry_time}".encode()
            ).hexdigest(),
        )
        self.next_trade_id += 1
        self.cursor_idx = max(self.cursor_idx, bar_idx)
        self.last_price = entry_v
        return self.snapshot()

    def reverse_open_position(
        self,
        *,
        bar_idx: int,
        timestamp: int,
        price: float,
        stop_distance: float | None = None,
        target_distance: float | None = None,
    ) -> dict[str, Any]:
        """Flatten the open position and immediately open the opposite side with equal qty.

        Args:
            bar_idx: Current bar index.
            timestamp: UTC epoch timestamp for close and reopen.
            price: Market execution price.
            stop_distance: Optional SL distance override in points.
            target_distance: Optional TP distance override in points.

        Returns:
            Updated session snapshot.
        """
        if self.open_position is None:
            raise InvariantViolationError("no open position to reverse")
        pos = self.open_position
        fill = require_finite(price, "price")
        sl_dist = (
            abs(pos.entry_price - pos.bracket.stop_price)
            if stop_distance is None
            else require_positive(stop_distance, "stop_distance")
        )
        tp_dist = (
            abs(pos.bracket.target_price - pos.entry_price)
            if target_distance is None
            else require_positive(target_distance, "target_distance")
        )
        sl_dist = max(sl_dist, max(fill * 0.002, 0.25))
        tp_dist = max(tp_dist, max(fill * 0.004, 0.5))
        next_side: Literal["long", "short"] = "short" if pos.side == "long" else "long"
        qty = pos.qty
        pv = pos.point_value
        self.close_open_position(bar_idx=bar_idx, exit_time=timestamp, exit_price=fill)
        self._evaluate_risk_limits(mark_price=fill, timestamp=timestamp, bar_idx=bar_idx)
        if self.lockout_active:
            return self.snapshot()
        next_sl = fill - sl_dist if next_side == "long" else fill + sl_dist
        next_tp = fill + tp_dist if next_side == "long" else fill - tp_dist
        return self.place_manual_order(
            side=next_side,
            bar_idx=bar_idx,
            entry_time=timestamp,
            entry_price=fill,
            stop_price=round(next_sl, 4),
            target_price=round(next_tp, 4),
            qty=qty,
            point_value=pv,
        )

    @staticmethod
    def _entry_touched(order: Mapping[str, Any], high: float, low: float) -> bool:
        """Check whether the bar range reaches the pending entry price.

        Args:
            order: Validated model order to submit to the paper service.
            high: Highest price in the current bar.
            low: Lowest price in the current bar.

        Returns:
            Whether the bar reaches the pending entry.
        """
        trigger = float(order["trigger_price"])
        if order["order_type"] == "limit":
            return low <= trigger if order["side"] == "long" else high >= trigger
        return high >= trigger if order["side"] == "long" else low <= trigger

    def _fill_pending(
        self, *, opening: float, high: float, low: float, timestamp: int, idx: int
    ) -> bool | None:
        """Fill eligible pending orders using the current bar range.

        Args:
            opening: Opening price of the current bar.
            high: Highest price in the current bar.
            low: Lowest price in the current bar.
            timestamp: Timestamp of the observation or event.
            idx: Index of the selected closed chart bar.

        Returns:
            Whether a pending order filled, when applicable.
        """
        if self.open_position is not None or self.lockout_active or self._is_timed_lockout_active():
            return None
        for order in list(self.pending_orders):
            if not self._entry_touched(order, high, low):
                continue
            trigger = float(order["trigger_price"])
            at_open = self._entry_touched(order, opening, opening)
            fill = opening if at_open else trigger
            try:
                self._place_manual_order(
                    side=order["side"],
                    bar_idx=idx,
                    entry_time=timestamp,
                    entry_price=fill,
                    stop_price=float(order["stop_price"]),
                    target_price=float(order["target_price"]),
                    qty=float(order["qty"]),
                    point_value=order.get("point_value"),
                    _resting_trigger=trigger,
                )
            except (InvariantViolationError, ValueError) as exc:
                self.pending_orders.remove(order)
                self.order_rejections.append(
                    {
                        "order_id": order["order_id"],
                        "time": timestamp,
                        "fill_price": fill,
                        "reason": str(exc),
                    }
                )
                continue
            if self.open_position is None:
                raise InvariantViolationError("pending order failed to open")
            self.open_position.entry_price = fill
            self.open_position.bracket.entry_price = fill
            self.last_price = fill
            self.trailing_distance = float(order.get("trailing_distance", 0.0))
            self.pending_orders.remove(order)
            pos = self.open_position
            stop, target = pos.bracket.stop_price, pos.bracket.target_price
            # Crossed protection is executed first by the bar/tick OCO handler.
            # Otherwise flatten at the actual fill if its risk exceeds the limit.
            if self.risk_ledger is not None and min(stop, target) < fill < max(stop, target):
                direction = 1 if pos.side == "long" else -1
                risk = max(0.0, (fill - stop) * direction) * pos.qty * pos.point_value
                risk += self._effective_cost_usd(pos.qty, pos.point_value)
                if not self.risk_ledger.permits_stop_risk(risk):
                    self._record_close(
                        price=fill, timestamp=timestamp, bar_idx=idx, reason="risk_at_fill"
                    )
                    self._evaluate_risk_limits(mark_price=fill, timestamp=timestamp, bar_idx=idx)
            return at_open
        return None

    def _update_trailing_stop(self, mark: float) -> None:
        """Move the trailing stop in the favorable direction only.

        Args:
            mark: Current executable mark for the trailing stop.
        """
        pos = self.open_position
        if pos is None or self.trailing_distance <= 0.0:
            return
        if pos.side == "long":
            pos.bracket.stop_price = max(
                pos.bracket.stop_price, round(mark - self.trailing_distance, 4)
            )
        else:
            pos.bracket.stop_price = min(
                pos.bracket.stop_price, round(mark + self.trailing_distance, 4)
            )

    def on_live_tick(
        self, *, price: float, timestamp: int, bar_idx: int | None = None
    ) -> dict[str, Any]:
        """Process one executable tick, checking risk and existing protection before trailing.

        Args:
            price: Executable paper price used for marking or closing.
            timestamp: Timestamp of the observation or event.
            bar_idx: Index of the current executable bar.

        Returns:
            Updated paper session status after the tick.
        """
        require(
            self.risk_ledger is None, "configured paper execution requires verified server bars"
        )
        tick = require_finite(price, "price")
        idx = self.cursor_idx if bar_idx is None else max(0, int(bar_idx))
        if self.risk_ledger is not None:
            self.risk_ledger.advance(timestamp, None, open_position=self.open_position is not None)
        self._fill_pending(opening=tick, high=tick, low=tick, timestamp=timestamp, idx=idx)
        self.last_price = tick
        self._evaluate_risk_limits(mark_price=tick, timestamp=timestamp, bar_idx=idx)
        pos = self.open_position
        if pos is not None:
            hit = _check_oco_hit(pos, {"open": tick, "high": tick, "low": tick, "close": tick})
            if hit is not None:
                reason, fill = hit
                self._record_close(price=fill, timestamp=timestamp, bar_idx=idx, reason=reason)
                self._evaluate_risk_limits(mark_price=tick, timestamp=timestamp, bar_idx=idx)
            else:
                self._update_trailing_stop(tick)
        return self.snapshot()

    @staticmethod
    def _replay_bar(bar: Mapping[str, Any]) -> tuple[int, float, float, float, float]:
        """Validate and normalize the timestamp and OHLC values of a replay bar.

        Args:
            bar: Current chart bar or normalized OHLC record.

        Returns:
            Timestamp, open, high, low, and close of the bar.
        """
        stamp = int(bar["time"])
        opening, high, low, close = (
            require_finite(float(bar[key]), key) for key in ("open", "high", "low", "close")
        )
        require(low <= min(opening, close) <= max(opening, close) <= high, "invalid OHLC range")
        return stamp, opening, high, low, close

    def _intrabar_risk_price(self, pos: _OpenPosition, high: float, low: float) -> float | None:
        """Find the price at which the position would breach a hard risk floor.

        Args:
            pos: Open paper position being evaluated.
            high: Highest price in the current bar.
            low: Lowest price in the current bar.

        Returns:
            Risk breach price, or None when no floor is reached.
        """
        if not self.enforce_risk_limits or self.breach_type:
            return None
        floors = []
        if self.risk_ledger is not None:
            daily_floor, maximum_floor = self.risk_ledger.floors()
            floors.append(maximum_floor)
            if self.risk_ledger.account.daily_pnl_basis != "legacy_gross_closed_losses":
                floors.append(daily_floor)
            trailing = float(self.risk_ledger.guardrails.trailing_dd_limit)
            trailing_floor = self.risk_ledger.account.peak_equity - trailing * self.initial_equity
            if trailing > 0:
                floors.append(trailing_floor)
        else:
            if self.daily_loss_limit_usd > 0:
                floors.append(self.initial_equity - self.daily_loss_limit_usd)
            if self.trailing_max_dd_usd > 0:
                floors.append(self.peak_equity - self.trailing_max_dd_usd)
        if not floors:
            return None
        exposure = pos.qty * pos.point_value
        direction = 1 if pos.side == "long" else -1
        price = pos.entry_price + (max(floors) - self.balance) / (direction * exposure)
        stop = pos.bracket.stop_price
        if self.risk_ledger is not None and not (trailing > 0 and trailing_floor == max(floors)):
            # Move to the first representable price below the strict equity floor.
            for _ in range(64):
                price = math.nextafter(price, -math.inf if direction == 1 else math.inf)
                if self.balance + (price - pos.entry_price) * direction * exposure < max(floors):
                    break
        if direction == 1 and low <= price and price >= stop:
            return price
        if direction == -1 and high >= price and price <= stop:
            return price
        return None

    def _process_bar_position(
        self, *, opening: float, high: float, low: float, stamp: int, idx: int, intrabar_entry: bool
    ) -> None:
        """Apply intrabar risk and bracket rules to the open position.

        Args:
            opening: Opening price of the current bar.
            high: Highest price in the current bar.
            low: Lowest price in the current bar.
            stamp: Close timestamp of the current bar.
            idx: Index of the selected closed chart bar.
            intrabar_entry: Whether the position was opened during this bar.
        """
        pos = self.open_position
        if pos is None:
            return
        first_price = pos.entry_price if intrabar_entry else opening
        hit = _check_oco_hit(
            pos,
            {"open": first_price, "high": first_price, "low": first_price, "close": first_price},
        )
        if hit is None:
            risk_price = self._intrabar_risk_price(pos, high, low)
            if risk_price is not None:
                self._evaluate_risk_limits(
                    mark_price=risk_price, timestamp=stamp, bar_idx=idx, record_equity=False
                )
                if self.open_position is None:
                    return
            if intrabar_entry:
                stop = pos.bracket.stop_price
                stop_hit = low <= stop if pos.side == "long" else high >= stop
                hit = ("stop", stop) if stop_hit else None
                if stop_hit:
                    pos.bracket.trigger_stop()
            else:
                hit = _check_oco_hit(
                    pos, {"open": opening, "high": high, "low": low, "close": opening}
                )
        if hit is not None:
            reason, fill = hit
            self._record_close(
                price=fill, timestamp=stamp, bar_idx=idx, reason=reason, record_equity=False
            )
            self._evaluate_risk_limits(
                mark_price=fill, timestamp=stamp, bar_idx=idx, record_equity=False
            )

    def _step_bar(
        self, bar: tuple[int, float, float, float, float], idx: int, session_id: Any = None
    ) -> None:
        """Advance the paper ledger through one closed bar.

        Args:
            bar: Current chart bar or normalized OHLC record.
            idx: Index of the selected closed chart bar.
            session_id: Session identity used by the risk ledger.
        """
        stamp, opening, high, low, close = bar
        if self.risk_ledger is not None:
            self.risk_ledger.advance(
                stamp, session_id, open_position=self.open_position is not None
            )
        self._evaluate_risk_limits(
            mark_price=opening, timestamp=stamp, bar_idx=idx, record_equity=False
        )
        entry_at_open = self._fill_pending(
            opening=opening, high=high, low=low, timestamp=stamp, idx=idx
        )
        self._process_bar_position(
            opening=opening,
            high=high,
            low=low,
            stamp=stamp,
            idx=idx,
            intrabar_entry=entry_at_open is False,
        )
        if entry_at_open is None:
            self._update_trailing_stop(close)
        self.last_price = close
        self._evaluate_risk_limits(
            mark_price=close, timestamp=stamp, bar_idx=idx, record_equity=False
        )
        mtm = self.balance + (
            _unrealized_pnl(self.open_position, close) if self.open_position is not None else 0.0
        )
        self.equity_curve.append(round(mtm, 2))
        self.cursor_idx = idx
        self._last_replay_idx = idx
        self._last_replay_bar = bar

    def _capture_replay_snapshot(self, idx: int) -> None:
        """Save mutable state at a bar boundary without copying the entire ledger per bar.

        Args:
            idx: Index of the selected closed chart bar.
        """
        excluded = {"_replay_snapshots", "_replay_branches", "trades", "equity_curve"}
        self._replay_snapshots[idx] = {
            "state": deepcopy(
                {key: value for key, value in vars(self).items() if key not in excluded}
            ),
            "trades": len(self.trades),
            "equity": len(self.equity_curve),
        }

    def anchor_replay(self, candles: Sequence[Mapping[str, Any]], idx: int) -> None:
        """Start a chart generation at its visible bar without replaying unseen history.

        Args:
            candles: Ordered chart candles available to paper replay.
            idx: Index of the selected closed chart bar.
        """
        require(0 <= idx < len(candles), "invalid replay anchor")
        bar = self._replay_bar(candles[idx])
        if self.risk_ledger is not None and self._last_replay_bar is not None:
            require(
                bar[0] >= self._last_replay_bar[0],
                "configured account cannot rewind its risk ledger",
            )
            if self.open_position or self.pending_orders:
                require(
                    bar == self._last_replay_bar,
                    "cannot skip market events with configured exposure",
                )
        self._last_replay_idx = self.cursor_idx = idx
        self._last_replay_bar = bar
        self._replay_snapshots.clear()
        self._capture_replay_snapshot(idx)

    def bind_feed(self, identity: dict[str, str] | None) -> None:
        """Record changes to the server-owned market source used by the paper ledger.

        Args:
            identity: Content identity or revision identifying the requested artifact.
        """
        if self.risk_ledger is not None and (self.open_position or self.pending_orders):
            require(self.feed_identity == identity, "cannot change feed with configured exposure")
        if self.risk_ledger is not None and self.feed_identity != identity:
            self.risk_ledger.events.append(
                {
                    "type": "feed",
                    "identity": identity,
                    "time": self._last_replay_bar[0] if self._last_replay_bar else None,
                }
            )
        self.feed_identity = identity

    def advance_verified_feed(
        self, candles: Sequence[Mapping[str, Any]], identity: dict[str, str], on_step: Any = None
    ) -> None:
        """Consume every new server bar after a matching anchor on the same source.

        Args:
            candles: Ordered chart candles available to paper replay.
            identity: Content identity or revision identifying the requested artifact.
            on_step: Callback invoked after each verified replay step.
        """
        require(
            self.feed_identity is not None and self._last_replay_bar is not None,
            "configured feed anchor is required",
        )
        feed_identity = require_present(self.feed_identity, "configured feed anchor is required")
        replay_bar = require_present(self._last_replay_bar, "configured feed anchor is required")
        ledger = self.risk_ledger
        require(
            all(
                feed_identity.get(k) == identity.get(k)
                for k in ("actual_source", "symbol", "timeframe", "location")
            ),
            "cannot change feed with configured exposure",
        )
        matches = [i for i, bar in enumerate(candles) if int(bar["time"]) == replay_bar[0]]
        require(
            len(matches) == 1 and self._replay_bar(candles[matches[0]]) == replay_bar,
            "new feed does not contain the verified previous bar",
        )
        # Validate the entire continuation before changing any ledger state.
        previous_time = replay_bar[0]
        for idx in range(matches[0] + 1, len(candles)):
            bar = self._replay_bar(candles[idx])
            require(bar[0] > previous_time, "replay timestamps must increase")
            if identity.get("actual_source") == "binance":
                previous_close = candles[idx - 1].get("close_time")
                require(
                    previous_close is not None and int(previous_close) == bar[0],
                    "market feed has a gap after the verified bar",
                )
            previous_time = bar[0]
        self.anchor_replay(candles, matches[0])
        for idx in range(matches[0] + 1, len(candles)):
            previous = self.open_position.trade_id if self.open_position else None
            self.step_to(candles, idx)
            if on_step is not None:
                on_step(previous, idx)
        if ledger is not None and self.feed_identity != identity:
            ledger.events.append(
                {
                    "type": "feed",
                    "identity": identity,
                    "time": require_present(
                        self._last_replay_bar, "configured feed anchor is required"
                    )[0],
                }
            )
        self.feed_identity = identity

    def _fork_replay(self, target: int) -> None:
        """Preserve the old branch and restore the selected closed-bar snapshot.

        Args:
            target: Target path, replay index, or take-profit price as applicable.
        """
        require(target in self._replay_snapshots, "replay snapshot unavailable")
        self._replay_branches.append(
            {
                "cursor_idx": self._last_replay_idx,
                "trades": deepcopy(self.trades),
                "equity_curve": list(self.equity_curve),
                "state": deepcopy(
                    {
                        key: value
                        for key, value in vars(self).items()
                        if key
                        not in {"_replay_snapshots", "_replay_branches", "trades", "equity_curve"}
                    }
                ),
            }
        )
        saved = self._replay_snapshots[target]
        self.__dict__.update(deepcopy(saved["state"]))
        del self.trades[saved["trades"] :]
        del self.equity_curve[saved["equity"] :]
        for idx in list(self._replay_snapshots):
            if idx > target:
                del self._replay_snapshots[idx]

    def step_to(self, candles: Sequence[Mapping[str, Any]], target_idx: int) -> dict[str, Any]:
        """Advance through closed bars once, or fork from a saved closed-bar snapshot.

        OHLC bars use stop-first ordering when both exits touch. An intrabar entry
        can stop out immediately, while its target waits for the next bar because
        the high or low may have occurred before entry. Trailing changes apply
        after the close of a fully held bar.

        Args:
            candles: Ordered closed candles for replay.
            target_idx: Index of the requested closed bar.

        Returns:
            Paper session state at the requested bar.
        """
        require(bool(candles), "candles must be non-empty")
        bounded = max(0, min(int(target_idx), len(candles) - 1))
        if self._last_replay_bar is not None:
            require(
                self._last_replay_idx < len(candles)
                and self._replay_bar(candles[self._last_replay_idx]) == self._last_replay_bar,
                "replay source changed; reset or use a separate session",
            )
        if not self._replay_snapshots:
            self._capture_replay_snapshot(-1)
        if bounded < self._last_replay_idx:
            require(self.risk_ledger is None, "configured account cannot rewind its risk ledger")
            if bounded not in self._replay_snapshots:
                require(
                    not self.trades
                    and self.open_position is None
                    and not self.pending_orders
                    and len(self.equity_curve) == 1,
                    "cannot seek before the account's replay anchor",
                )
                self.anchor_replay(candles, bounded)
                return self.snapshot()
            for idx, saved in self._replay_snapshots.items():
                if 0 <= idx <= bounded:
                    require(
                        self._replay_bar(candles[idx]) == saved["state"]["_last_replay_bar"],
                        "replay source changed; reset or use a separate session",
                    )
            self._fork_replay(bounded)
        for idx in range(self._last_replay_idx + 1, bounded + 1):
            bar = self._replay_bar(candles[idx])
            if self._last_replay_bar is not None:
                require(bar[0] > self._last_replay_bar[0], "replay timestamps must increase")
            self._step_bar(bar, idx, candles[idx].get("session_id"))
            self._capture_replay_snapshot(idx)
        return self.snapshot()

    def close_open_position(
        self, *, bar_idx: int, exit_time: int, exit_price: float
    ) -> dict[str, Any]:
        """Manually flatten the active position at ``exit_price`` with configured costs.

        Args:
            bar_idx: Candle index of the close.
            exit_time: Exit UTC epoch timestamp.
            exit_price: Fill price for closing the position.

        Returns:
            Updated session snapshot.
        """
        if self.open_position is None:
            raise InvariantViolationError("no open position to close")
        fill = require_finite(exit_price, "exit_price")
        self._record_close(price=fill, timestamp=exit_time, bar_idx=bar_idx, reason="manual_close")
        self.last_price = fill
        self._evaluate_risk_limits(mark_price=fill, timestamp=exit_time, bar_idx=bar_idx)
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the interactive paper session.

        Returns:
            Dictionary with cursor index, open position, closed trades, equity curve,
            drawdown curve, TopstepX demo account metrics, and valuation metrics.
        """
        pos_dict: dict[str, Any] | None = None
        unrealized = 0.0
        if self.open_position is not None:
            pos_dict = {
                "trade_id": self.open_position.trade_id,
                "mode": self.open_position.mode,
                "side": self.open_position.side,
                "entry_idx": self.open_position.entry_idx,
                "entry_time": self.open_position.entry_time,
                "entry_price": self.open_position.entry_price,
                "stop_price": self.open_position.bracket.stop_price,
                "target_price": self.open_position.bracket.target_price,
                "qty": self.open_position.qty,
                "point_value": self.open_position.point_value,
            }
            if self.last_price > 0.0:
                unrealized = _unrealized_pnl(self.open_position, self.last_price)
        equity = self.balance + unrealized
        peak = max(self.peak_equity, equity)
        drawdown_usd = max(0.0, peak - equity)
        daily_pnl = equity - self.initial_equity
        dll_remaining = max(0.0, self.daily_loss_limit_usd + min(0.0, daily_pnl))
        mll_remaining = max(0.0, self.trailing_max_dd_usd - drawdown_usd)
        if self.risk_ledger is not None:
            daily_floor, maximum_floor = self.risk_ledger.floors()
            dll_remaining = max(0.0, equity - daily_floor)
            mll_remaining = max(0.0, equity - maximum_floor)
            if self.risk_ledger.account.daily_pnl_basis == "legacy_gross_closed_losses":
                dll_remaining = max(
                    0.0, self.daily_loss_limit_usd - self.risk_ledger.account.daily_loss
                )
        target_progress_pct = (
            round(max(0.0, min(100.0, (daily_pnl / self.profit_target_usd) * 100.0)), 1)
            if self.profit_target_usd > 0.0
            else 0.0
        )
        return {
            "cursor_idx": self.cursor_idx,
            "replay_fork_count": len(self._replay_branches),
            "balance": round(self.balance, 2),
            "open_position": pos_dict,
            "pending_orders": list(self.pending_orders),
            "order_rejections": list(self.order_rejections),
            "cost_model": {
                "commission_per_unit": self.commission_per_unit,
                "spread_points": self.spread_points,
                "slippage_points": self.slippage_points,
            },
            "account": {
                "account_id": self.account_id,
                "account_name": self.account_name,
                "account_preset": self.account_preset,
                "initial_equity": round(self.initial_equity, 2),
                "balance": round(self.balance, 2),
                "equity": round(equity, 2),
                "realized_pnl_usd": round(self.realized_pnl_usd, 2),
                "unrealized_pnl_usd": round(unrealized, 2),
                "peak_equity": round(peak, 2),
                "drawdown_usd": round(drawdown_usd, 2),
                "daily_loss_limit_usd": round(self.daily_loss_limit_usd, 2),
                "trailing_max_dd_usd": round(self.trailing_max_dd_usd, 2),
                "profit_target_usd": round(self.profit_target_usd, 2),
                "dll_remaining_usd": round(dll_remaining, 2),
                "mll_remaining_usd": round(mll_remaining, 2),
                "target_progress_pct": target_progress_pct,
                "lockout_active": self.lockout_active or self._is_timed_lockout_active(),
                "lockout_reason": self.lockout_reason,
                "lock_on_profit_target": self.lock_on_profit_target,
                "breach_type": self.breach_type,
                "max_position_size": self.max_position_size,
                "blocked_symbols": list(self.blocked_symbols),
                "dll_action": self.dll_action,
                "allowed_hours_utc": self.allowed_hours_utc,
                "timed_lockout_until_utc": self.timed_lockout_until_utc,
                "last_price": round(self.last_price, 4),
                "risk_policy": None if self.risk_ledger is None else self.risk_ledger.policy.mode,
                "paper_point_value": self.risk_ledger.point_value
                if self.risk_ledger is not None
                else paper_instrument_terms(
                    (self.feed_identity or {}).get("actual_source", ""),
                    (self.feed_identity or {}).get("symbol", ""),
                    0.01,
                ).point_value,
                "instrument_symbol": self.instrument_symbol,
                "breach_latches": None
                if self.risk_ledger is None
                else dict(self.risk_ledger.breaches),
                "risk_events": [] if self.risk_ledger is None else list(self.risk_ledger.events),
                "payout_total_usd": 0
                if self.risk_ledger is None
                else sum(
                    float(event["payout"])
                    for event in self.risk_ledger.events
                    if event["type"] == "payout_reset"
                ),
            },
            "trades": [asdict(t) for t in self.trades],
            "equity_curve": list(self.equity_curve),
            "drawdown_curve": _drawdown_curve(self.initial_equity, self.equity_curve),
            "valuation": compute_valuation_metrics(
                self.initial_equity, self.equity_curve, self.trades
            ),
        }


class StudioAccountRegistry:
    """In-memory multi-account switcher holding isolated TopstepX demo sessions."""

    def __init__(self) -> None:
        """Seed default $50K Combine, $100K Combine (active), and $150K Express accounts."""
        self._accounts: dict[str, StudioPaperSession] = {}
        self.active_account_id: str = "acc_100k"
        for acc_id, preset in (
            ("acc_50k", "50k_combine"),
            ("acc_100k", "100k_combine"),
            ("acc_150k", "150k_express"),
        ):
            sess = StudioPaperSession()
            sess.account_id = acc_id
            sess.configure_account(account_preset=preset, reset_session=True)
            self._accounts[acc_id] = sess

    def active_session(self) -> StudioPaperSession:
        """Return the currently active :class:`StudioPaperSession`.

        Returns:
            Active demo trading session.
        """
        return self._accounts[self.active_account_id]

    def sessions(self) -> tuple[StudioPaperSession, ...]:
        """Return the isolated paper sessions for control-plane operations.

        Returns:
            Isolated paper sessions available to control operations.
        """
        return tuple(self._accounts.values())

    def transaction_snapshot(self) -> Any:
        """Capture runtime state while retaining the original session objects.

        Returns:
            Captured mutable session and registry state.
        """

        def capture(session: StudioPaperSession) -> dict[str, Any]:
            """Copy mutable session state while retaining replay history references.

            Args:
                session: Paper session whose mutations are controlled.

            Returns:
                Copy of session state for transaction rollback.
            """
            values = deepcopy(
                {
                    key: value
                    for key, value in vars(session).items()
                    if key not in {"_replay_snapshots", "_replay_branches"}
                }
            )
            values["_replay_snapshots"] = dict(session._replay_snapshots)
            values["_replay_branches"] = list(session._replay_branches)
            return values

        return (
            self.active_account_id,
            {key: (session, capture(session)) for key, session in self._accounts.items()},
        )

    def restore_transaction(self, saved: Any) -> None:
        """Roll back mutations without invalidating configured-store references.

        Args:
            saved: Previously captured transaction state.
        """
        self.active_account_id, accounts = saved
        self._accounts = {}
        for key, (session, values) in accounts.items():
            vars(session).clear()
            vars(session).update(values)
            self._accounts[key] = session

    def demo_state(self) -> dict[str, Any]:
        """Serialize demo principals for the same transaction as the copy ledger.

        Returns:
            Serializable state of the demo principals.
        """
        accounts = {}
        for key, session in self._accounts.items():
            if session.risk_ledger is not None:
                continue
            values = {
                name: value
                for name, value in vars(session).items()
                if name
                not in {
                    "risk_ledger",
                    "open_position",
                    "trades",
                    "_replay_snapshots",
                    "_replay_branches",
                }
            }
            accounts[key] = {
                "values": values,
                "position": asdict(session.open_position) if session.open_position else None,
                "trades": [asdict(trade) for trade in session.trades],
            }
        return cast(
            dict[str, Any],
            json.loads(
                json.dumps(
                    {
                        "schema": "paper-demo-principals-v1",
                        "accounts": accounts,
                        "active_account_id": self.active_account_id,
                    },
                    allow_nan=False,
                )
            ),
        )

    def restore_demo_state(self, payload: dict[str, Any]) -> None:
        """Restore verified demo principals, preserving the configured account.

        Args:
            payload: Validated request or serialized state to process.
        """
        require(payload.get("schema") == "paper-demo-principals-v1", "unknown demo ledger schema")
        restored = {}
        for key, row in payload["accounts"].items():
            session = self._accounts.get(key) or StudioPaperSession()
            require(session.risk_ledger is None, "demo ledger cannot replace configured account")
            values = row["values"]
            require(values.get("account_id") == key, "demo account identity mismatch")
            allowed = set(vars(session)) - {
                "risk_ledger",
                "open_position",
                "trades",
                "_replay_snapshots",
                "_replay_branches",
            }
            require(set(values) == allowed, "invalid demo account fields")
            for name, value in values.items():
                setattr(
                    session, name, tuple(value) if name == "_last_replay_bar" and value else value
                )
            position = deepcopy(row["position"])
            if position:
                bracket = position.pop("bracket")
                entry, direction = float(position["entry_price"]), bracket["direction"]
                oco = OcoBracketState(entry, entry - direction, entry + direction, direction)
                for name, value in bracket.items():
                    setattr(oco, name, value)
                session.open_position = _OpenPosition(**position, bracket=oco)
            else:
                session.open_position = None
            session.trades = [TradeRecord(**trade) for trade in row["trades"]]
            session._replay_snapshots = {}
            session._replay_branches = []
            session._capture_replay_snapshot(session._last_replay_idx)
            restored[key] = session
        self._accounts = {
            **restored,
            **{
                key: session
                for key, session in self._accounts.items()
                if session.risk_ledger is not None
            },
        }
        active = payload.get("active_account_id", self.active_account_id)
        require(active in self._accounts, "unknown active paper account")
        self.active_account_id = active

    def session(self, account_id: str) -> StudioPaperSession:
        """Look up an existing account without changing the active selection.

        Args:
            account_id: Identifier of the account holding the position.

        Returns:
            Existing paper session for the requested account.
        """
        require(account_id in self._accounts, "unknown account_id")
        return self._accounts[account_id]

    def add_configured_policy(self, cfg: Any) -> None:
        """Add the canonical training policy as an isolated, read-only-limit paper account.

        Args:
            cfg: Resolved configuration used by the caller.
        """
        require("configured_policy" not in self._accounts, "configured account already exists")
        session = StudioPaperSession(risk_config=cfg)
        session.account_id = "configured_policy"
        session.account_name = "Configured training policy"
        session.account_preset = "configured"
        ledger = require_present(session.risk_ledger, "configured risk ledger is required")
        session.daily_loss_limit_usd = ledger.guardrails.daily_limit_for(ledger.account)
        session.trailing_max_dd_usd = ledger.guardrails.max_loss_limit_for(ledger.account)
        session.profit_target_usd = (
            ledger.policy.profit_target_balance if ledger.policy.repeated_payout else 0.0
        )
        self._accounts[session.account_id] = session
        self.active_account_id = session.account_id

    def list_accounts(self) -> dict[str, Any]:
        """Serialize all registered demo accounts and the active selection.

        Returns:
            Dictionary with ``active_account_id`` and summary ``accounts`` list.
        """
        rows: list[dict[str, Any]] = []
        for acc_id, sess in self._accounts.items():
            snap = sess.snapshot()
            acc = snap["account"]
            rows.append(
                {
                    "account_id": acc_id,
                    "account_name": acc["account_name"],
                    "account_preset": acc["account_preset"],
                    "initial_equity": acc["initial_equity"],
                    "balance": acc["balance"],
                    "equity": acc["equity"],
                    "realized_pnl_usd": acc["realized_pnl_usd"],
                    "daily_loss_limit_usd": acc["daily_loss_limit_usd"],
                    "trailing_max_dd_usd": acc["trailing_max_dd_usd"],
                    "profit_target_usd": acc["profit_target_usd"],
                    "lockout_active": acc["lockout_active"],
                    "breach_type": acc["breach_type"],
                    "trade_count": len(sess.trades),
                    "active": acc_id == self.active_account_id,
                }
            )
        return {"active_account_id": self.active_account_id, "accounts": rows}

    def create_account(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Create and register a new isolated demo/combine account.

        Args:
            payload: Mapping with ``account_name``, ``account_preset``, and optional limits.

        Returns:
            Dictionary with created ``account`` summary and updated ``accounts`` listing.
        """
        acc_id = f"acc_{uuid.uuid4().hex[:8]}"
        preset = str(payload.get("account_preset", "50k_combine")).strip().lower()
        name = str(payload.get("account_name", "")).strip() or f"Demo {preset}"
        init_eq_raw = payload.get("initial_equity")
        dll_raw = payload.get("daily_loss_limit_usd")
        mll_raw = payload.get("trailing_max_dd_usd")
        tgt_raw = payload.get("profit_target_usd")
        sess = StudioPaperSession()
        sess.account_id = acc_id
        sess.configure_account(
            account_name=name,
            account_preset=preset,
            initial_equity=None if init_eq_raw is None else float(init_eq_raw),
            daily_loss_limit_usd=None if dll_raw is None else float(dll_raw),
            trailing_max_dd_usd=None if mll_raw is None else float(mll_raw),
            profit_target_usd=None if tgt_raw is None else float(tgt_raw),
            reset_session=True,
        )
        self._accounts[acc_id] = sess
        listed = self.list_accounts()
        created_row = next(r for r in listed["accounts"] if r["account_id"] == acc_id)
        return {"account": created_row, "accounts": listed}

    def switch_account(self, account_id: str) -> dict[str, Any]:
        """Switch the active demo account by ``account_id``.

        Args:
            account_id: Target registered account identifier.

        Returns:
            Dictionary with active ``snapshot`` and updated ``accounts`` listing.
        """
        clean_id = account_id.strip()
        require(clean_id in self._accounts, "unknown account_id", context={"account_id": clean_id})
        self.active_account_id = clean_id
        return {
            "snapshot": self._accounts[clean_id].snapshot(),
            "accounts": self.list_accounts(),
        }

    def delete_account(self, account_id: str) -> dict[str, Any]:
        """Delete a demo account; refuses removing the last remaining account.

        Args:
            account_id: Registered account identifier to remove.

        Returns:
            Updated ``accounts`` listing.
        """
        clean_id = account_id.strip()
        require(clean_id in self._accounts, "unknown account_id", context={"account_id": clean_id})
        require(
            self._accounts[clean_id].risk_ledger is None, "configured account cannot be deleted"
        )
        require(len(self._accounts) > 1, "cannot delete the last remaining account")
        del self._accounts[clean_id]
        if self.active_account_id == clean_id:
            self.active_account_id = next(iter(self._accounts))
        return self.list_accounts()

    def update_account(self, account_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Update an existing demo account's name, preset, equity, or risk limits.

        Args:
            account_id: Registered account identifier to update.
            payload: Fields to modify (``account_name``, ``account_preset``,
                ``initial_equity``, ``daily_loss_limit_usd``, ``trailing_max_dd_usd``,
                ``profit_target_usd``, ``lock_on_profit_target``, ``max_position_size``,
                ``reset_session``).

        Returns:
            Dictionary with updated ``account`` summary, ``snapshot``, and ``accounts``.
        """
        clean_id = account_id.strip()
        require(clean_id in self._accounts, "unknown account_id", context={"account_id": clean_id})
        sess = self._accounts[clean_id]
        init_eq_raw = payload.get("initial_equity")
        dll_raw = payload.get("daily_loss_limit_usd")
        mll_raw = payload.get("trailing_max_dd_usd")
        tgt_raw = payload.get("profit_target_usd")
        lock_tgt_raw = payload.get("lock_on_profit_target")
        max_pos_raw = payload.get("max_position_size")
        sess.configure_account(
            account_name=payload.get("account_name"),
            account_preset=payload.get("account_preset"),
            initial_equity=None if init_eq_raw is None else float(init_eq_raw),
            daily_loss_limit_usd=None if dll_raw is None else float(dll_raw),
            trailing_max_dd_usd=None if mll_raw is None else float(mll_raw),
            profit_target_usd=None if tgt_raw is None else float(tgt_raw),
            lock_on_profit_target=None if lock_tgt_raw is None else bool(lock_tgt_raw),
            reset_session=bool(payload.get("reset_session", False)),
        )
        if max_pos_raw is not None:
            sess.configure_risk_rules(max_position_size=float(max_pos_raw))
        listed = self.list_accounts()
        updated_row = next(r for r in listed["accounts"] if r["account_id"] == clean_id)
        return {"account": updated_row, "snapshot": sess.snapshot(), "accounts": listed}
