"""Composer-style no-code strategy builder with TopstepX daily/trailing risk rules and DOM ladder."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from artifacts.invariants import InvariantViolationError, require, require_positive
from trading.orders.execution_algos import OcoBracketState

from .indicators import compute_indicator_bundle
from .replay import (
    TradeRecord,
    _check_oco_hit,
    _close_position,
    _drawdown_curve,
    _OpenPosition,
    _unrealized_pnl,
    compute_valuation_metrics,
)

_ALLOWED_OPS = frozenset({">", "<", ">=", "<=", "crosses_above", "crosses_below"})


@dataclass(frozen=True, slots=True)
class RuleCondition:
    """One visual comparison rule evaluated strictly causally at bar ``i``."""

    left: str
    op: str
    right: str | float

    def __post_init__(self) -> None:
        """Validate rule operands and comparison operator."""
        require(bool(self.left.strip()), "rule left operand must be non-empty")
        require(self.op in _ALLOWED_OPS, "unsupported rule operator", context={"op": self.op})


@dataclass(frozen=True, slots=True)
class NoCodeStrategySpec:
    """Complete user-defined no-code strategy and TopstepX-style account risk spec."""

    name: str
    long_rules: tuple[RuleCondition, ...]
    short_rules: tuple[RuleCondition, ...]
    combine: Literal["and", "or"] = "and"
    initial_equity: float = 100_000.0
    risk_per_trade_pct: float = 0.01
    stop_atr_mult: float = 1.5
    rr_ratio: float = 2.0
    daily_loss_limit_usd: float = 2_000.0
    trailing_max_dd_usd: float = 3_000.0
    point_value: float = 1.0
    exit_long_rules: tuple[RuleCondition, ...] = ()
    exit_short_rules: tuple[RuleCondition, ...] = ()
    session_filter: Literal["all", "london", "ny", "rth"] = "all"
    trailing_stop_atr: float = 0.0
    breakeven_r: float = 0.0
    commission_per_unit: float = 0.0
    slippage_points: float = 0.0

    def __post_init__(self) -> None:
        """Validate numeric ranges and combine mode."""
        require(self.combine in ("and", "or"), "combine must be 'and' or 'or'")
        require_positive(self.initial_equity, "initial_equity")
        require_positive(self.risk_per_trade_pct, "risk_per_trade_pct")
        require(self.risk_per_trade_pct <= 0.2, "risk_per_trade_pct must be <= 0.2")
        require_positive(self.stop_atr_mult, "stop_atr_mult")
        require_positive(self.rr_ratio, "rr_ratio")
        require(self.daily_loss_limit_usd >= 0.0, "daily_loss_limit_usd must be non-negative")
        require(self.trailing_max_dd_usd >= 0.0, "trailing_max_dd_usd must be non-negative")
        require_positive(self.point_value, "point_value")
        require(
            self.session_filter in ("all", "london", "ny", "rth"),
            "unsupported session_filter",
            context={"session_filter": self.session_filter},
        )
        require(self.trailing_stop_atr >= 0.0, "trailing_stop_atr must be non-negative")
        require(self.breakeven_r >= 0.0, "breakeven_r must be non-negative")
        require(
            self.commission_per_unit >= 0 and self.slippage_points >= 0,
            "execution costs must be non-negative",
        )


def _in_session(unix_ts: int, session_filter: str) -> bool:
    """Check whether a UTC bar timestamp falls inside the selected trading session.

    Args:
        unix_ts: Bar timestamp in Unix seconds.
        session_filter: One of ``all``, ``london``, ``ny``, or ``rth``.

    Returns:
        ``True`` if new entries are permitted at ``unix_ts``.
    """
    if session_filter == "all":
        return True
    hour = datetime.fromtimestamp(unix_ts, tz=UTC).hour
    if session_filter == "london":
        return 7 <= hour < 16
    if session_filter == "ny":
        return 13 <= hour < 21
    return 14 <= hour < 21


def _operand_value(
    operand: str | float,
    idx: int,
    indicators: Mapping[str, Sequence[float]],
) -> float:
    """Resolve either an indicator series reference or a numeric literal at ``idx``.

    Args:
        operand: Series key (e.g. ``ema_fast``) or numeric constant.
        idx: Bar index.
        indicators: Precomputed causal indicator dictionary.

    Returns:
        Resolved float value.
    """
    if isinstance(operand, int | float):
        return float(operand)
    key = operand.strip()
    try:
        return float(key)
    except ValueError:
        pass
    series = indicators.get(key)
    if series is None:
        raise InvariantViolationError(f"unknown indicator operand (operand={key!r})")
    return float(series[idx])


def _eval_rule(
    rule: RuleCondition,
    idx: int,
    indicators: Mapping[str, Sequence[float]],
) -> bool:
    """Evaluate one comparison or crossover rule causally at bar ``idx``.

    Args:
        rule: Condition to evaluate.
        idx: Current candle index.
        indicators: Precomputed causal indicator dictionary.

    Returns:
        ``True`` if the rule triggers at ``idx``.
    """
    left_now = _operand_value(rule.left, idx, indicators)
    right_now = _operand_value(rule.right, idx, indicators)
    if rule.op == ">":
        return left_now > right_now
    if rule.op == "<":
        return left_now < right_now
    if rule.op == ">=":
        return left_now >= right_now
    if rule.op == "<=":
        return left_now <= right_now
    if idx == 0:
        return False
    left_prev = _operand_value(rule.left, idx - 1, indicators)
    right_prev = _operand_value(rule.right, idx - 1, indicators)
    if rule.op == "crosses_above":
        return left_prev <= right_prev and left_now > right_now
    return left_prev >= right_prev and left_now < right_now


def _combine_rules(
    rules: Sequence[RuleCondition],
    combine: Literal["and", "or"],
    idx: int,
    indicators: Mapping[str, Sequence[float]],
) -> bool:
    """Combine a list of conditions with logical AND or OR.

    Args:
        rules: Sequence of rule conditions.
        combine: ``"and"`` or ``"or"``.
        idx: Current bar index.
        indicators: Precomputed indicator dictionary.

    Returns:
        Combined boolean trigger signal.
    """
    if not rules:
        return False
    results = [_eval_rule(rule, idx, indicators) for rule in rules]
    return all(results) if combine == "and" else any(results)


def evaluate_custom_strategy(
    candles: Sequence[Mapping[str, Any]],
    spec: NoCodeStrategySpec,
    *,
    indicator_config: Mapping[str, Any] | None = None,
    extra_indicators: Mapping[str, Sequence[float]] | None = None,
    signal_mode: Literal["rule", "random_sanity"] = "rule",
    seed: int | None = None,
    entry_start_idx: int = 0,
) -> dict[str, Any]:
    """Backtest a user-defined no-code strategy with TopstepX-style risk lockouts.

    Args:
        candles: Chronologically ordered OHLCV bar dictionaries.
        spec: Validated :class:`NoCodeStrategySpec`.
        indicator_config: Optional indicator period overrides.
        extra_indicators: Optional custom model-indicator series from the Research Lab.
        signal_mode: Rule signals or a deterministic random sanity baseline.
        seed: Required seed for the random baseline.
        entry_start_idx: First eligible entry after a causal indicator warmup.

    Returns:
        Dictionary containing trades, chart markers, equity/drawdown curves,
        valuation metrics, TopstepX risk events, indicators, and SHA-256 digest.
    """
    require(len(candles) >= 5, "at least 5 candles are required for strategy backtest")
    require(
        signal_mode in {"rule", "random_sanity"} and (signal_mode == "rule" or type(seed) is int),
        "invalid baseline mode or seed",
    )
    require(
        type(entry_start_idx) is int and 0 <= entry_start_idx < len(candles), "invalid entry start"
    )
    indicators = compute_indicator_bundle(candles, config=indicator_config)
    if extra_indicators:
        for col, vals in extra_indicators.items():
            if len(vals) == len(candles):
                indicators[col] = [float(v) for v in vals]

    spec_digest = hashlib.sha256(
        json.dumps(
            {
                "spec": asdict(spec),
                "signal_mode": signal_mode,
                "seed": seed,
                "entry_start_idx": entry_start_idx,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    events: list[dict[str, Any]] = []
    balance = spec.initial_equity
    peak_equity = spec.initial_equity
    realized_daily_pnl = 0.0
    daily_locked = False
    trailing_locked = False
    risk_events: list[dict[str, Any]] = []
    equity_curve: list[float] = []
    trades: list[TradeRecord] = []
    markers: list[dict[str, Any]] = []
    open_pos: _OpenPosition | None = None
    next_id = 1

    for idx, bar in enumerate(candles):
        close = float(bar["close"])
        stamp = int(bar["time"])

        if open_pos is not None and idx > open_pos.entry_idx:
            custom_exit = False
            if open_pos.side == "long" and spec.exit_long_rules:
                custom_exit = _combine_rules(spec.exit_long_rules, "or", idx, indicators)
            elif open_pos.side == "short" and spec.exit_short_rules:
                custom_exit = _combine_rules(spec.exit_short_rules, "or", idx, indicators)

            hit = _check_oco_hit(open_pos, bar)
            if hit is not None or custom_exit:
                reason, exit_price = hit if hit is not None else ("rule_exit", close)
                trade = _close_position(
                    open_pos,
                    exit_idx=idx,
                    exit_time=stamp,
                    exit_price=exit_price
                    + (-spec.slippage_points if open_pos.side == "long" else spec.slippage_points),
                    reason=reason,
                    cost_usd=2 * spec.commission_per_unit * open_pos.qty,
                )
                events.append(
                    {
                        "kind": "exit",
                        "trade_id": trade.trade_id,
                        "time": stamp,
                        "reason": reason,
                        "pnl_usd": trade.pnl_usd,
                    }
                )
                balance += trade.pnl_usd
                realized_daily_pnl += trade.pnl_usd
                trades.append(trade)
                markers.append(
                    {
                        "idx": idx,
                        "time": stamp,
                        "price": round(exit_price, 4),
                        "kind": "exit",
                        "side": open_pos.side,
                        "text": f"{reason.upper()} {trade.pnl_usd:+.0f}$",
                    }
                )
                open_pos = None

            elif open_pos is not None:
                # Close-derived stop changes apply only to subsequent bars.
                atr_now = max(indicators["atr14"][idx], close * 0.001)
                init_risk = abs(open_pos.entry_price - open_pos.bracket.stop_price)
                if spec.breakeven_r > 0.0 and init_risk > 0.0:
                    be_eps = max(1e-4, open_pos.entry_price * 1e-6)
                    if (
                        open_pos.side == "long"
                        and close >= open_pos.entry_price + init_risk * spec.breakeven_r
                    ):
                        be_sl = open_pos.entry_price - be_eps
                        if open_pos.bracket.stop_price < be_sl < open_pos.entry_price:
                            open_pos.bracket = OcoBracketState(
                                entry_price=open_pos.entry_price,
                                stop_price=be_sl,
                                target_price=open_pos.bracket.target_price,
                                direction=1,
                            )
                    elif (
                        open_pos.side == "short"
                        and close <= open_pos.entry_price - init_risk * spec.breakeven_r
                    ):
                        be_sl = open_pos.entry_price + be_eps
                        if open_pos.bracket.stop_price > be_sl > open_pos.entry_price:
                            open_pos.bracket = OcoBracketState(
                                entry_price=open_pos.entry_price,
                                stop_price=be_sl,
                                target_price=open_pos.bracket.target_price,
                                direction=-1,
                            )
                if spec.trailing_stop_atr > 0.0:
                    trail_dist = atr_now * spec.trailing_stop_atr
                    be_eps = max(1e-4, open_pos.entry_price * 1e-6)
                    if open_pos.side == "long":
                        new_sl = min(close - trail_dist, open_pos.entry_price - be_eps)
                        if open_pos.bracket.stop_price < new_sl < open_pos.entry_price:
                            open_pos.bracket = OcoBracketState(
                                entry_price=open_pos.entry_price,
                                stop_price=new_sl,
                                target_price=open_pos.bracket.target_price,
                                direction=1,
                            )
                    else:
                        new_sl = max(close + trail_dist, open_pos.entry_price + be_eps)
                        if open_pos.bracket.stop_price > new_sl > open_pos.entry_price:
                            open_pos.bracket = OcoBracketState(
                                entry_price=open_pos.entry_price,
                                stop_price=new_sl,
                                target_price=open_pos.bracket.target_price,
                                direction=-1,
                            )

        mtm = balance + (_unrealized_pnl(open_pos, close) if open_pos is not None else 0.0)
        peak_equity = max(peak_equity, mtm)
        trailing_dd = peak_equity - mtm

        if (
            spec.daily_loss_limit_usd > 0.0
            and not daily_locked
            and realized_daily_pnl <= -spec.daily_loss_limit_usd
        ):
            daily_locked = True
            risk_events.append(
                {
                    "idx": idx,
                    "kind": "daily_loss_lockout",
                    "daily_pnl_usd": round(realized_daily_pnl, 2),
                }
            )
        if (
            spec.trailing_max_dd_usd > 0.0
            and not trailing_locked
            and trailing_dd >= spec.trailing_max_dd_usd
        ):
            trailing_locked = True
            risk_events.append(
                {
                    "idx": idx,
                    "kind": "trailing_max_dd_breach",
                    "trailing_dd_usd": round(trailing_dd, 2),
                }
            )

        if signal_mode == "random_sanity":
            draw = (
                int.from_bytes(hashlib.sha256(f"{seed}:{idx}:{stamp}".encode()).digest()[:8], "big")
                % 3
            )
            want_long, want_short = draw == 1, draw == 2
        else:
            want_long = _combine_rules(spec.long_rules, spec.combine, idx, indicators)
            want_short = _combine_rules(spec.short_rules, spec.combine, idx, indicators)
        decision = None
        if want_long or want_short:
            decision = hashlib.sha256(f"{spec_digest}:{idx}:{stamp}".encode()).hexdigest()
            blocked = (
                "warmup"
                if idx < entry_start_idx
                else "position_open"
                if open_pos is not None
                else "risk_lock"
                if daily_locked or trailing_locked
                else "conflicting_signals"
                if want_long and want_short
                else "outside_session"
                if not _in_session(stamp, spec.session_filter)
                else "end_of_data"
                if idx >= len(candles) - 2
                else None
            )
            events.append(
                {
                    "kind": "decision",
                    "decision_id": decision,
                    "time": stamp,
                    "bar_idx": idx,
                    "long": want_long,
                    "short": want_short,
                }
            )
            if blocked:
                events.append(
                    {"kind": "reject", "decision_id": decision, "time": stamp, "reason": blocked}
                )

        if (
            open_pos is None
            and not daily_locked
            and not trailing_locked
            and idx >= entry_start_idx
            and idx < len(candles) - 2
            and _in_session(stamp, spec.session_filter)
        ):
            side: Literal["long", "short"] | None = None
            if want_long and not want_short:
                side = "long"
            elif want_short and not want_long:
                side = "short"

            if side is not None:
                atr_val = max(indicators["atr14"][idx], close * 0.001)
                stop_dist = max(atr_val * spec.stop_atr_mult, close * 0.001)
                qty = max(
                    0.01, (balance * spec.risk_per_trade_pct) / (stop_dist * spec.point_value)
                )
                entry = close + (spec.slippage_points if side == "long" else -spec.slippage_points)
                stop_p = entry - stop_dist if side == "long" else entry + stop_dist
                target_p = (
                    entry + stop_dist * spec.rr_ratio
                    if side == "long"
                    else entry - stop_dist * spec.rr_ratio
                )
                direction: Literal[1, -1] = 1 if side == "long" else -1
                bracket = OcoBracketState(
                    entry_price=entry,
                    stop_price=stop_p,
                    target_price=target_p,
                    direction=direction,
                )
                open_pos = _OpenPosition(
                    trade_id=next_id,
                    mode="auto",
                    side=side,
                    entry_idx=idx,
                    entry_time=stamp,
                    entry_price=entry,
                    qty=qty,
                    bracket=bracket,
                    point_value=spec.point_value,
                )
                events.append(
                    {
                        "kind": "fill",
                        "decision_id": decision,
                        "trade_id": next_id,
                        "time": stamp,
                        "price": entry,
                        "qty": qty,
                        "side": side,
                    }
                )
                next_id += 1
                markers.append(
                    {
                        "idx": idx,
                        "time": stamp,
                        "price": round(close, 4),
                        "kind": "entry",
                        "side": side,
                        "text": f"{spec.name.upper()} {side.upper()}",
                    }
                )

        equity_curve.append(round(mtm, 2))

    if open_pos is not None:
        last_idx = len(candles) - 1
        last_bar = candles[last_idx]
        trade = _close_position(
            open_pos,
            exit_idx=last_idx,
            exit_time=int(last_bar["time"]),
            exit_price=float(last_bar["close"])
            + (-spec.slippage_points if open_pos.side == "long" else spec.slippage_points),
            reason="eod",
            cost_usd=2 * spec.commission_per_unit * open_pos.qty,
        )
        events.append(
            {
                "kind": "exit",
                "trade_id": trade.trade_id,
                "time": int(last_bar["time"]),
                "reason": "eod",
                "pnl_usd": trade.pnl_usd,
            }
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
                "text": f"EOD {trade.pnl_usd:+.0f}$",
            }
        )

    return {
        "name": spec.name,
        "trades": [asdict(t) for t in trades],
        "markers": markers,
        "equity_curve": equity_curve,
        "drawdown_curve": _drawdown_curve(spec.initial_equity, equity_curve),
        "valuation": compute_valuation_metrics(spec.initial_equity, equity_curve, trades),
        "indicators": indicators,
        "risk_status": {
            "daily_loss_limit_usd": spec.daily_loss_limit_usd,
            "trailing_max_dd_usd": spec.trailing_max_dd_usd,
            "daily_locked": daily_locked,
            "trailing_locked": trailing_locked,
            "risk_events": risk_events,
        },
        "strategy_sha256": spec_digest,
        "baseline_kind": "random_sanity" if signal_mode == "random_sanity" else "rule_baseline",
        "seed": seed,
        "events": events,
        "execution_model": {
            "price": "bar_close",
            "intrabar": "conservative_ohlc",
            "commission_per_unit": spec.commission_per_unit,
            "slippage_points": spec.slippage_points,
        },
    }


def build_dom_ladder(
    mid_price: float,
    *,
    tick_size: float = 0.25,
    levels: int = 8,
) -> dict[str, Any]:
    """Build a symmetric synthetic Depth-of-Market (DOM) ladder around ``mid_price``.

    Explicitly labeled ``synthetic=True`` so it is never confused with a live
    exchange L2 orderbook feed.

    Args:
        mid_price: Reference midpoint price.
        tick_size: Positive tick increment between adjacent price rows.
        levels: Number of bid and ask rows generated on each side.

    Returns:
        Dictionary containing ``asks`` (descending), ``bids`` (descending), and metadata.
    """
    mid = require_positive(mid_price, "mid_price")
    tick = require_positive(tick_size, "tick_size")
    count = max(1, min(int(levels), 20))
    snapped = round(mid / tick) * tick
    asks = [
        {"price": round(snapped + (i + 1) * tick, 4), "size": 10 + i * 7}
        for i in range(count - 1, -1, -1)
    ]
    bids = [{"price": round(snapped - (i + 1) * tick, 4), "size": 12 + i * 6} for i in range(count)]
    return {
        "mid_price": round(snapped, 4),
        "tick_size": tick,
        "asks": asks,
        "bids": bids,
        "synthetic": True,
    }


def sweep_dom_order(
    mid_price: float,
    *,
    is_buy: bool,
    qty: float,
    tick_size: float = 0.25,
    levels: int = 8,
) -> dict[str, Any]:
    """Simulate a market-order depth sweep across the synthetic DOM ladder.

    Uses the native Rust ``qrl_native.OrderBookL2`` engine when built, falling
    back cleanly to an identical pure-Python level sweep otherwise.

    Args:
        mid_price: Reference midpoint price.
        is_buy: ``True`` to sweep asks, ``False`` to sweep bids.
        qty: Positive order quantity to sweep.
        tick_size: Positive tick increment between ladder rows.
        levels: Number of levels per side.

    Returns:
        Dictionary with ``filled_qty``, ``unfilled_qty``, ``avg_price``,
        ``slices``, ``backend``, and ``synthetic=True``.
    """
    order_qty = require_positive(qty, "qty")
    ladder = build_dom_ladder(mid_price, tick_size=tick_size, levels=levels)
    tick = float(ladder["tick_size"])
    bid_levels = [(int(round(float(r["price"]) / tick)), float(r["size"])) for r in ladder["bids"]]
    ask_levels = [(int(round(float(r["price"]) / tick)), float(r["size"])) for r in ladder["asks"]]

    try:
        import importlib

        qrl_native = importlib.import_module("qrl_native")

        book = qrl_native.OrderBookL2(bid_levels, ask_levels)
        res = book.sweep_market_order(is_buy, order_qty)
        avg_ticks = res["avg_price_ticks"]
        return {
            "backend": "qrl_native",
            "synthetic": True,
            "filled_qty": round(float(res["filled_qty"]), 6),
            "unfilled_qty": round(float(res["unfilled_qty"]), 6),
            "avg_price": None if avg_ticks is None else round(float(avg_ticks) * tick, 4),
            "slices": [
                {"price": round(int(p) * tick, 4), "filled_qty": round(float(q), 6)}
                for p, q in res["slices"]
            ],
        }
    except Exception:
        side = ask_levels if is_buy else bid_levels
        ordered = sorted(side, key=lambda pair: pair[0] if is_buy else -pair[0])
        rem = order_qty
        filled = 0.0
        weighted = 0.0
        slices: list[dict[str, float]] = []
        for p_ticks, size in ordered:
            if rem <= 0.0:
                break
            take = min(rem, size)
            rem -= take
            filled += take
            weighted += take * p_ticks * tick
            slices.append({"price": round(p_ticks * tick, 4), "filled_qty": round(take, 6)})
        return {
            "backend": "python_fallback",
            "synthetic": True,
            "filled_qty": round(filled, 6),
            "unfilled_qty": round(max(0.0, rem), 6),
            "avg_price": round(weighted / filled, 4) if filled > 0.0 else None,
            "slices": slices,
        }


def save_strategy_preset(
    repo_root: Path,
    name: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Persist a visual no-code strategy preset under ignored ``logs/studio/strategies/``.

    Args:
        repo_root: Resolved repository root path.
        name: Human-readable preset name.
        payload: JSON-serializable strategy rule specification.

    Returns:
        Saved preset metadata including relative path and SHA-256 digest.
    """
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name.strip())
    require(bool(cleaned), "strategy preset name must contain alphanumeric characters")
    root = repo_root.resolve()
    preset_dir = (root / "logs" / "studio" / "strategies").resolve()
    require(preset_dir.is_relative_to(root), "preset directory escapes repository root")
    preset_dir.mkdir(parents=True, exist_ok=True)
    target = (preset_dir / f"{cleaned}.json").resolve()
    require(target.is_relative_to(preset_dir), "preset path escapes preset directory")
    canonical = json.dumps(dict(payload), indent=2, sort_keys=True) + "\n"
    target.write_text(canonical, encoding="utf-8")
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {
        "name": cleaned,
        "path": target.relative_to(root).as_posix(),
        "sha256": digest,
    }


def list_strategy_presets(repo_root: Path) -> list[dict[str, Any]]:
    """List saved no-code strategy presets from ``logs/studio/strategies/``.

    Args:
        repo_root: Resolved repository root path.

    Returns:
        Sorted list of saved preset records with their stored payloads.
    """
    root = repo_root.resolve()
    preset_dir = (root / "logs" / "studio" / "strategies").resolve()
    if not preset_dir.exists() or not preset_dir.is_relative_to(root):
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(preset_dir.glob("*.json")):
        resolved = path.resolve()
        if not resolved.is_relative_to(preset_dir):
            continue
        try:
            raw = resolved.read_text(encoding="utf-8")
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                items.append(
                    {
                        "name": resolved.stem,
                        "path": resolved.relative_to(root).as_posix(),
                        "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                        "payload": parsed,
                    }
                )
        except Exception:
            continue
    return items


def delete_strategy_preset(repo_root: Path, name: str) -> bool:
    """Delete a saved no-code strategy preset under ``logs/studio/strategies/``.

    Args:
        repo_root: Resolved repository root path.
        name: Preset stem name to delete.

    Returns:
        ``True`` if the file existed and was deleted.
    """
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name.strip())
    require(bool(cleaned), "strategy preset name must contain alphanumeric characters")
    root = repo_root.resolve()
    preset_dir = (root / "logs" / "studio" / "strategies").resolve()
    target = (preset_dir / f"{cleaned}.json").resolve()
    require(target.is_relative_to(preset_dir), "preset path escapes preset directory")
    if not target.is_file():
        return False
    target.unlink()
    return True


def sweep_custom_strategy(
    candles: Sequence[Mapping[str, Any]],
    spec: NoCodeStrategySpec,
    *,
    x_param: str = "risk_per_trade_pct",
    x_values: Sequence[float] = (0.005, 0.01, 0.02),
    y_param: str = "rr_ratio",
    y_values: Sequence[float] = (1.5, 2.0, 3.0),
    extra_indicators: Mapping[str, Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Run a 2D parameter sensitivity grid sweep on a user-defined strategy spec.

    Args:
        candles: Chronologically ordered OHLCV bar dictionaries.
        spec: Base :class:`NoCodeStrategySpec` containing user entry/exit rules.
        x_param: First spec field to vary.
        x_values: Grid values for ``x_param``.
        y_param: Second spec field to vary.
        y_values: Grid values for ``y_param``.
        extra_indicators: Optional custom Research Lab indicator series.

    Returns:
        Dictionary describing ``x_param``, ``y_param``, and all sweep ``cells``.
    """
    allowed = {
        "risk_per_trade_pct",
        "rr_ratio",
        "stop_atr_mult",
        "trailing_stop_atr",
        "breakeven_r",
    }
    require(x_param in allowed, "unsupported x_param", context={"x_param": x_param})
    require(y_param in allowed, "unsupported y_param", context={"y_param": y_param})
    cells: list[dict[str, Any]] = []
    for xv in x_values[:6]:
        for yv in y_values[:6]:
            kwargs = asdict(spec)
            kwargs["long_rules"] = spec.long_rules
            kwargs["short_rules"] = spec.short_rules
            kwargs["exit_long_rules"] = spec.exit_long_rules
            kwargs["exit_short_rules"] = spec.exit_short_rules
            kwargs[x_param] = float(xv)
            kwargs[y_param] = float(yv)
            trial_spec = NoCodeStrategySpec(**kwargs)
            res = evaluate_custom_strategy(candles, trial_spec, extra_indicators=extra_indicators)
            val = res["valuation"]
            cells.append(
                {
                    "x_param": x_param,
                    "x_value": float(xv),
                    "y_param": y_param,
                    "y_value": float(yv),
                    "net_pnl_usd": val["net_pnl_usd"],
                    "sharpe_ratio": val["sharpe_ratio"],
                    "max_drawdown_pct": val["max_drawdown_pct"],
                    "trade_count": val["trade_count"],
                    "win_rate_pct": val["win_rate_pct"],
                }
            )
    return {
        "strategy_name": spec.name,
        "x_param": x_param,
        "y_param": y_param,
        "cells": cells,
    }


def walk_forward_custom_strategy(
    candles: Sequence[Mapping[str, Any]],
    spec: NoCodeStrategySpec,
    *,
    is_fraction: float = 0.7,
    extra_indicators: Mapping[str, Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Evaluate a custom strategy across a strict chronological IS/OOS split.

    Args:
        candles: Chronologically ordered OHLCV bar dictionaries.
        spec: Validated :class:`NoCodeStrategySpec`.
        is_fraction: Fraction of bars reserved for In-Sample evaluation (0.4..0.9).
        extra_indicators: Optional custom Research Lab indicator series.

    Returns:
        Dictionary with ``in_sample``, ``out_of_sample``, ``split_idx``, and ``overfit_ratio``.
    """
    require(0.4 <= is_fraction <= 0.9, "is_fraction must be between 0.4 and 0.9")
    require(len(candles) >= 20, "at least 20 candles required for walk-forward split")
    split_idx = max(10, min(len(candles) - 10, int(len(candles) * is_fraction)))
    is_bars = candles[:split_idx]
    oos_bars = candles[split_idx:]
    is_extra = (
        {k: list(v)[:split_idx] for k, v in extra_indicators.items() if len(v) == len(candles)}
        if extra_indicators
        else None
    )
    oos_extra = (
        {k: list(v)[split_idx:] for k, v in extra_indicators.items() if len(v) == len(candles)}
        if extra_indicators
        else None
    )
    is_res = evaluate_custom_strategy(is_bars, spec, extra_indicators=is_extra)
    oos_res = evaluate_custom_strategy(oos_bars, spec, extra_indicators=oos_extra)
    is_sharpe = float(is_res["valuation"].get("sharpe_ratio", 0.0) or 0.0)
    oos_sharpe = float(oos_res["valuation"].get("sharpe_ratio", 0.0) or 0.0)
    overfit_ratio = round(oos_sharpe / is_sharpe, 3) if abs(is_sharpe) > 1e-6 else None
    return {
        "split_idx": split_idx,
        "is_bars": len(is_bars),
        "oos_bars": len(oos_bars),
        "in_sample": {
            "valuation": is_res["valuation"],
            "equity_curve": is_res["equity_curve"],
        },
        "out_of_sample": {
            "valuation": oos_res["valuation"],
            "equity_curve": oos_res["equity_curve"],
        },
        "overfit_ratio": overfit_ratio,
    }
