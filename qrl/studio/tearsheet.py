"""QuantConnect-style backtest tearsheet analytics (monthly, hourly, histogram, streaks)."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from .replay import TradeRecord, compute_valuation_metrics, run_auto_strategy_backtest


def _normalize_trades(trades: Sequence[TradeRecord | Mapping[str, Any]]) -> list[TradeRecord]:
    """Convert raw trade dicts or records into typed :class:`TradeRecord` instances.

    Args:
        trades: Closed trade records or serialized dictionaries.

    Returns:
        List of typed :class:`TradeRecord` instances.
    """
    out: list[TradeRecord] = []
    for item in trades:
        if isinstance(item, TradeRecord):
            out.append(item)
        else:
            out.append(
                TradeRecord(
                    trade_id=int(item["trade_id"]),
                    mode="manual" if str(item.get("mode", "auto")) == "manual" else "auto",
                    side="short" if str(item.get("side", "long")) == "short" else "long",
                    entry_idx=int(item["entry_idx"]),
                    exit_idx=int(item["exit_idx"]),
                    entry_time=int(item["entry_time"]),
                    exit_time=int(item["exit_time"]),
                    entry_price=float(item["entry_price"]),
                    exit_price=float(item["exit_price"]),
                    stop_price=float(item["stop_price"]),
                    target_price=float(item["target_price"]),
                    qty=float(item["qty"]),
                    pnl_usd=float(item["pnl_usd"]),
                    r_multiple=float(item["r_multiple"]),
                    exit_reason=str(item["exit_reason"]),
                )
            )
    return out


def _streaks(trades: Sequence[TradeRecord]) -> tuple[int, int]:
    """Compute maximum consecutive winning and losing trade streaks.

    Args:
        trades: Closed trades in chronological order.

    Returns:
        Tuple of ``(max_consecutive_wins, max_consecutive_losses)``.
    """
    max_w = 0
    max_l = 0
    cur_w = 0
    cur_l = 0
    for trade in trades:
        if trade.pnl_usd > 0.0:
            cur_w += 1
            cur_l = 0
            max_w = max(max_w, cur_w)
        elif trade.pnl_usd < 0.0:
            cur_l += 1
            cur_w = 0
            max_l = max(max_l, cur_l)
        else:
            cur_w = 0
            cur_l = 0
    return max_w, max_l


def _pnl_histogram(trades: Sequence[TradeRecord], bins: int = 8) -> dict[str, Any]:
    """Build a compact PnL distribution histogram across closed trades.

    Args:
        trades: Closed trades.
        bins: Number of equal-width buckets.

    Returns:
        Dictionary with ``edges`` and ``counts``.
    """
    if not trades:
        return {"edges": [], "counts": []}
    pnls = [t.pnl_usd for t in trades]
    lo = min(pnls)
    hi = max(pnls)
    if hi == lo:
        return {"edges": [round(lo, 2), round(hi, 2)], "counts": [len(pnls)]}
    step = (hi - lo) / bins
    counts = [0] * bins
    for val in pnls:
        idx = min(bins - 1, int((val - lo) / step))
        counts[idx] += 1
    edges = [round(lo + i * step, 2) for i in range(bins + 1)]
    return {"edges": edges, "counts": counts}


def build_backtest_tearsheet(
    initial_equity: float,
    equity_curve: Sequence[float],
    trades: Sequence[TradeRecord | Mapping[str, Any]],
) -> dict[str, Any]:
    """Build a QuantConnect-style tearsheet with attribution, streaks, and provenance hash.

    Args:
        initial_equity: Positive starting account equity in USD.
        equity_curve: Chronological equity values in USD.
        trades: Closed trade records or dicts.

    Returns:
        Dictionary containing ``valuation``, ``monthly_pnl``, ``hourly_pnl``,
        ``pnl_histogram``, streak counts, average win/loss, and ``tearsheet_sha256``.
    """
    typed = _normalize_trades(trades)
    valuation = compute_valuation_metrics(initial_equity, equity_curve, typed)

    monthly_pnl: dict[str, float] = defaultdict(float)
    hourly_pnl: dict[str, dict[str, float | int]] = {}
    for trade in typed:
        exit_dt = datetime.fromtimestamp(trade.exit_time, tz=UTC)
        month_key = exit_dt.strftime("%Y-%m")
        monthly_pnl[month_key] = round(monthly_pnl[month_key] + trade.pnl_usd, 2)
        hour_key = f"{exit_dt.hour:02d}"
        slot = hourly_pnl.setdefault(hour_key, {"pnl_usd": 0.0, "count": 0})
        slot["pnl_usd"] = round(float(slot["pnl_usd"]) + trade.pnl_usd, 2)
        slot["count"] = int(slot["count"]) + 1

    wins = [t.pnl_usd for t in typed if t.pnl_usd > 0.0]
    losses = [t.pnl_usd for t in typed if t.pnl_usd < 0.0]
    max_w, max_l = _streaks(typed)
    payload: dict[str, Any] = {
        "valuation": valuation,
        "monthly_pnl": dict(sorted(monthly_pnl.items())),
        "hourly_pnl": dict(sorted(hourly_pnl.items())),
        "pnl_histogram": _pnl_histogram(typed),
        "max_consecutive_wins": max_w,
        "max_consecutive_losses": max_l,
        "avg_win_usd": round(sum(wins) / len(wins), 2) if wins else 0.0,
        "avg_loss_usd": round(sum(losses) / len(losses), 2) if losses else 0.0,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload["tearsheet_sha256"] = digest
    return payload


def run_monte_carlo_simulation(
    initial_equity: float,
    trades: Sequence[TradeRecord | Mapping[str, Any]],
    *,
    iterations: int = 200,
    seed: int = 42,
    ruin_drawdown_pct: float = 10.0,
) -> dict[str, Any]:
    """Run a seeded bootstrap Monte Carlo simulation over closed trade PnLs.

    Args:
        initial_equity: Positive starting equity in USD.
        trades: Closed trade records or serialized dictionaries.
        iterations: Number of bootstrap paths (clamped to ``[20, 2000]``).
        seed: Deterministic RNG seed.
        ruin_drawdown_pct: Drawdown threshold defining risk of ruin (%).

    Returns:
        Dictionary with equity and max-drawdown percentiles plus risk-of-ruin %.
    """
    typed = _normalize_trades(trades)
    if not typed:
        return {
            "iterations": 0,
            "seed": seed,
            "equity_p5": round(initial_equity, 2),
            "equity_p50": round(initial_equity, 2),
            "equity_p95": round(initial_equity, 2),
            "max_dd_p5_pct": 0.0,
            "max_dd_p50_pct": 0.0,
            "max_dd_p95_pct": 0.0,
            "risk_of_ruin_pct": 0.0,
        }
    pnls = [t.pnl_usd for t in typed]
    n_iter = max(20, min(int(iterations), 2000))
    rng = random.Random(int(seed))
    finals: list[float] = []
    max_dds: list[float] = []
    ruin_hits = 0

    for _ in range(n_iter):
        eq = float(initial_equity)
        peak = eq
        worst_dd = 0.0
        for _step in range(len(pnls)):
            eq += rng.choice(pnls)
            if eq > peak:
                peak = eq
            if peak > 0.0:
                dd = (peak - eq) / peak * 100.0
                if dd > worst_dd:
                    worst_dd = dd
        finals.append(eq)
        max_dds.append(worst_dd)
        if worst_dd >= ruin_drawdown_pct:
            ruin_hits += 1

    finals.sort()
    max_dds.sort()

    def _pct(arr: list[float], p: float) -> float:
        """Return linear-nearest percentile value from a sorted float list.

        Args:
            arr: Non-empty sorted list of floats.
            p: Percentile in ``[0, 1]``.

        Returns:
            Selected percentile value.
        """
        idx = min(len(arr) - 1, max(0, int(round(p * (len(arr) - 1)))))
        return arr[idx]

    return {
        "iterations": n_iter,
        "seed": int(seed),
        "equity_p5": round(_pct(finals, 0.05), 2),
        "equity_p50": round(_pct(finals, 0.50), 2),
        "equity_p95": round(_pct(finals, 0.95), 2),
        "max_dd_p5_pct": round(_pct(max_dds, 0.05), 2),
        "max_dd_p50_pct": round(_pct(max_dds, 0.50), 2),
        "max_dd_p95_pct": round(_pct(max_dds, 0.95), 2),
        "risk_of_ruin_pct": round(ruin_hits / n_iter * 100.0, 2),
    }


def run_parameter_grid_sweep(
    candles: Sequence[Mapping[str, Any]],
    *,
    strategy: str = "ema_fvg",
    risk_pcts: Sequence[float] = (0.005, 0.01, 0.02),
    rr_ratios: Sequence[float] = (1.5, 2.0, 3.0),
    initial_equity: float = 100_000.0,
) -> dict[str, Any]:
    """Run a 2D parameter sensitivity grid sweep over risk fraction and R:R ratio.

    Args:
        candles: Chronologically ordered OHLCV candle dicts.
        strategy: Built-in strategy name.
        risk_pcts: Sequence of risk fractions per trade.
        rr_ratios: Sequence of reward-to-risk target ratios.
        initial_equity: Starting account equity in USD.

    Returns:
        Dictionary containing grid axes and flattened cell metrics.
    """
    cells: list[dict[str, Any]] = []
    for rp in risk_pcts:
        for rr in rr_ratios:
            res = run_auto_strategy_backtest(
                candles,
                strategy=strategy,
                initial_equity=initial_equity,
                risk_per_trade_pct=float(rp),
                rr_ratio=float(rr),
            )
            val = res["valuation"]
            cells.append(
                {
                    "risk_pct": round(float(rp) * 100.0, 2),
                    "rr_ratio": round(float(rr), 2),
                    "net_pnl_usd": val["net_pnl_usd"],
                    "sharpe_ratio": val["sharpe_ratio"],
                    "max_drawdown_pct": val["max_drawdown_pct"],
                    "trade_count": val["trade_count"],
                }
            )
    return {
        "strategy": strategy,
        "risk_pcts": [round(float(x) * 100.0, 2) for x in risk_pcts],
        "rr_ratios": [round(float(x), 2) for x in rr_ratios],
        "cells": cells,
    }


def _session_bucket(hour_utc: int) -> str:
    """Map a UTC hour ``0..23`` to a standard intraday trading session label.

    Args:
        hour_utc: Hour of day in UTC.

    Returns:
        Session label (``Asia``, ``London``, ``NY AM``, or ``NY PM``).
    """
    if 0 <= hour_utc < 7:
        return "Asia"
    if 7 <= hour_utc < 13:
        return "London"
    if 13 <= hour_utc < 17:
        return "NY AM"
    return "NY PM"


def build_trading_statistics(
    initial_equity: float,
    equity_curve: Sequence[float],
    trades: Sequence[TradeRecord | Mapping[str, Any]],
    *,
    account: Mapping[str, Any] | None = None,
    journal_entries: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build TopstepX-style trading statistics, PnL calendar, session, and consistency analytics.

    Args:
        initial_equity: Positive starting account equity in USD.
        equity_curve: Chronological equity values in USD.
        trades: Closed trade records or serialized dictionaries.
        account: Optional serialized demo account snapshot.
        journal_entries: Optional post-trade journal entries from DuckDB.

    Returns:
        Dictionary containing tearsheet metrics, daily/weekday/session/side breakdowns,
        TopstepX 50% consistency rule status, equity/drawdown series, and trades.
    """
    typed = _normalize_trades(trades)
    base = build_backtest_tearsheet(initial_equity, equity_curve, typed)

    daily_map: dict[str, dict[str, Any]] = {}
    weekday_names = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    weekday_slots: dict[str, dict[str, Any]] = {
        d: {"day": d, "pnl_usd": 0.0, "count": 0, "wins": 0} for d in weekday_names
    }
    session_order = ("Asia", "London", "NY AM", "NY PM")
    session_slots: dict[str, dict[str, Any]] = {
        s: {"session": s, "pnl_usd": 0.0, "count": 0, "wins": 0} for s in session_order
    }
    side_slots: dict[str, dict[str, Any]] = {
        "long": {"count": 0, "wins": 0, "pnl_usd": 0.0},
        "short": {"count": 0, "wins": 0, "pnl_usd": 0.0},
    }

    durations: list[int] = []
    r_values: list[float] = []
    pnls: list[float] = []

    for trade in typed:
        exit_dt = datetime.fromtimestamp(trade.exit_time, tz=UTC)
        day_key = exit_dt.strftime("%Y-%m-%d")
        d_slot = daily_map.setdefault(
            day_key, {"date": day_key, "pnl_usd": 0.0, "count": 0, "wins": 0, "losses": 0}
        )
        d_slot["pnl_usd"] = round(float(d_slot["pnl_usd"]) + trade.pnl_usd, 2)
        d_slot["count"] = int(d_slot["count"]) + 1
        if trade.pnl_usd > 0.0:
            d_slot["wins"] = int(d_slot["wins"]) + 1
        elif trade.pnl_usd < 0.0:
            d_slot["losses"] = int(d_slot["losses"]) + 1

        w_name = weekday_names[exit_dt.weekday()]
        w_slot = weekday_slots[w_name]
        w_slot["pnl_usd"] = round(float(w_slot["pnl_usd"]) + trade.pnl_usd, 2)
        w_slot["count"] = int(w_slot["count"]) + 1
        if trade.pnl_usd > 0.0:
            w_slot["wins"] = int(w_slot["wins"]) + 1

        s_name = _session_bucket(exit_dt.hour)
        s_slot = session_slots[s_name]
        s_slot["pnl_usd"] = round(float(s_slot["pnl_usd"]) + trade.pnl_usd, 2)
        s_slot["count"] = int(s_slot["count"]) + 1
        if trade.pnl_usd > 0.0:
            s_slot["wins"] = int(s_slot["wins"]) + 1

        sd = side_slots[trade.side]
        sd["count"] = int(sd["count"]) + 1
        sd["pnl_usd"] = round(float(sd["pnl_usd"]) + trade.pnl_usd, 2)
        if trade.pnl_usd > 0.0:
            sd["wins"] = int(sd["wins"]) + 1

        durations.append(max(0, int(trade.exit_time - trade.entry_time)))
        r_values.append(float(trade.r_multiple))
        pnls.append(float(trade.pnl_usd))

    weekday_pnl = [
        {
            "day": slot["day"],
            "pnl_usd": slot["pnl_usd"],
            "count": slot["count"],
            "win_rate_pct": round(
                (slot["wins"] / slot["count"] * 100.0) if slot["count"] else 0.0, 1
            ),
        }
        for slot in weekday_slots.values()
    ]
    session_pnl = [
        {
            "session": slot["session"],
            "pnl_usd": slot["pnl_usd"],
            "count": slot["count"],
            "win_rate_pct": round(
                (slot["wins"] / slot["count"] * 100.0) if slot["count"] else 0.0, 1
            ),
        }
        for slot in session_slots.values()
    ]
    side_breakdown = {
        k: {
            "count": v["count"],
            "wins": v["wins"],
            "win_rate_pct": round((v["wins"] / v["count"] * 100.0) if v["count"] else 0.0, 1),
            "pnl_usd": v["pnl_usd"],
            "avg_pnl_usd": round((v["pnl_usd"] / v["count"]) if v["count"] else 0.0, 2),
        }
        for k, v in side_slots.items()
    }

    day_pnls = [float(v["pnl_usd"]) for v in daily_map.values()]
    winning_days = sum(1 for v in day_pnls if v > 0.0)
    losing_days = sum(1 for v in day_pnls if v < 0.0)
    best_day_usd = round(max(day_pnls), 2) if day_pnls else 0.0
    worst_day_usd = round(min(day_pnls), 2) if day_pnls else 0.0
    total_net_pnl = round(sum(pnls), 2)

    avg_win = float(base["avg_win_usd"])
    avg_loss = float(base["avg_loss_usd"])
    win_loss_ratio = round(avg_win / abs(avg_loss), 2) if avg_loss < 0.0 else 0.0

    if total_net_pnl > 0.0 and best_day_usd > 0.0:
        best_day_pct = round(best_day_usd / total_net_pnl * 100.0, 1)
        passes_50 = best_day_pct <= 50.0
        cons_status = "PASS" if passes_50 else "WARN"
    else:
        best_day_pct = 0.0
        passes_50 = False
        cons_status = "N/A"

    dd_curve: list[float] = []
    peak = float(initial_equity)
    for eq in equity_curve:
        eq_f = float(eq)
        if eq_f > peak:
            peak = eq_f
        dd_curve.append(round((peak - eq_f) / peak * 100.0, 2) if peak > 0.0 else 0.0)

    serialized_trades = [
        {
            "trade_id": t.trade_id,
            "mode": t.mode,
            "side": t.side,
            "entry_idx": t.entry_idx,
            "exit_idx": t.exit_idx,
            "entry_time": t.entry_time,
            "exit_time": t.exit_time,
            "entry_price": t.entry_price,
            "exit_price": t.exit_price,
            "stop_price": t.stop_price,
            "target_price": t.target_price,
            "qty": t.qty,
            "pnl_usd": t.pnl_usd,
            "r_multiple": t.r_multiple,
            "exit_reason": t.exit_reason,
        }
        for t in typed
    ]

    # Tilt / revenge-trading detector: flag consecutive-loss lot escalation
    tilt_alerts: list[dict[str, Any]] = []
    consec_losses = 0
    prev_loss_qty = 0.0
    for t in typed:
        if t.pnl_usd < 0.0:
            if consec_losses >= 1 and prev_loss_qty > 0.0 and t.qty > prev_loss_qty * 1.25:
                tilt_alerts.append(
                    {
                        "trade_id": t.trade_id,
                        "kind": "lot_escalation_after_loss",
                        "prev_qty": prev_loss_qty,
                        "qty": t.qty,
                        "pnl_usd": t.pnl_usd,
                    }
                )
            consec_losses += 1
            prev_loss_qty = t.qty
        else:
            consec_losses = 0
            prev_loss_qty = 0.0

    return {
        **base,
        "daily_pnl": dict(sorted(daily_map.items())),
        "weekday_pnl": weekday_pnl,
        "session_pnl": session_pnl,
        "side_breakdown": side_breakdown,
        "tilt_alerts": tilt_alerts,
        "summary_ext": {
            "total_trades": len(typed),
            "best_trade_usd": round(max(pnls), 2) if pnls else 0.0,
            "worst_trade_usd": round(min(pnls), 2) if pnls else 0.0,
            "avg_r_multiple": round(sum(r_values) / len(r_values), 2) if r_values else 0.0,
            "avg_duration_sec": round(sum(durations) / len(durations), 1) if durations else 0.0,
            "win_loss_ratio": win_loss_ratio,
            "winning_days": winning_days,
            "losing_days": losing_days,
            "day_win_rate_pct": round(
                (winning_days / len(day_pnls) * 100.0) if day_pnls else 0.0, 1
            ),
            "best_day_usd": best_day_usd,
            "worst_day_usd": worst_day_usd,
        },
        "consistency": {
            "total_net_pnl_usd": total_net_pnl,
            "best_day_usd": best_day_usd,
            "best_day_pct_of_profit": best_day_pct,
            "passes_50pct_rule": passes_50,
            "status": cons_status,
        },
        "equity_curve": [round(float(x), 2) for x in equity_curve],
        "drawdown_curve": dd_curve,
        "trades": serialized_trades,
        "account": dict(account) if account is not None else None,
        "journal_entries": list(journal_entries) if journal_entries is not None else [],
    }


def render_printable_tearsheet_html(stats: Mapping[str, Any]) -> str:
    """Render a standalone printable HTML performance tearsheet report.

    Args:
        stats: Dictionary produced by :func:`build_trading_statistics`.

    Returns:
        Self-contained HTML document suitable for browser print/PDF export.
    """
    ext = stats.get("summary_ext", {})
    cons = stats.get("consistency", {})
    trades = stats.get("trades", [])
    rows = "".join(
        f"<tr><td>{t.get('trade_id')}</td><td>{t.get('side')}</td>"
        f"<td>{t.get('entry_price')}</td><td>{t.get('exit_price')}</td>"
        f"<td>{t.get('qty')}</td><td>{t.get('pnl_usd')}</td>"
        f"<td>{t.get('exit_reason')}</td></tr>"
        for t in trades[:100]
    )
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>QRL Studio Tearsheet</title>"
        "<style>body{font-family:system-ui,sans-serif;padding:24px;color:#111}"
        "table{border-collapse:collapse;width:100%;margin-top:12px}"
        "th,td{border:1px solid #ccc;padding:6px 8px;font-size:12px;text-align:left}"
        "h1,h2{margin:8px 0}.kpi{display:flex;gap:18px;flex-wrap:wrap;margin:12px 0}"
        ".box{border:1px solid #ddd;padding:10px 14px;border-radius:6px}</style></head><body>"
        "<h1>QRL Studio Performance Tearsheet</h1>"
        "<div class='kpi'>"
        f"<div class='box'><b>Net PnL</b><div>${stats.get('net_pnl_usd', 0)}</div></div>"
        f"<div class='box'><b>Win Rate</b><div>{stats.get('win_rate_pct', 0)}%</div></div>"
        f"<div class='box'><b>Profit Factor</b><div>{stats.get('profit_factor', 0)}</div></div>"
        f"<div class='box'><b>Max DD</b><div>{stats.get('max_drawdown_pct', 0)}%</div></div>"
        f"<div class='box'><b>Trades</b><div>{ext.get('total_trades', 0)}</div></div>"
        f"<div class='box'><b>50% Rule</b><div>{cons.get('status', 'N/A')}</div></div>"
        "</div><h2>Trade Ledger</h2>"
        "<table><thead><tr><th>#</th><th>Side</th><th>Entry</th><th>Exit</th>"
        f"<th>Qty</th><th>PnL ($)</th><th>Reason</th></tr></thead><tbody>{rows}</tbody></table>"
        "</body></html>"
    )
