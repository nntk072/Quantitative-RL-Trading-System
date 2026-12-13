#!/usr/bin/env python3
"""Independent >=200-scenario execution/account parity oracle and real trace exporter.

Validates ``TradingEnv`` and ``run_backtest`` side-by-side across stratified
prescribed scenarios (long/short, SL/TP, EOD close, >5s entry cap refusal vs
uncapped >5s SL/TP/hard-risk exit, daily/total breach, simultaneous SL+TP
precedence, and missing-exit-quote fail-closed behavior) and optionally exports
one deterministic timestamped trace from immutable market data.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from artifacts.atomic import write_json_atomic
from configuration.configuration_loader import load_config
from configuration.paths import repository_root
from market_data.loading import build_tick_books, run_pipeline
from market_data.loading.ticks import TickBook, TickExecutionUnavailable
from simulation.backtest import run_backtest
from simulation.environment.env import TradingEnv
from trading.execution.costs import CostModel

ROOT = repository_root(__file__)


def _build_scenario(stratum: str, idx: int) -> dict[str, Any]:
    direction = 1 if idx % 2 == 0 else -1
    spread_pts = 0.0 if idx % 3 == 0 else 0.6
    slip_pts = float((idx // 2) % 3) * 1.0
    comm = 0.0 if idx % 4 == 0 else 2.0
    delay_ms = 6_000 + ((idx * 17_000) % 120_000)
    cost_model = CostModel(
        spread_points=spread_pts,
        point_size=0.01,
        slippage_points=slip_pts,
        commission_per_lot=comm,
    )

    n_bars = 12
    base_t = pd.Timestamp("2025-03-03T14:30:00Z") + pd.Timedelta(minutes=20 * idx)
    times = pd.date_range(base_t, periods=n_bars, freq="1min")
    # obs_window=1 -> bar 2 is entry fill bar; bar 3 is the first full bar after entry in both engines.
    session_ids = [1] * n_bars
    sessions = ["ny"] * n_bars
    if stratum == "eod_close":
        session_ids = [1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2]
        sessions = ["ny", "ny", "ny", "ny", "london", "ny", "ny", "ny", "ny", "ny", "ny", "ny"]

    closes = np.full(n_bars, 100.0, dtype=np.float64)
    highs = np.full(n_bars, 100.2, dtype=np.float64)
    lows = np.full(n_bars, 99.8, dtype=np.float64)
    swing_low = np.full(n_bars, 97.0, dtype=np.float64)
    swing_high = np.full(n_bars, 103.0, dtype=np.float64)

    t_entry = times[2]
    t_trigger = times[3]
    tick_ts = [(t_entry + pd.Timedelta(milliseconds=100)).value]
    tick_bid = [100.0]
    tick_ask = [100.0 + spread_pts]

    guardrails: dict[str, Any] = {
        "daily_loss_limit_pct": 0.05,
        "max_loss_limit_initial_pct": 0.10,
        "soft_daily_loss_limit_pct": 0.05,
        "soft_max_loss_limit_initial_pct": 0.10,
        "risk_per_trade_limit_pct": 0.01,
    }
    risk_frac = 0.005

    if stratum == "sl_hit":
        sl_lv = 97.0 if direction == 1 else 103.0
        lows[3] = sl_lv - 0.5 if direction == 1 else 99.8
        highs[3] = 100.2 if direction == 1 else sl_lv + 0.5
        closes[3:] = sl_lv - 0.2 if direction == 1 else sl_lv + 0.2
        tick_ts.append((t_trigger + pd.Timedelta(milliseconds=100)).value)
        tick_bid.append(sl_lv - 0.2 if direction == 1 else sl_lv)
        tick_ask.append(sl_lv - 0.2 + spread_pts if direction == 1 else sl_lv + 0.2 + spread_pts)
    elif stratum == "tp_hit":
        tp_lv = 103.0 if direction == 1 else 97.0
        highs[3] = tp_lv + 0.5 if direction == 1 else 100.2
        lows[3] = 99.8 if direction == 1 else tp_lv - 0.5
        closes[3:] = tp_lv + 0.2 if direction == 1 else tp_lv - 0.2
        tick_ts.append((t_trigger + pd.Timedelta(milliseconds=100)).value)
        tick_bid.append(tp_lv + 0.2 if direction == 1 else tp_lv - 0.2)
        tick_ask.append(tp_lv + 0.2 + spread_pts if direction == 1 else tp_lv - 0.2 + spread_pts)
    elif stratum == "eod_close":
        closes[3:] = 101.0 if direction == 1 else 99.0
        highs[3:] = closes[3:] + 0.1
        lows[3:] = closes[3:] - 0.1
        tick_ts.append((t_trigger + pd.Timedelta(milliseconds=100)).value)
        tick_bid.append(float(closes[3]))
        tick_ask.append(float(closes[3]) + spread_pts)
    elif stratum == "uncapped_protective_exit_gt_5s":
        sl_lv = 97.0 if direction == 1 else 103.0
        lows[3] = sl_lv - 0.5 if direction == 1 else 99.8
        highs[3] = 100.2 if direction == 1 else sl_lv + 0.5
        closes[3:] = sl_lv - 0.1 if direction == 1 else sl_lv + 0.1
        late = times[4] + pd.Timedelta(milliseconds=delay_ms)
        tick_ts.append(late.value)
        tick_bid.append(sl_lv - 0.1 if direction == 1 else sl_lv)
        tick_ask.append(sl_lv - 0.1 + spread_pts if direction == 1 else sl_lv + 0.1 + spread_pts)
    elif stratum == "entry_cap_5s_rejected":
        # No tick within 5000ms of t_entry; quote arrives late at +delay_ms.
        tick_ts = [(t_entry + pd.Timedelta(milliseconds=delay_ms)).value]
        tick_bid = [100.0]
        tick_ask = [100.0 + spread_pts]
    elif stratum in {"daily_loss_breach", "max_loss_breach"}:
        if stratum == "daily_loss_breach":
            guardrails["daily_loss_limit_pct"] = 0.001
            guardrails["soft_daily_loss_limit_pct"] = 0.001
        else:
            guardrails["max_loss_limit_initial_pct"] = 0.001
            guardrails["soft_max_loss_limit_initial_pct"] = 0.001
        swing_low = np.full(n_bars, 50.0, dtype=np.float64)
        swing_high = np.full(n_bars, 150.0, dtype=np.float64)
        closes[3:] = 80.0 if direction == 1 else 120.0
        lows[3:] = closes[3:] - 0.5
        highs[3:] = closes[3:] + 0.5
        tick_ts.append((times[4] + pd.Timedelta(milliseconds=delay_ms)).value)
        tick_bid.append(float(closes[3]))
        tick_ask.append(float(closes[3]) + spread_pts)
    elif stratum == "simultaneous_sl_tp_precedence":
        # Bar 3 crosses both SL and TP; stop must win in both engines.
        lows[3] = 95.0
        highs[3] = 105.0
        closes[3:] = 96.5 if direction == 1 else 103.5
        tick_ts.append((t_trigger + pd.Timedelta(milliseconds=100)).value)
        tick_bid.append(96.5 if direction == 1 else 103.5)
        tick_ask.append((96.5 if direction == 1 else 103.5) + spread_pts)
    elif stratum == "missing_exit_quote_unresolved":
        sl_lv = 97.0 if direction == 1 else 103.0
        lows[3] = sl_lv - 0.5 if direction == 1 else 99.8
        highs[3] = 100.2 if direction == 1 else sl_lv + 0.5
        closes[3:] = sl_lv
        # Only entry tick at t_entry; zero exit ticks at or after t_trigger.

    bars = pd.DataFrame(
        {
            "open": np.full(n_bars, 100.0),
            "high": highs,
            "low": lows,
            "close": closes,
            "spread": np.full(n_bars, spread_pts / 0.01),
            "session_id": session_ids,
            "session": sessions,
        },
        index=times,
    )
    features = pd.DataFrame(
        {
            "last_swing_low": swing_low,
            "last_swing_high": swing_high,
        },
        index=times,
    )
    tickbook = TickBook(
        np.asarray(tick_ts, dtype=np.int64),
        np.asarray(tick_bid, dtype=np.float64),
        np.asarray(tick_ask, dtype=np.float64),
    )
    return {
        "stratum": stratum,
        "scenario_id": f"{stratum}_{idx:03d}",
        "direction": direction,
        "bars": bars,
        "features": features,
        "tickbook": tickbook,
        "cost_model": cost_model,
        "guardrails": guardrails,
        "risk_frac": risk_frac,
        "block_overnight": stratum == "eod_close",
    }


def run_stratified_parity_suite(scenarios_per_stratum: int = 24) -> dict[str, Any]:
    """Run >=200 stratified scenarios on both TradingEnv and run_backtest.

    Args:
        scenarios_per_stratum: Scenarios generated for each of the nine strata, so the suite runs
            ``9 * scenarios_per_stratum`` scenarios.

    Returns:
        Dict with ``generated_at_utc``, ``total_scenarios``, ``passed_scenarios``,
        ``failed_scenarios``, ``stratum_counts``, the first 20 ``mismatches`` and
        ``overall_status``. The status is ``PASS`` only when there are no mismatches and at least
        200 scenarios ran.
    """
    strata = (
        "sl_hit",
        "tp_hit",
        "eod_close",
        "uncapped_protective_exit_gt_5s",
        "entry_cap_5s_rejected",
        "daily_loss_breach",
        "max_loss_breach",
        "simultaneous_sl_tp_precedence",
        "missing_exit_quote_unresolved",
    )
    rows: list[dict[str, Any]] = []
    stratum_counts: Counter[str] = Counter()
    mismatches: list[dict[str, Any]] = []

    for stratum in strata:
        for idx in range(scenarios_per_stratum):
            sc = _build_scenario(stratum, idx)
            env_action_open = 1 if sc["direction"] == 1 else 10
            bt_action_open = int(sc["direction"])
            env_actions = [env_action_open] + [0] * 10
            bt_actions = [bt_action_open] + [0] * 10
            slip_pts = float(sc["cost_model"].slippage_points)

            def _run_env(
                scenario: dict[str, Any] = sc,
                slip: float = slip_pts,
                actions: list[int] = env_actions,
            ) -> dict[str, Any]:
                env = TradingEnv(
                    bars=scenario["bars"],
                    features=scenario["features"],
                    obs_window=1,
                    tickbook=scenario["tickbook"],
                    tick_execution_required=True,
                    max_tick_quote_wait_ms=5_000,
                    tick_fill_slippage_points=slip,
                    cost_model=scenario["cost_model"],
                    guardrail_kwargs=scenario["guardrails"],
                    risk_frac_range=(scenario["risk_frac"], scenario["risk_frac"]),
                    rr_ratio_range=(1.0, 1.0),
                    min_lot=0.01,
                    max_lot=10.0,
                    contract_size=1.0,
                    swing_buffer_pts=0.0,
                    max_loss_per_trade_usd=1_000.0,
                    block_overnight=scenario["block_overnight"],
                    episodic=True,
                )
                env.reset(seed=42)
                for act in actions:
                    _, _, done, truncated, _ = env.step(act)
                    if done or truncated:
                        break
                reject_reasons = [
                    str(t.get("reason") or t.get("entry_rejection_reason") or "")
                    for t in env.trade_log
                    if t.get("type") in {"reject", "order_cancel"}
                    and (t.get("reason") or t.get("entry_rejection_reason"))
                ]
                return {
                    "status": "completed",
                    "balance": float(env.account.balance),
                    "equity": float(env.account.equity),
                    "n_breaches": len(env.breach_events),
                    "breach_reason": env.breach_events[0]["reason"] if env.breach_events else None,
                    "n_opens": sum(1 for t in env.trade_log if t.get("type") == "open"),
                    "close_reasons": [
                        t.get("reason")
                        for t in env.trade_log
                        if t.get("type")
                        in {"close", "stop_close", "tp_close", "forced_close", "eod_close"}
                    ],
                    "reject_reasons": reject_reasons,
                }

            def _run_bt(
                scenario: dict[str, Any] = sc,
                slip: float = slip_pts,
                actions: list[int] = bt_actions,
            ) -> dict[str, Any]:
                cursor = 0

                def _pol(_obs: np.ndarray[Any, Any]) -> int:
                    nonlocal cursor
                    act = actions[cursor] if cursor < len(actions) else 0
                    cursor += 1
                    return act

                res = run_backtest(
                    scenario["bars"],
                    scenario["features"],
                    _pol,
                    obs_window=1,
                    tickbook=scenario["tickbook"],
                    tick_execution_required=True,
                    max_tick_quote_wait_ms=5_000,
                    tick_fill_slippage_points=slip,
                    cost_model=scenario["cost_model"],
                    guardrail_kwargs=scenario["guardrails"],
                    risk_frac=scenario["risk_frac"],
                    rr_ratio=1.0,
                    min_lot=0.01,
                    max_lot=10.0,
                    contract_size=1.0,
                    swing_buffer_pts=0.0,
                    max_loss_per_trade_usd=1_000.0,
                    hold_on_zero=True,
                    block_overnight=scenario["block_overnight"],
                    use_structure_sl_tp=True,
                )
                trades_df = res["trades"]
                opens = int(trades_df["type"].eq("open").sum()) if not trades_df.empty else 0
                has_reason = not trades_df.empty and "reason" in trades_df.columns
                closes = (
                    trades_df.loc[
                        trades_df["type"].isin(
                            ["close", "stop_close", "tp_close", "forced_close", "eod_close"]
                        ),
                        "reason",
                    ].tolist()
                    if has_reason
                    else []
                )
                rejects = (
                    trades_df.loc[trades_df["type"].eq("reject"), "reason"].tolist()
                    if has_reason
                    else []
                )
                return {
                    "status": "completed",
                    "balance": float(res["account"].balance),
                    "equity": float(res["account"].equity),
                    "n_breaches": len(res["breach_events"]),
                    "breach_reason": res["breach_events"][0]["reason"]
                    if res["breach_events"]
                    else None,
                    "n_opens": opens,
                    "close_reasons": closes,
                    "reject_reasons": rejects,
                }

            try:
                env_out = _run_env()
            except TickExecutionUnavailable as exc:
                env_out = {"status": "tick_unavailable", "error": str(exc)}
            try:
                bt_out = _run_bt()
            except TickExecutionUnavailable as exc:
                bt_out = {"status": "tick_unavailable", "error": str(exc)}

            if stratum == "missing_exit_quote_unresolved":
                passed = (
                    env_out["status"] == "tick_unavailable"
                    and bt_out["status"] == "tick_unavailable"
                )
            elif stratum == "entry_cap_5s_rejected":
                passed = (
                    env_out["status"] == "completed"
                    and bt_out["status"] == "completed"
                    and abs(env_out["balance"] - bt_out["balance"]) <= 1e-4
                    and env_out["n_opens"] == 0
                    and bt_out["n_opens"] == 0
                    and len(env_out["reject_reasons"]) >= 1
                    and "no_executable_tick_within_wait" in bt_out["reject_reasons"]
                )
            else:
                passed = (
                    env_out["status"] == "completed"
                    and bt_out["status"] == "completed"
                    and abs(env_out["balance"] - bt_out["balance"]) <= 1e-4
                    and abs(env_out["equity"] - bt_out["equity"]) <= 1e-4
                    and env_out["n_breaches"] == bt_out["n_breaches"]
                    and env_out["breach_reason"] == bt_out["breach_reason"]
                )
                if stratum == "simultaneous_sl_tp_precedence":
                    passed = (
                        passed
                        and env_out["close_reasons"] == ["structure_sl"]
                        and bt_out["close_reasons"] == ["structure_sl"]
                    )
                elif stratum == "eod_close":
                    passed = (
                        passed
                        and env_out["close_reasons"] == ["session_end"]
                        and bt_out["close_reasons"] == ["session_end"]
                    )
                elif stratum == "daily_loss_breach":
                    passed = (
                        passed
                        and env_out["n_breaches"] == 1
                        and env_out["breach_reason"] == "daily_loss"
                    )
                elif stratum == "max_loss_breach":
                    passed = (
                        passed
                        and env_out["n_breaches"] == 1
                        and env_out["breach_reason"] == "max_drawdown"
                    )

            stratum_counts[stratum] += 1
            row = {
                "scenario_id": sc["scenario_id"],
                "stratum": stratum,
                "direction": sc["direction"],
                "passed": passed,
                "env_status": env_out["status"],
                "bt_status": bt_out["status"],
                "env_balance": env_out.get("balance"),
                "bt_balance": bt_out.get("balance"),
            }
            rows.append(row)
            if not passed:
                mismatches.append(row)

    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "total_scenarios": len(rows),
        "passed_scenarios": sum(1 for r in rows if r["passed"]),
        "failed_scenarios": len(mismatches),
        "stratum_counts": dict(sorted(stratum_counts.items())),
        "mismatches": mismatches[:20],
        "overall_status": "PASS" if not mismatches and len(rows) >= 200 else "FAIL",
    }


def build_worked_real_trade_example(config_path: Path) -> dict[str, Any]:
    """Generate one deterministic real-data trade trace on US100.cash without outcome selection.

    Args:
        config_path: Configuration YAML whose training split supplies the M1 bars and TickBook for
            the primary symbol.

    Returns:
        Dict with the symbol, the start and end of the replayed NY window, initial and final balance
        and equity, and the trade event log from a deterministic replay of the first training NY
        bars.

    Raises:
        RuntimeError: If the real-data trace lacks the training NY bars or TickBook.
    """
    cfg = load_config(config_path=config_path)
    data = run_pipeline(cfg, datasets=["training"])
    sym = str(cfg.data.primary)
    bars = data[sym]["M1"].sort_index()
    ny_bars = bars.loc[bars["session"].astype(str).str.lower() == "ny"].head(120)
    tick_books = build_tick_books(cfg, symbols=[sym], datasets=["training"])
    tickbook = tick_books[sym]
    if tickbook is None or len(ny_bars) < 30:
        raise RuntimeError("Real-data trace requires training NY bars and TickBook")

    features = pd.DataFrame(
        {
            "last_swing_low": ny_bars["low"].rolling(5, min_periods=1).min().to_numpy(),
            "last_swing_high": ny_bars["high"].rolling(5, min_periods=1).max().to_numpy(),
        },
        index=ny_bars.index,
    )
    cost = CostModel(
        spread_points=float(cfg.costs.spread_us100),
        point_size=float(cfg.costs.point_size),
        slippage_points=float(cfg.costs.slippage_points),
        commission_per_lot=float(cfg.costs.commission_per_lot),
    )
    env = TradingEnv(
        bars=ny_bars,
        features=features,
        obs_window=10,
        tickbook=tickbook,
        tick_execution_required=True,
        max_tick_quote_wait_ms=5_000,
        cost_model=cost,
        risk_frac_range=(0.005, 0.005),
        rr_ratio_range=(1.5, 1.5),
        min_lot=0.01,
        max_lot=10.0,
        contract_size=float(cfg.account.contract_size),
        block_overnight=True,
    )
    env.reset(seed=42)
    step_num = 0
    while True:
        act = 1 if step_num == 0 else 0
        _, _, done, truncated, _ = env.step(act)
        step_num += 1
        if done or truncated or step_num >= 80:
            break

    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "note": "Deterministic first-NY-window illustration without outcome selection",
        "symbol": sym,
        "window_start_utc": str(ny_bars.index[0]),
        "window_end_utc": str(ny_bars.index[min(step_num, len(ny_bars) - 1)]),
        "initial_balance": float(cfg.account.initial_balance),
        "final_balance": float(env.account.balance),
        "final_equity": float(env.account.equity),
        "trade_events": json.loads(json.dumps(env.trade_log, default=str)),
    }


def main(argv: list[str] | None = None) -> int:
    """Execute >=200-scenario parity oracle and optional real-data trace.

    Args:
        argv: Command-line arguments. ``None`` reads ``sys.argv``.

    Returns:
        Process exit status: 0 when the parity suite's ``overall_status`` is ``PASS``, otherwise 1.
    """
    parser = argparse.ArgumentParser(description="Run E01 account/execution parity oracle.")
    parser.add_argument("--output-parity", type=Path, required=True)
    parser.add_argument("--scenarios-per-stratum", type=int, default=24)
    parser.add_argument("--config", type=Path, default=ROOT / "config/base/default.yaml")
    parser.add_argument("--output-real-trace", type=Path, default=None)
    args = parser.parse_args(argv)

    parity = run_stratified_parity_suite(scenarios_per_stratum=args.scenarios_per_stratum)
    write_json_atomic(args.output_parity.resolve(), parity)
    if args.output_real_trace is not None:
        trace = build_worked_real_trade_example(args.config.resolve())
        write_json_atomic(args.output_real_trace.resolve(), trace)
    return 0 if parity["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
