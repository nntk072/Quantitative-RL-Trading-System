"""End-to-end equivalence of the native execution semantics with the event-driven backtester.

Each scenario runs ``simulation.backtest.event_driven_backtest.run_backtest`` on a short M1 tape with
scripted market decisions, reads back its entry and exit records, and replays the same bars and the
same entry protection through the Python oracle (``reference_oracle.run_reference``), which encodes the
native engine's rules. Entry and exit bars, prices, reasons, fees and cumulative gross PnL must agree.
The protection levels are the decision's own stop and target, read from the backtester's open record.

Scope: scripted policy, fixed one-lot sizing, guardrails inactive, no session, news, tick, latency or
payout paths. Every other input of the backtester is outside this comparison.

Two known differences are not hidden. Each has its own test that asserts the difference, so a change
on either side breaks the test:

- D1 (final-bar decision, observed form): the backtester takes no new market decision on the final
  bar (``event_driven_backtest.py`` skips it before ``policy_action_at``), so it records no order and
  no fill. The native engine records the submission as accepted and then cancels it at data end
  (``terminal_no_fill``). No fill differs; only the order record does. The ledger's earlier wording
  (the backtester fills at the last bar's own open) is not reproduced for market entries. Trading role
  follow-up stays open.
- D4 (market-entry slippage): the backtester's market fill slippage defaults to the cost model's
  slippage and applies to market entries; the native engine's entry takes the executable side with
  no slippage. The equivalence scenarios pass ``tick_fill_slippage_points=0``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from simulation.backtest import run_backtest
from tests.unit.native_execution.differential_cases import MINUTE_NS, bar, build_cases, submit
from tests.unit.native_execution.reference_oracle import run_reference
from trading.execution import CostModel

TICK = 0.25
GUARDRAILS: dict[str, Any] = {
    "limit_value_mode": "fixed_usd",
    "daily_loss_limit_pct": 0.5,
    "max_loss_limit_initial_pct": 0.5,
    "risk_per_trade_limit": 10_000.0,
    "soft_daily_loss_limit_pct": 0.0,
    "soft_max_loss_limit_initial_pct": 0.0,
    "trailing_dd_limit": 0.0,
}
EXIT_TYPES = {
    "stop_close": "stop_loss",
    "tp_close": "take_profit",
    "eod_close": "terminal_close",
    "forced_close": "forced_exit",
}
Row = tuple[float, float, float, float, float]


def _ticks(price: float) -> int:
    scaled = price / TICK
    ticks = round(scaled)
    assert abs(scaled - ticks) < 1e-9, f"{price} is off the tick grid"
    return int(ticks)


def _cost_model() -> CostModel:
    # One tick is 0.25 price units and one price unit is worth 1 USD per lot: 25 cents per tick.
    return CostModel(
        spread_points=0.5,
        slippage_points=TICK,
        commission_per_lot=0.5,
        point_value=1.0,
        point_size=TICK,
    )


def _bars(rows: list[Row], sessions: list[str] | None = None) -> pd.DataFrame:
    index = pd.date_range("2025-01-06 16:30", periods=len(rows), freq="1min", tz="Etc/GMT-3")
    frame = np.asarray(rows, dtype=float)
    session = sessions or ["ny"] * len(rows)
    return pd.DataFrame(
        {
            "open": frame[:, 0],
            "high": frame[:, 1],
            "low": frame[:, 2],
            "close": frame[:, 3],
            "spread": frame[:, 4],
            "session_id": [0 if name == "ny" else 1 for name in session],
            "session": session,
        },
        index=index,
    )


def _run_backtester(
    rows: list[Row],
    decisions: dict[int, tuple[str, float]],
    *,
    tick_fill_slippage_points: float | None = 0.0,
    sessions: list[str] | None = None,
    block_overnight: bool = False,
) -> pd.DataFrame:
    """Run the backtester with one scripted market decision per entry of ``decisions``.

    ``decisions`` maps a decision bar index to ``(side, structural stop)``. The stop is written to the
    feature row of that bar, the structural reference the backtester reads for a long (swing low) or a
    short (swing high).
    """
    bars = _bars(rows, sessions)
    low = np.full(len(bars), 90.0)
    high = np.full(len(bars), 120.0)
    actions = np.zeros(len(bars), dtype=int)
    for bar_index, (side, stop) in decisions.items():
        direction = 1 if side == "buy" else -1
        actions[bar_index] = direction
        if direction == 1:
            low[bar_index] = stop
        else:
            high[bar_index] = stop
    features = pd.DataFrame({"last_swing_low": low, "last_swing_high": high}, index=bars.index)
    # The first policy call is made on bar 1; action index j decides after bar j + 1.
    queue = iter(int(value) for value in actions[1:])
    result = run_backtest(
        bars,
        features,
        lambda _observation: next(queue, 0),
        obs_window=1,
        cost_model=_cost_model(),
        initial_balance=100_000.0,
        guardrail_kwargs=GUARDRAILS,
        risk_frac=0.001,
        rr_ratio=2.0,
        use_structure_sl_tp=True,
        swing_buffer_pts=0.0,
        sl_buffer_pts=0.0,
        min_sl_points=0.0,
        min_lot=1.0,
        max_lot=1.0,
        lot_step=1.0,
        contract_size=1.0,
        hold_on_zero=True,
        block_overnight=block_overnight,
        tick_fill_slippage_points=tick_fill_slippage_points,
    )
    trades: pd.DataFrame = result["trades"]
    return trades


def _bar_position(bars: pd.DataFrame, stamp: Any) -> int:
    position = bars.index.get_loc(stamp)
    assert isinstance(position, int), "bar timestamps are unique"
    return position


def _open_records(trades: pd.DataFrame) -> list[pd.Series]:
    return [record for _, record in trades.loc[trades["type"] == "open"].iterrows()]


def _native_steps(
    rows: list[Row], submissions: dict[int, tuple[str, int, int]]
) -> list[dict[str, Any]]:
    """Bars and submissions; ``submissions`` maps a decision bar to (side, stop ticks, target ticks)."""
    steps: list[dict[str, Any]] = []
    for index, (o, h, low, c, spread) in enumerate(rows):
        steps.append(bar(index, _ticks(o), _ticks(h), _ticks(low), _ticks(c), int(spread)))
        if index in submissions:
            side, stop_ticks, target_ticks = submissions[index]
            steps.append(submit(index, side, 1, stop=stop_ticks, targets=[(target_ticks, 1)]))
    return steps


def _native_config() -> dict[str, Any]:
    # Market slippage is zero because the backtest runs with tick_fill_slippage_points=0; the
    # protective slippage of one tick matches the cost model's slippage used by both sides.
    return {**build_cases()[0]["config"], "market_slippage_ticks": 0}


def _backtester_summary(trades: pd.DataFrame, bars: pd.DataFrame) -> dict[str, Any]:
    fills = trades.loc[trades["type"] == "order_fill"]
    entries = [
        {"bar": _bar_position(bars, fill["time"]), "ticks": _ticks(float(fill["price"]))}
        for _, fill in fills.iterrows()
    ]
    exits = trades.loc[trades["type"].isin(EXIT_TYPES)]
    return {
        "entries": entries,
        "exits": [
            {
                "reason": EXIT_TYPES[str(record["type"])],
                "bar": int(record["bar"]),
                "price_ticks": _ticks(float(record["price"])),
                "gross_cents": round(float(record["gross_price_pnl"]) * 100),
            }
            for _, record in exits.iterrows()
        ],
    }


def _native_summary(ledger: list[dict[str, Any]]) -> dict[str, Any]:
    """Entries and exits of a ledger.

    The ledger holds cumulative realized PnL, so each exit's gross is its change from the previous
    exit; the backtester reports per-trade gross.
    """
    entries = [
        {"bar": int(e["time_ns"] // MINUTE_NS), "ticks": e["price_ticks"]}
        for e in ledger
        if e["kind"] == "fill" and e["reason"] == "entry_fill"
    ]
    exits = []
    realized_before = 0
    for e in ledger:
        if e["kind"] != "fill" or e["reason"] == "entry_fill":
            continue
        exits.append(
            {
                "reason": e["reason"],
                "bar": int(e["time_ns"] // MINUTE_NS),
                "price_ticks": e["price_ticks"],
                # The ledger is in money units (1/100 cent); the backtester reports cents.
                "gross_cents": round((e["realized_gross_cents"] - realized_before) / 100),
            }
        )
        realized_before = e["realized_gross_cents"]
    return {"entries": entries, "exits": exits}


# Tape: bar i is (open, high, low, close, recorded spread in points; one point is one tick).
LONG_STOP: list[Row] = [
    (100.00, 100.25, 99.75, 100.00, 2),
    (100.00, 100.50, 99.75, 100.25, 2),  # decision bar 1
    (100.50, 101.00, 100.00, 100.50, 2),  # entry fills at the open of bar 2: ask 101.0
    (100.00, 100.25, 98.75, 99.00, 2),  # stop at 99.0 touched; fill 1 tick worse
    (99.00, 99.50, 98.50, 99.00, 2),
]
LONG_GAP: list[Row] = [
    (100.00, 100.25, 99.75, 100.00, 2),
    (100.00, 100.50, 99.75, 100.25, 2),  # decision bar 1
    (100.50, 101.00, 100.00, 100.50, 2),  # entry fills at 101.0
    (98.50, 98.75, 98.25, 98.50, 2),  # opens through the 99.0 stop: fill at the open, 1 tick worse
    (98.50, 99.00, 98.25, 98.75, 2),
]
LONG_TARGET: list[Row] = [
    (100.00, 100.25, 99.75, 100.00, 2),
    (100.00, 100.50, 99.75, 100.25, 2),
    (100.50, 101.00, 100.00, 100.50, 2),
    (100.00, 101.00, 99.50, 100.50, 2),
    (101.00, 105.50, 100.75, 105.00, 2),  # target 105.0 touched; fill 1 tick worse
]
LONG_TERMINAL: list[Row] = [
    (100.00, 100.25, 99.75, 100.00, 2),
    (100.00, 100.50, 99.75, 100.25, 2),
    (100.50, 101.00, 100.00, 100.50, 2),
    (100.50, 101.25, 100.25, 101.00, 2),
    (101.00, 101.25, 100.50, 100.75, 2),
]
SHORT_STOP: list[Row] = [
    (100.00, 100.25, 99.75, 100.00, 2),
    (100.00, 100.50, 99.75, 100.25, 2),  # decision bar 1
    (100.00, 100.25, 99.50, 99.75, 2),  # sell fills at bid open 100.0
    (100.25, 101.75, 99.75, 101.00, 2),  # stop at 101.5 touched; fill 1 tick worse
    (101.00, 101.25, 100.50, 101.00, 2),
]
# Two sequential long trades: the first stops out, the second, decided after the first is flat,
# takes its target.
TWO_TRADES: list[Row] = [
    (100.00, 100.25, 99.75, 100.00, 2),
    (100.00, 100.50, 99.75, 100.25, 2),  # decision bar 1
    (100.50, 101.00, 100.00, 100.50, 2),  # first entry fills at 101.0
    (100.00, 100.25, 98.75, 99.00, 2),  # first stop at 99.0 touched
    (99.00, 99.50, 98.50, 99.25, 2),  # decision bar 4 for the second trade
    (99.25, 103.50, 99.00, 103.00, 2),  # second entry fills at 99.75; target 103.25 touched
    (103.00, 103.50, 102.75, 103.25, 2),
]


@pytest.mark.parametrize(
    ("rows", "decisions"),
    [
        pytest.param(LONG_STOP, {1: ("buy", 99.0)}, id="long-stop-loss"),
        pytest.param(LONG_GAP, {1: ("buy", 99.0)}, id="long-stop-gap-through"),
        pytest.param(LONG_TARGET, {1: ("buy", 99.0)}, id="long-take-profit"),
        pytest.param(LONG_TERMINAL, {1: ("buy", 90.0)}, id="long-terminal-liquidation"),
        pytest.param(SHORT_STOP, {1: ("sell", 101.5)}, id="short-stop-loss"),
        pytest.param(TWO_TRADES, {1: ("buy", 99.0), 4: ("buy", 98.0)}, id="two-sequential-trades"),
    ],
)
def test_backtester_and_native_agree_on_entry_exit_and_pnl(
    rows: list[Row], decisions: dict[int, tuple[str, float]]
) -> None:
    trades = _run_backtester(rows, decisions)
    backtest = _backtester_summary(trades, _bars(rows))
    submissions: dict[int, tuple[str, int, int]] = {}
    for decision_bar, record in zip(sorted(decisions), _open_records(trades), strict=True):
        side, stop = decisions[decision_bar]
        assert _ticks(float(record["sl_price"])) == _ticks(stop)
        submissions[decision_bar] = (
            side,
            _ticks(float(record["sl_price"])),
            _ticks(float(record["tp_price"])),
        )
    native = _native_summary(
        run_reference({"config": _native_config(), "steps": _native_steps(rows, submissions)})
    )
    assert native == backtest
    assert backtest["exits"], "the scenario must exercise an exit, not only an entry"


def test_divergence_d1_final_bar_decision_leaves_no_backtester_order_and_native_cancels_it() -> (
    None
):
    # Decision after the last bar: the backtester skips new decisions on the final bar, so it has no
    # order record and no fill. The native engine accepts the submission and cancels it at data end.
    rows = LONG_STOP[:3]
    trades = _run_backtester(rows, {2: ("buy", 99.0)})
    assert not trades["type"].isin(["order_submit", "order_fill", "open"]).any()
    steps = _native_steps(rows, {2: ("buy", _ticks(99.0), _ticks(105.0))})
    ledger = run_reference({"config": _native_config(), "steps": steps})
    assert not [e for e in ledger if e["kind"] == "fill"]
    assert [e["kind"] for e in ledger if e["kind"] != "mark"] == ["accepted", "cancelled"]
    assert [e["reason"] for e in ledger if e["kind"] == "cancelled"] == ["terminal_no_fill"]


def test_divergence_d4_backtester_market_entry_takes_cost_slippage_native_does_not() -> None:
    # Default tick_fill_slippage_points applies the cost model's one-tick slippage to the market
    # entry (ask 101.0 becomes 101.25). The native entry takes the executable side (101.0).
    trades = _run_backtester(LONG_STOP, {1: ("buy", 99.0)}, tick_fill_slippage_points=None)
    backtest = _backtester_summary(trades, _bars(LONG_STOP))
    steps = _native_steps(LONG_STOP, {1: ("buy", _ticks(99.0), _ticks(105.0))})
    native = _native_summary(run_reference({"config": _native_config(), "steps": steps}))
    assert backtest["entries"][0]["ticks"] - native["entries"][0]["ticks"] == 1


def test_divergence_d5_session_end_exit_closes_at_the_bar_close_natively_at_the_next_open() -> None:
    # The last NY bar is bar 4; the session ends after it. With block_overnight the backtester closes
    # the open long at that bar's close quote (bid 100.75, reason session_end). The native forced exit
    # executes at the open quote of the first event at or after the forced time, which is bar 5 (101.0).
    rows = LONG_TERMINAL + [
        (101.00, 101.25, 100.50, 101.00, 2),
        (101.00, 101.25, 100.50, 101.00, 2),
    ]
    sessions = ["ny"] * 5 + ["asia"] * 2
    trades = _run_backtester(rows, {1: ("buy", 99.0)}, sessions=sessions, block_overnight=True)
    session_end = trades.loc[trades["reason"] == "session_end"].iloc[0]
    assert int(session_end["bar"]) == 4
    backtest_exit_ticks = _ticks(float(session_end["price"]))
    assert backtest_exit_ticks == 403
    steps = _native_steps(rows, {1: ("buy", _ticks(99.0), _ticks(105.0))})
    session_close_ns = 5 * MINUTE_NS  # the close of bar 4, which is the open of bar 5
    for step in steps:
        if step["kind"] == "submit":
            step["protection"]["forced_exit_at_ns"] = session_close_ns
    ledger = run_reference({"config": _native_config(), "steps": steps})
    forced = [e for e in ledger if e["reason"] == "forced_exit"]
    assert len(forced) == 1
    assert forced[0]["time_ns"] // MINUTE_NS == 5
    assert forced[0]["price_ticks"] - backtest_exit_ticks == 1
