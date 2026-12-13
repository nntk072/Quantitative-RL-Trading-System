"""Generator of the f64 tick-book exit fixture (D-8.3, `native/broker_f64`).

Records the Python protective-exit resolution on a tick book with zero sampled latency
(``resolve_tick_exit`` from ``market_data.loading.ticks``, the production path with
``randomized_fill_latency_ms = 0``), the adverse tick slippage of ``adverse_tick_fill_quote``,
and the broker close at the adjusted quote. The Rust test replays each scenario and compares every
field bit for bit. Regenerate with ``QRL_REGENERATE_TICK_EXIT_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from market_data.loading.ticks import TickBook, resolve_tick_exit
from trading.account.account_state import AccountState
from trading.execution.broker import Broker, Position
from trading.execution.costs import CostModel
from trading.execution.quotes import adverse_tick_fill_quote

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "broker_f64"
    / "tick_exit_f64_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_TICK_EXIT_F64_FIXTURE"
SCENARIOS = 400
BASE_NS = 1_700_000_000_000_000_000
MINUTE_NS = 60_000_000_000


def _book(rng: random.Random) -> tuple[list[int], list[float], list[float]]:
    count = rng.randint(4, 40)
    mid = 20000.0 + rng.uniform(-30.0, 30.0)
    ts: list[int] = []
    bid: list[float] = []
    ask: list[float] = []
    clock = BASE_NS + rng.randint(0, 3 * MINUTE_NS)
    for _ in range(count):
        if ts and rng.random() < 0.15:
            clock = ts[-1]  # a duplicate timestamp: the first quote at that time is the fill
        else:
            clock += rng.randint(100_000_000, 4_000_000_000)
        mid += rng.uniform(-2.0, 2.0)
        spread = rng.choice([0.6, 0.25, 1.0])
        ts.append(clock)
        bid.append(mid - spread / 2.0)
        ask.append(mid + spread / 2.0)
    return ts, bid, ask


def _scenario(rng: random.Random, index: int) -> dict[str, Any]:
    ts, bid, ask = _book(rng)
    book = TickBook(
        np.array(ts, dtype=np.int64),
        np.array(bid, dtype=np.float64),
        np.array(ask, dtype=np.float64),
    )
    direction = rng.choice([1, -1])
    start = ts[0] - rng.randint(0, MINUTE_NS)
    bar_start = start + rng.randint(0, 2 * MINUTE_NS)
    earliest = None if rng.random() < 0.5 else bar_start + rng.randint(0, 40_000_000_000)
    level_ref = bid[len(bid) // 2] if direction == 1 else ask[len(ask) // 2]
    sl = None if rng.random() < 0.3 else level_ref + direction * -rng.uniform(0.2, 4.0)
    tp = None if rng.random() < 0.3 else level_ref + direction * rng.uniform(0.2, 4.0)
    if sl is None and tp is None:
        sl = level_ref - direction * 3.0
    slippage = rng.choice([0.0, 5.0, 0.5])
    commission = rng.choice([0.0, 0.5])
    scenario: dict[str, Any] = {
        "name": f"tick_exit_{index}",
        "ticks": {"ts_ns": ts, "bid": bid, "ask": ask},
        "bar_start_ns": bar_start,
        "bar_minutes": 1,
        "earliest_ns": earliest,
        "direction": direction,
        "sl": sl,
        "tp": tp,
        "slippage_points": slippage,
        "commission_per_lot": commission,
    }
    result = resolve_tick_exit(
        book,
        pd.Timestamp(bar_start, unit="ns", tz="UTC"),
        direction,
        sl,
        tp,
        np.random.default_rng(0),
        bar_minutes=1,
        earliest_time=None if earliest is None else pd.Timestamp(earliest, unit="ns", tz="UTC"),
        max_latency_ns_exclusive=0,
        max_quote_wait_ns=60_000_000_000,
        event_seed=None,
        server_side_protective=False,
    )
    if result is None:
        scenario["expected"] = None
        return scenario
    quote = result.quote
    expected: dict[str, Any] = {
        "kind": result.kind,
        "trigger_ns": int(result.trigger_time.value),
        "tick_ns": int(quote.tick_time.value),
        "bid": float(quote.bid),
        "ask": float(quote.ask),
    }
    # Close the position at the adverse-adjusted quote, as `_close_at_quote(tick_fill=True)` does.
    entry = rng.uniform(19990.0, 20010.0)
    size = rng.choice([0.5, 1.0, 2.5, 5.91])
    account = AccountState(initial_balance=100_000.0)
    broker = Broker(
        margin_pct=0.02,
        contract_size=1.0,
        cost_model=CostModel(commission_per_lot=commission, point_value=1.0),
    )
    position = Position(
        direction=direction,
        size=size,
        entry_price=entry,
        margin_used=0.0,
        mark_price=entry,
    )
    adjusted = adverse_tick_fill_quote(
        (float(quote.bid), float(quote.ask)), direction, slippage, opening=False
    )
    pnl, fill = broker.close_position(account, position, adjusted, None)
    expected.update(
        {
            "entry_price": entry,
            "size": size,
            "adjusted_bid": float(adjusted[0]),
            "adjusted_ask": float(adjusted[1]),
            "pnl": float(pnl),
            "fill": float(fill),
            "balance": account.balance,
            "equity": account.equity,
        }
    )
    scenario["expected"] = expected
    return scenario


def build_document() -> dict[str, Any]:
    rng = random.Random(20261205)
    return {
        "version": 1,
        "source": "market_data.loading.ticks.resolve_tick_exit (zero latency), "
        "trading.execution.quotes.adverse_tick_fill_quote, trading.execution.broker.Broker",
        "scenarios": [_scenario(rng, index) for index in range(SCENARIOS)],
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
