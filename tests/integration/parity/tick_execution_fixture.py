"""Generator of the zero-latency tick execution fixture (NATIVE-BROKER-F64, D-50).

Runs the real ``_resolve_randomized_tick_quote`` decision for zero sampled latency: ``resolve_tick_execution`` first,
then ``nearest_tick_execution`` when the first resolve gives no quote, both with the same quote-wait cap. Seeded tick
books include duplicate timestamps, orders before the first tick, and orders after the last tick. The Rust port
(``native/broker_f64/src/tick_execution.rs``) must reproduce each expected quote or the absence of one.

Regenerate with ``QRL_REGENERATE_TICK_EXECUTION_FIXTURE=1``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from market_data.loading.ticks import (
    TickBook,
    nearest_tick_execution,
    resolve_tick_execution,
)

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "broker_f64"
    / "tick_execution_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_TICK_EXECUTION_FIXTURE=1"
SEED = 20261204
BOOK_COUNT = 24
ORDERS_PER_BOOK = 12
WAITS_NS = (60_000_000_000, 1_000_000_000, 0)
BASE_NS = 1_700_000_000_000_000_000


def _book(rng: random.Random) -> dict[str, Any]:
    count = rng.randint(1, 30)
    ts = []
    current = BASE_NS
    for _ in range(count):
        current += rng.choice((0, 0, 1, 250_000, 5_000_000_000, 70_000_000_000))
        ts.append(current)
    bid = [round(rng.uniform(100.0, 200.0), 2) for _ in range(count)]
    ask = [round(b + rng.choice((0.25, 0.5, 0.75)), 2) for b in bid]
    return {"ts_ns": ts, "bid": bid, "ask": ask}


def _expected(book: dict[str, Any], order_ns: int, wait_ns: int) -> dict[str, Any] | None:
    tick_book = TickBook(
        np.asarray(book["ts_ns"], dtype=np.int64),
        np.asarray(book["bid"], dtype=np.float64),
        np.asarray(book["ask"], dtype=np.float64),
    )
    order = pd.Timestamp(order_ns, unit="ns", tz="UTC")
    rng = np.random.default_rng(0)
    quote = resolve_tick_execution(
        tick_book,
        order,
        rng,
        max_latency_ns_exclusive=0,
        max_quote_wait_ns=wait_ns,
    )
    if quote is None:
        quote = nearest_tick_execution(tick_book, order, max_gap_ns=wait_ns)
    if quote is None:
        return None
    return {
        "tick_ns": int(quote.tick_time.value),
        "bid": float(quote.bid),
        "ask": float(quote.ask),
    }


def build_document() -> dict[str, Any]:
    rng = random.Random(SEED)
    cases = []
    for _ in range(BOOK_COUNT):
        book = _book(rng)
        first, last = book["ts_ns"][0], book["ts_ns"][-1]
        for _ in range(ORDERS_PER_BOOK):
            order_ns = rng.randint(first - 5_000_000_000, last + 5_000_000_000)
            wait = rng.choice(WAITS_NS)
            cases.append(
                {
                    "book": book,
                    "order_ns": order_ns,
                    "max_wait_ns": wait,
                    "expected": _expected(book, order_ns, wait),
                }
            )
    return {"schema": "tick_execution_v1", "seed": SEED, "cases": cases}


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
