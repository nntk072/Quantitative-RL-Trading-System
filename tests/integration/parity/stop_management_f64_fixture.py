"""Generator of the f64 stop-management fixture (D-8.4, `native/broker_f64`).

Records ``trading.risk.stop_management``: the confirmed-swing trail, the tightened breakeven stop and
the favourable-R breakeven trigger, on seeded inputs that include the refusals. Non-finite inputs are
stored as the strings ``"nan"`` and ``"inf"``. Regenerate with
``QRL_REGENERATE_STOP_MANAGEMENT_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from trading.risk.stop_management import (
    breakeven_stop_price,
    confirmed_swing_trailing_stop_price,
    tightened_breakeven_stop_price,
)

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "broker_f64"
    / "stop_management_f64_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_STOP_MANAGEMENT_F64_FIXTURE"
CASES = 600


def _value(rng: random.Random, low: float, high: float) -> float | str:
    if rng.random() < 0.02:
        return rng.choice(["nan", "inf", "-inf"])
    return rng.uniform(low, high)


def _cases(rng: random.Random) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for _ in range(CASES):
        direction = rng.choice([1, -1]) if rng.random() > 0.02 else 0
        entry = 20000.0 + rng.uniform(-50.0, 50.0)
        kind = rng.choice(["swing", "tight", "breakeven"])
        if kind == "swing":
            kwargs: dict[str, Any] = {
                "direction": direction,
                "swing_price": entry - direction * rng.uniform(-5.0, 30.0)
                if rng.random() < 0.95
                else _value(rng, 0, 1),
                "current_close": None if rng.random() < 0.2 else entry + rng.uniform(-10.0, 10.0),
                "current_stop_price": None
                if rng.random() < 0.3
                else entry - direction * rng.uniform(0.0, 30.0),
                "buffer_points": rng.choice([0.0, 2.0, 5.0, -1.0])
                if rng.random() < 0.95
                else _value(rng, 0, 1),
            }
        elif kind == "tight":
            kwargs = {
                "direction": direction,
                "entry_price": entry,
                "current_stop_price": None
                if rng.random() < 0.3
                else entry - direction * rng.uniform(-5.0, 20.0),
                "buffer_points": rng.choice([0.0, 2.0, 5.0, -1.0]),
            }
        else:
            initial = entry - direction * rng.choice([5.0, 12.0, 0.0, -3.0])
            kwargs = {
                "direction": direction,
                "entry_price": entry,
                "initial_stop_price": None if rng.random() < 0.1 else initial,
                "current_stop_price": None
                if rng.random() < 0.4
                else entry - direction * rng.uniform(-5.0, 20.0),
                "best_favorable_points": rng.uniform(-1.0, 30.0)
                if rng.random() < 0.95
                else _value(rng, 0, 1),
                "trigger_r": rng.choice([1.0, 0.5, 0.0, -1.0]),
                "buffer_points": rng.choice([2.0, 0.0, -2.0]),
            }
        cases.append({"kind": kind, "input": {k: v for k, v in kwargs.items()}})
    return cases


def _evaluate(case: dict[str, Any]) -> dict[str, Any]:
    kind = case["kind"]
    raw = case["input"]
    direction = raw["direction"]
    try:
        if kind == "swing":
            value = confirmed_swing_trailing_stop_price(
                direction=direction,
                swing_price=float(raw["swing_price"]),
                current_close=None if raw["current_close"] is None else float(raw["current_close"]),
                current_stop_price=None
                if raw["current_stop_price"] is None
                else float(raw["current_stop_price"]),
                buffer_points=float(raw["buffer_points"]),
            )
        elif kind == "tight":
            value = tightened_breakeven_stop_price(
                direction=direction,
                entry_price=float(raw["entry_price"]),
                current_stop_price=None
                if raw["current_stop_price"] is None
                else float(raw["current_stop_price"]),
                buffer_points=float(raw["buffer_points"]),
            )
        else:
            value = breakeven_stop_price(
                direction=direction,
                entry_price=float(raw["entry_price"]),
                initial_stop_price=None
                if raw["initial_stop_price"] is None
                else float(raw["initial_stop_price"]),
                current_stop_price=None
                if raw["current_stop_price"] is None
                else float(raw["current_stop_price"]),
                best_favorable_points=float(raw["best_favorable_points"]),
                trigger_r=float(raw["trigger_r"]),
                buffer_points=float(raw["buffer_points"]),
            )
        return {"value": value, "error": False}
    except ValueError:
        return {"value": None, "error": True}


def build_document() -> dict[str, Any]:
    rng = random.Random(20261207)
    out = []
    for case in _cases(rng):
        out.append({"kind": case["kind"], "input": case["input"], "expected": _evaluate(case)})
    return {
        "version": 1,
        "source": "trading.risk.stop_management (confirmed_swing_trailing_stop_price, "
        "tightened_breakeven_stop_price, breakeven_stop_price)",
        "cases": out,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
