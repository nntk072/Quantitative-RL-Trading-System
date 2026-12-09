"""Generator of the multi-level target leg-size fixture (D-8, the real ``target_close_size``).

Seeded positions (sizes, initial sizes, target fractions, hit mask, target prices, runner fraction)
run through ``trading.positions.multi_tp.target_close_size``. The Rust port must match each leg size
exactly, including the two-decimal rounding of Python ``round``. Regenerate with
``QRL_REGENERATE_TARGET_CLOSE_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from trading.execution.broker import Position
from trading.positions.multi_tp import target_close_size

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "broker_f64"
    / "target_close_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_TARGET_CLOSE_F64_FIXTURE"
CASES = 2000


def _case(rng: random.Random, index: int) -> dict[str, Any]:
    initial = rng.choice([round(rng.uniform(0.05, 20.0), 2), rng.uniform(0.05, 20.0), 1.0, 5.91])
    size = initial if rng.random() < 0.6 else initial * rng.uniform(0.0, 1.0)
    fractions = [
        rng.choice([0.25, 0.5, 0.33, 0.333, 0.4, 0.2, 0.01, 0.0, 1.0])
        for _ in range(rng.randint(0, 3))
    ]
    hit_mask = rng.choice([0, 1, 2, 4, 3, 5, 6])
    prices: dict[str, Any] = {
        f"tp{slot}_price": (None if rng.random() < 0.3 else 20000.0 + slot) for slot in (1, 2, 3)
    }
    runner = rng.choice([0.0, 0.2, 0.5, 0.25, 0.1])
    slot = rng.choice([1, 2, 3])
    is_final = rng.random() < 0.5
    pos = Position(
        direction=1,
        size=size,
        entry_price=20000.0,
        margin_used=0.0,
        initial_size=initial,
        tp_initial_size=initial if rng.random() < 0.7 else None,
        tp_lot_fractions=tuple(fractions),
        tp_hit_mask=hit_mask,
        ema_runner_fraction=runner,
        **prices,
    )
    leg = target_close_size(pos, slot, is_final=is_final)
    return {
        "name": f"target_close_{index}",
        "size": size,
        "initial_size": initial,
        "tp_initial_size": pos.tp_initial_size,
        "tp_lot_fractions": list(fractions),
        "tp_hit_mask": hit_mask,
        "tp_prices": [prices[f"tp{s}_price"] for s in (1, 2, 3)],
        "ema_runner_fraction": runner,
        "slot": slot,
        "is_final": is_final,
        "expected": leg,
    }


def build_document() -> dict[str, Any]:
    rng = random.Random(20261217)
    return {
        "version": 1,
        "source": "trading.positions.multi_tp.target_close_size",
        "cases": [_case(rng, index) for index in range(CASES)],
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
