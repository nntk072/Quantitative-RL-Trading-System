"""Generator of the entry stop and target geometry fixture (D-8, the real ``trading.risk.sizing``).

Seeded entry prices, structural swings, buffers and risk-reward ratios through ``compute_sl_tp_long``
and ``compute_sl_tp_short``, including the refusals when the swing lies on the wrong side of entry.
Regenerate with ``QRL_REGENERATE_ENTRY_GEOMETRY_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from trading.risk.sizing import compute_sl_tp_long, compute_sl_tp_short

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "broker_f64"
    / "entry_geometry_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_ENTRY_GEOMETRY_F64_FIXTURE"
CASES = 2000


def build_document() -> dict[str, Any]:
    rng = random.Random(20261218)
    cases: list[dict[str, Any]] = []
    for index in range(CASES):
        side = rng.choice([1, -1])
        entry = 20000.0 + rng.uniform(-80.0, 80.0)
        swing = entry - side * rng.uniform(-2.0, 40.0)
        buffer = rng.choice([0.0, 0.5, 1.0, 2.0])
        rr = rng.choice([1.0, 1.5, 2.0, 3.0])
        fn = compute_sl_tp_long if side == 1 else compute_sl_tp_short
        try:
            sl, tp = fn(entry, swing, buffer_pts=buffer, rr_ratio=rr)
            expected: dict[str, Any] = {"refused": False, "sl": sl, "tp": tp}
        except ValueError:
            expected = {"refused": True}
        cases.append(
            {
                "name": f"geometry_{index}",
                "side": side,
                "entry": entry,
                "swing": swing,
                "buffer": buffer,
                "rr": rr,
                "expected": expected,
            }
        )
    return {
        "version": 1,
        "source": "trading.risk.sizing.compute_sl_tp_long and compute_sl_tp_short",
        "cases": cases,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
