"""Fixture generator for the native Discrete(20) decoder and lot sizing (NATIVE-ENVIRONMENT item 1).

The expected values come from the Python functions themselves:

- ``ActionDecodingMixin._decode_discrete_action`` (simulation/environment/action_runtime.py), called
  on a stub that carries only the two ranges it reads;
- ``trading.risk.sizing.compute_lots``.

Run ``python -m tests.unit.native_environment.intent_cases`` to rewrite
``native/environment/fixtures/intent_v1.json``. The Python test regenerates the document and fails
when the committed file is stale; the Rust test replays the committed file.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from simulation.environment.action_runtime import ActionDecodingMixin
from trading.risk.sizing import compute_lots

SCHEMA_VERSION = "native_environment_intent.v1"
GENERATOR = "tests/unit/native_environment/intent_cases.py"
FIXTURE_PATH = Path("native/environment/fixtures/intent_v1.json")

RANGE_SETS: tuple[tuple[tuple[float, float], tuple[float, float]], ...] = (
    ((0.002, 0.01), (1.0, 3.0)),
    ((0.005, 0.005), (2.0, 2.0)),
    ((0.001, 0.02), (1.5, 4.0)),
)


def decode_cases() -> list[dict[str, Any]]:
    """Every categorical action under each fixed range set."""
    cases: list[dict[str, Any]] = []
    for (risk_lo, risk_hi), (rr_lo, rr_hi) in RANGE_SETS:
        stub: Any = SimpleNamespace(
            risk_frac_range=(risk_lo, risk_hi), rr_ratio_range=(rr_lo, rr_hi)
        )
        for action in range(20):
            direction, risk_frac, rr_ratio, _tp_mode = ActionDecodingMixin._decode_discrete_action(
                stub, action
            )
            cases.append(
                {
                    "action": action,
                    "risk_frac_range": [risk_lo, risk_hi],
                    "rr_ratio_range": [rr_lo, rr_hi],
                    "expected": {
                        "direction": int(direction),
                        "risk_frac": float(risk_frac),
                        "rr_ratio": float(rr_ratio),
                    },
                }
            )
    return cases


def sizing_cases() -> list[dict[str, Any]]:
    """A fixed grid over equity, risk, stop distance, instrument units, bounds, cap and dollar risk."""
    cases: list[dict[str, Any]] = []
    grid = itertools.product(
        (1_000.0, 100_000.0),
        (0.002, 0.01),
        (5.0, 50.0, 1e-9),
        ((1.0, 1.0), (1.0, 0.5)),
        ((0.01, 100.0), (1.0, 5.0)),
        (None, 100.0, 1e9),
        (None, 500.0),
    )
    for equity, risk_frac, stop, (contract, point), (min_lot, max_lot), cap, risk_usd in grid:
        entry = 20_000.0
        inputs: dict[str, Any] = {
            "equity": equity,
            "risk_frac": risk_frac,
            "entry_price": entry,
            "sl_price": entry - stop,
            "contract_size": contract,
            "point_value": point,
            "min_lot": min_lot,
            "max_lot": max_lot,
            "max_loss_cap": cap,
            "risk_usd": risk_usd,
        }
        expected = compute_lots(
            equity=equity,
            risk_frac=risk_frac,
            entry_price=entry,
            sl_price=entry - stop,
            contract_size=contract,
            point_value=point,
            min_lot=min_lot,
            max_lot=max_lot,
            max_loss_cap=cap,
            risk_usd=risk_usd,
        )
        cases.append({"input": inputs, "expected_lots": float(expected)})
    return cases


def build_document() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": GENERATOR,
        "decode_cases": decode_cases(),
        "sizing_cases": sizing_cases(),
    }


def render(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


def main() -> int:
    FIXTURE_PATH.write_text(render(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
