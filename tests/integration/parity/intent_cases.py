"""Fixture generator for the native Discrete(20) decoder and lot sizing (NATIVE-ENVIRONMENT item 1).

The expected values come from the Python functions themselves:

- ``ActionDecodingMixin._decode_discrete_action`` (simulation/environment/actions/decoding.py), called
  on a stub that carries only the two ranges it reads;
- ``trading.risk.sizing.compute_lots``;
- ``trading.risk.sizing.compute_sl_tp_from_structure`` and ``resolve_tp_target`` (structural stop and
  liquidity or RR target);
- ``trading.risk.sizing.compute_lots_with_execution_reserve`` and
  ``trading.risk.execution_reserve.modeled_execution_reserve_usd``;
- ``RiskRuntimeMixin._compute_lots_for`` (simulation/environment/risk/runtime.py), the whole entry
  sizing chain (per-trade ceilings, guardrail limit, reserve), called on a stub that carries the
  attributes the method reads and the real ``FTMOGuardrails`` and ``AccountState``.

Run ``python -m tests.integration.parity.intent_cases`` to rewrite
``tests/fixtures/parity/native/environment/intent_v1.json``. The Python test regenerates the document and fails
when the committed file is stale; the Rust test replays the committed file.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd

from simulation.environment.actions.decoding import ActionDecodingMixin
from simulation.environment.risk.runtime import RiskRuntimeMixin
from trading.account.account_state import AccountState
from trading.risk.execution_reserve import modeled_execution_reserve_usd
from trading.risk.guardrails import FTMOGuardrails
from trading.risk.sizing import (
    compute_lots,
    compute_lots_with_execution_reserve,
    compute_sl_tp_from_structure,
    resolve_tp_target,
)

SCHEMA_VERSION = "native_environment_intent.v1"
GENERATOR = "tests/integration/parity/intent_cases.py"
FIXTURE_PATH = Path("tests/fixtures/parity/native/environment/intent_v1.json")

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


STRUCTURE_LEVEL_KEYS: tuple[str, ...] = (
    "sweep_high_level",
    "london_high",
    "asian_high",
    "sweep_low_level",
    "london_low",
    "asian_low",
    "prev_day_high",
    "prev_day_low",
)

# Structural rows: the bar's level columns, in the order a row may carry them. ``None`` is a missing
# (NaN) level. Each row is probed by every mode and direction.
STRUCTURE_ROWS: tuple[dict[str, float | None], ...] = (
    {},
    {"sweep_high_level": 105.0},
    {"sweep_high_level": 95.0, "london_high": 106.0},
    {"london_high": 110.0, "asian_high": 104.0},
    {"prev_day_high": 103.0, "prev_day_low": 97.0},
    {"sweep_low_level": 95.0, "london_low": 92.0, "asian_low": 90.0},
    {"sweep_low_level": None, "london_low": 99.0},
    {"prev_day_low": 101.0},
)

TARGET_MODES: tuple[str, ...] = (
    "rr",
    "buyside_liquidity",
    "sellside_liquidity",
    "previous_day_high_low",
)


def structure_cases() -> list[dict[str, Any]]:
    """Structural stop and RR target over direction, entry, level side, buffer and RR."""
    cases: list[dict[str, Any]] = []
    for direction, entry, offset, buffer, rr in itertools.product(
        (1, -1), (20_000.0, 100.0), (-30.0, -5.0, 5.0, 30.0), (0.0, 1.0), (1.0, 2.5)
    ):
        level = entry + offset
        inputs = {
            "direction": direction,
            "entry_price": entry,
            "structure_level": level,
            "rr_ratio": rr,
            "buffer_pts": buffer,
        }
        try:
            stop, target = compute_sl_tp_from_structure(
                direction=direction,
                entry_price=entry,
                structure_level=level,
                rr_ratio=rr,
                buffer_pts=buffer,
            )
            expected: dict[str, Any] = {"stop": float(stop), "target": float(target)}
        except ValueError:
            expected = {"refused": True}
        cases.append({"input": inputs, "expected": expected})
    return cases


def target_cases() -> list[dict[str, Any]]:
    """Take-profit mode over direction, stop side and the structural rows."""
    cases: list[dict[str, Any]] = []
    entry = 100.0
    for mode, direction, stop_side, row in itertools.product(
        TARGET_MODES, (1, -1), ("valid", "invalid"), STRUCTURE_ROWS
    ):
        if stop_side == "valid":
            stop = 99.0 if direction == 1 else 101.0
        else:
            stop = 101.0 if direction == 1 else 99.0
        rr = 2.0
        levels = {key: row[key] for key in STRUCTURE_LEVEL_KEYS if key in row}
        row_series = pd.Series(
            {key: float("nan") if value is None else value for key, value in levels.items()},
            dtype=float,
        )
        inputs = {
            "mode": mode,
            "direction": direction,
            "entry_price": entry,
            "sl_price": stop,
            "rr_ratio": rr,
            "levels": levels,
        }
        try:
            target = resolve_tp_target(
                direction=direction,
                entry_price=entry,
                sl_price=stop,
                rr_ratio=rr,
                target_mode=mode,
                row=row_series,
            )
            expected: dict[str, Any] = {"target": float(target)}
        except ValueError:
            expected = {"refused": True}
        cases.append({"input": inputs, "expected": expected})
    return cases


def reserve_cases() -> list[dict[str, Any]]:
    """Lots that fit a dollar budget with the execution reserve, over units, bounds and lot steps."""
    cases: list[dict[str, Any]] = []
    grid = itertools.product(
        (0.0, 100.0, 1_000.0),
        (10.0, 50.0, 1e-9),
        ((1.0, 1.0), (1.0, 0.5)),
        (0.0, 2.5, 40.0),
        ((0.01, 100.0), (0.01, 2.0)),
        (0.01, 1.0),
    )
    for total, stop, (contract, point), reserve, (min_lot, max_lot), step in grid:
        entry = 20_000.0
        inputs: dict[str, Any] = {
            "total_risk_budget_usd": total,
            "entry_price": entry,
            "sl_price": entry - stop,
            "contract_size": contract,
            "execution_reserve_per_lot": reserve,
            "min_lot": min_lot,
            "max_lot": max_lot,
            "point_value": point,
            "lot_step": step,
        }
        lots = compute_lots_with_execution_reserve(
            total_risk_budget_usd=total,
            equity=100_000.0,
            risk_frac=0.01,
            entry_price=entry,
            sl_price=entry - stop,
            contract_size=contract,
            execution_reserve_per_lot=reserve,
            min_lot=min_lot,
            max_lot=max_lot,
            point_value=point,
            lot_step=step,
        )
        cases.append({"input": inputs, "expected_lots": float(lots)})
    return cases


def reserve_per_lot_cases() -> list[dict[str, Any]]:
    """Modeled execution reserve of one lot over slippage, commission, contract and point value."""
    cases: list[dict[str, Any]] = []
    for slippage, commission, contract, point in itertools.product(
        (0.0, 2.0), (0.0, 3.5), (1.0, 0.5), (1.0, 0.25)
    ):
        value = modeled_execution_reserve_usd(
            lots=1.0,
            slippage_points=slippage,
            commission_per_lot=commission,
            contract_size=contract,
            point_value=point,
        )
        cases.append(
            {
                "input": {
                    "lots": 1.0,
                    "slippage_points": slippage,
                    "commission_per_lot": commission,
                    "contract_size": contract,
                    "point_value": point,
                },
                "expected_reserve_usd": float(value),
            }
        )
    return cases


class _SizingStub(RiskRuntimeMixin):
    """Carries the attributes ``_compute_lots_for`` reads; every method called is the real one."""

    def __init__(self, **attributes: Any) -> None:
        self.__dict__.update(attributes)


def entry_sizing_cases() -> list[dict[str, Any]]:
    """The whole entry sizing chain of ``RiskRuntimeMixin._compute_lots_for`` over its inputs."""
    cases: list[dict[str, Any]] = []
    grid = itertools.product(
        ("dynamic", "fixed"),
        (10_000.0, 100_000.0),
        (0.002, 0.01),
        (100.0, 1_000.0),
        (50.0, 1e9),
        (("percent_equity", 0.01), ("fixed_usd", 1_000.0)),
        (10.0, 50.0),
        ((0.0, 0.0), (2.0, 3.5)),
    )
    for risk_mode, equity, risk_frac, fixed_risk, max_loss, (
        limit_mode,
        limit,
    ), stop, costs in grid:
        slippage, commission = costs
        entry = 20_000.0
        if limit_mode == "percent_equity":
            guardrails = FTMOGuardrails(
                limit_value_mode="percent_equity", risk_per_trade_limit_pct=limit
            )
        else:
            guardrails = FTMOGuardrails(limit_value_mode="fixed_usd", risk_per_trade_limit=limit)
        account = AccountState(initial_balance=100_000.0)
        account.equity = equity
        cost_model = SimpleNamespace(
            slippage_points=slippage, commission_per_lot=commission, point_value=1.0
        )
        stub = _SizingStub(
            repeated_payout_policy=False,
            risk_mode=risk_mode,
            fixed_risk_usd=fixed_risk,
            max_loss_per_trade_usd=max_loss,
            guardrails=guardrails,
            account=account,
            cost_model=cost_model,
            contract_size=1.0,
            min_lot=0.01,
            max_lot=100.0,
            lot_step=0.01,
        )
        requested = float(stub._risk_budget_usd(risk_frac))
        lots = float(stub._compute_lots_for(risk_frac, entry, entry - stop))
        cases.append(
            {
                "input": {
                    "risk_mode": risk_mode,
                    "equity": equity,
                    "risk_frac": risk_frac,
                    "fixed_risk_usd": fixed_risk,
                    "max_loss_per_trade_usd": max_loss,
                    "limit": {"mode": limit_mode, "value": limit},
                    "entry_price": entry,
                    "sl_price": entry - stop,
                    "slippage_points": slippage,
                    "commission_per_lot": commission,
                    "requested_risk_usd": requested,
                },
                "expected_lots": lots,
            }
        )
    return cases


def build_document() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": GENERATOR,
        "decode_cases": decode_cases(),
        "sizing_cases": sizing_cases(),
        "structure_cases": structure_cases(),
        "target_cases": target_cases(),
        "reserve_cases": reserve_cases(),
        "reserve_per_lot_cases": reserve_per_lot_cases(),
        "entry_sizing_cases": entry_sizing_cases(),
    }


def render(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


def main() -> int:
    FIXTURE_PATH.write_text(render(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
