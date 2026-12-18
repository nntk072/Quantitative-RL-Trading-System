"""Parity of the native Discrete(20) decoder and lot sizing with the Python reference (NATIVE-ENVIRONMENT item 1).

The committed fixture ``tests/fixtures/parity/native/environment/intent_v1.json`` must be exactly what
``intent_cases.build_document()`` produces from the Python functions today. The Rust differential
test replays the same fixture. The two divergences from the Python reference are pinned here so
they stay recorded rather than hidden:

- an action index outside ``0..=19`` decodes to hold in Python and is refused by the native decoder;
- a zero contract size raises ``ZeroDivisionError`` in Python and is refused by the native sizing;
- a non-finite structural level or entry is returned as NaN by Python and is refused natively;
- a zero contract size or point value in the execution-reserve sizing returns ``0.0`` in Python
  (the stop risk is zero) and is refused natively.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from simulation.environment.actions.decoding import ActionDecodingMixin
from tests.integration.parity.intent_cases import FIXTURE_PATH, build_document, render
from trading.risk.sizing import (
    compute_lots,
    compute_lots_with_execution_reserve,
    compute_sl_tp_from_structure,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_committed_fixture_matches_the_python_reference() -> None:
    committed = (REPO_ROOT / FIXTURE_PATH).read_text(encoding="utf-8")
    assert committed == render(build_document()), (
        "tests/fixtures/parity/native/environment/intent_v1.json is stale; run "
        "python -m tests.integration.parity.intent_cases"
    )


def test_fixture_covers_all_actions_and_the_full_sizing_grid() -> None:
    document = json.loads((REPO_ROOT / FIXTURE_PATH).read_text(encoding="utf-8"))
    assert sorted({case["action"] for case in document["decode_cases"]}) == list(range(20))
    assert len(document["sizing_cases"]) == 288


def test_hold_and_direction_blocks_match_the_declared_layout() -> None:
    stub: Any = SimpleNamespace(risk_frac_range=(0.002, 0.01), rr_ratio_range=(1.0, 3.0))
    direction_of = {
        action: ActionDecodingMixin._decode_discrete_action(stub, action)[0] for action in range(20)
    }
    assert direction_of[0] == 0 and direction_of[19] == 0
    assert all(direction_of[action] == 1 for action in range(1, 10))
    assert all(direction_of[action] == -1 for action in range(10, 19))


def test_out_of_range_action_decodes_to_hold_in_python_and_is_refused_natively() -> None:
    """Pinned divergence: Python maps index 20 to hold; the native decoder refuses it."""
    stub: Any = SimpleNamespace(risk_frac_range=(0.002, 0.01), rr_ratio_range=(1.0, 3.0))
    assert ActionDecodingMixin._decode_discrete_action(stub, 20)[0] == 0


def test_zero_contract_size_raises_in_python_and_is_refused_natively() -> None:
    """Pinned divergence: Python divides by zero; the native sizing refuses the input."""
    with pytest.raises(ZeroDivisionError):
        compute_lots(
            equity=100_000.0,
            risk_frac=0.01,
            entry_price=20_000.0,
            sl_price=19_990.0,
            contract_size=0.0,
        )


def test_fixture_covers_the_structure_target_reserve_and_sizing_chain() -> None:
    document = json.loads((REPO_ROOT / FIXTURE_PATH).read_text(encoding="utf-8"))
    structure = document["structure_cases"]
    assert any("refused" in case["expected"] for case in structure)
    assert any("stop" in case["expected"] for case in structure)
    targets = document["target_cases"]
    assert {case["input"]["mode"] for case in targets} == {
        "rr",
        "buyside_liquidity",
        "sellside_liquidity",
        "previous_day_high_low",
    }
    assert any("refused" in case["expected"] for case in targets)
    assert any("target" in case["expected"] for case in targets)
    chain = document["entry_sizing_cases"]
    assert {case["input"]["limit"]["mode"] for case in chain} == {"percent_equity", "fixed_usd"}
    # The per-trade ceilings bind in some cases and not in others.
    binding = [
        case
        for case in chain
        if min(
            case["input"]["max_loss_per_trade_usd"],
            case["input"]["limit"]["value"]
            if case["input"]["limit"]["mode"] == "fixed_usd"
            else case["input"]["limit"]["value"] * case["input"]["equity"],
        )
        < case["input"]["requested_risk_usd"]
    ]
    assert 0 < len(binding) < len(chain)


def test_structure_with_a_non_finite_level_is_nan_in_python_and_refused_natively() -> None:
    """Pinned divergence: Python returns NaN without raising; the native geometry refuses it."""
    stop, target = compute_sl_tp_from_structure(
        direction=1,
        entry_price=100.0,
        structure_level=float("nan"),
        rr_ratio=2.0,
        buffer_pts=0.0,
    )
    assert math.isnan(stop) and math.isnan(target)


def test_zero_contract_size_in_reserve_sizing_returns_zero_in_python() -> None:
    """Pinned divergence: Python returns 0.0 (zero stop risk); the native sizing refuses."""
    lots = compute_lots_with_execution_reserve(
        total_risk_budget_usd=100.0,
        equity=100_000.0,
        risk_frac=0.01,
        entry_price=20_000.0,
        sl_price=19_990.0,
        contract_size=0.0,
        execution_reserve_per_lot=0.0,
        point_value=1.0,
    )
    assert lots == 0.0
