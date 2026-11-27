"""Parity of the native Discrete(20) decoder and lot sizing with the Python reference (NATIVE-ENVIRONMENT item 1).

The committed fixture ``native/environment/fixtures/intent_v1.json`` must be exactly what
``intent_cases.build_document()`` produces from the Python functions today. The Rust differential
test replays the same fixture. The two divergences from the Python reference are pinned here so
they stay recorded rather than hidden:

- an action index outside ``0..=19`` decodes to hold in Python and is refused by the native decoder;
- a zero contract size raises ``ZeroDivisionError`` in Python and is refused by the native sizing.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from simulation.environment.action_runtime import ActionDecodingMixin
from tests.unit.native_environment.intent_cases import FIXTURE_PATH, build_document, render
from trading.risk.sizing import compute_lots

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_committed_fixture_matches_the_python_reference() -> None:
    committed = (REPO_ROOT / FIXTURE_PATH).read_text(encoding="utf-8")
    assert committed == render(build_document()), (
        "native/environment/fixtures/intent_v1.json is stale; run "
        "python -m tests.unit.native_environment.intent_cases"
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
