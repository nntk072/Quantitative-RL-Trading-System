"""Cost stress on the native environment: raising costs lowers equity on the same fixed-action tape."""

from __future__ import annotations

from typing import Any

import pytest

from evaluation.ledger.cost_stress import cost_stressed_spec
from tests.unit.native_environment.env_differential_cases import build_cases
from tests.unit.native_environment.test_native_binding_differential import REFUSED, _make

qrl_native = pytest.importorskip("qrl_native")
CASES = [case for case in build_cases() if case["actions"]]


def _replay(case: dict[str, Any], spec: dict[str, Any]) -> float | None:
    env = _make(case | {"spec": spec}, diagnostics="benchmark")
    env.reset(case["seed"])
    equity: float | None = None
    for action in case["actions"]:
        try:
            step = env.step(action)
        except REFUSED:
            return None
        equity = float(step["equity_cents"])
        if step["terminated"] or step["truncated"]:
            break
    return equity


def test_stress_only_changes_the_cost_fields_and_never_mutates_the_input() -> None:
    spec = CASES[0]["spec"]
    before = repr(spec)
    stressed = cost_stressed_spec(spec, commission_multiplier=2.0, extra_slippage_ticks=3)

    assert repr(spec) == before
    assert (
        stressed["execution"]["commission_cents_per_lot"]
        == 2 * spec["execution"]["commission_cents_per_lot"]
    )
    assert stressed["execution"]["market_slippage_ticks"] == (
        spec["execution"]["market_slippage_ticks"] + 3
    )
    assert {k: v for k, v in stressed.items() if k != "execution"} == {
        k: v for k, v in spec.items() if k != "execution"
    }


def test_cost_stress_refuses_to_reduce_costs() -> None:
    with pytest.raises(ValueError, match="only raise costs"):
        cost_stressed_spec(CASES[0]["spec"], commission_multiplier=0.5)
    with pytest.raises(ValueError, match="only raise costs"):
        cost_stressed_spec(CASES[0]["spec"], extra_slippage_ticks=-1)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_raising_costs_never_raises_equity_on_the_same_tape(case: dict[str, Any]) -> None:
    base = _replay(case, case["spec"])
    stressed = _replay(
        case, cost_stressed_spec(case["spec"], commission_multiplier=3.0, extra_slippage_ticks=2)
    )
    if base is None or stressed is None:
        pytest.skip("the tape is refused under one of the specs; equity is not comparable")
    assert stressed <= base
