"""Entry sizing: the native port returns the Python reference's lots and reserve on a fixed grid.

The grid covers budgets, stop distances, contract sizes, reserves, lot bounds and lot steps. Only
finite inputs are compared; the native port refuses non-finite input where Python would propagate
NaN.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator
from typing import Any

import pytest

qrl_native = pytest.importorskip("qrl_native")

from trading.risk.execution_reserve import modeled_execution_reserve_usd  # noqa: E402
from trading.risk.sizing import compute_lots_with_execution_reserve  # noqa: E402

BUDGETS = [0.0, 0.005, 0.5, 25.0, 100.0, 1_000.0]
STOPS = [(100.0, 99.0), (100.0, 99.5), (2000.0, 1995.0), (50.0, 50.0), (50.0, 60.0)]
CONTRACTS = [1.0, 100.0]
RESERVES = [0.0, 1.0, 12.5]
LOTS = [(0.01, 100.0), (0.1, 5.0)]
STEPS = [0.01, 0.1]


def _grid() -> Iterator[tuple[Any, ...]]:
    for budget, (entry, sl), contract, reserve, (lo, hi), step in itertools.product(
        BUDGETS, STOPS, CONTRACTS, RESERVES, LOTS, STEPS
    ):
        yield budget, entry, sl, contract, reserve, lo, hi, step


@pytest.mark.parametrize("case", list(_grid()))
def test_native_sizing_matches_the_python_reference(case) -> None:
    budget, entry, sl, contract, reserve, lo, hi, step = case
    want = compute_lots_with_execution_reserve(
        total_risk_budget_usd=budget,
        equity=10_000.0,
        risk_frac=0.01,
        entry_price=entry,
        sl_price=sl,
        contract_size=contract,
        execution_reserve_per_lot=reserve,
        min_lot=lo,
        max_lot=hi,
        point_value=1.0,
        lot_step=step,
    )
    got = qrl_native.size_entry_lots(budget, entry, sl, contract, reserve, lo, hi, 1.0, step)
    assert math.isclose(got, want, rel_tol=1e-12, abs_tol=0.0), (case, got, want)


@pytest.mark.parametrize(
    ("lots", "slippage", "commission", "contract"),
    [(0.0, 2.0, 3.5, 100.0), (1.0, 0.0, 0.0, 1.0), (2.5, 1.5, 4.0, 100.0), (-3.0, 2.0, 3.5, 100.0)],
)
def test_native_reserve_matches_the_python_reserve(lots, slippage, commission, contract) -> None:
    want = modeled_execution_reserve_usd(
        lots=lots,
        slippage_points=slippage,
        commission_per_lot=commission,
        contract_size=contract,
        point_value=1.0,
    )
    got = qrl_native.modeled_reserve_usd(lots, slippage, commission, contract, 1.0)
    assert math.isclose(got, want, rel_tol=1e-12, abs_tol=0.0)


def test_non_finite_or_bad_lot_step_is_refused_natively() -> None:
    with pytest.raises(ValueError, match="finite"):
        qrl_native.size_entry_lots(float("nan"), 100.0, 99.0, 1.0, 0.0, 0.01, 100.0, 1.0, 0.01)
    with pytest.raises(ValueError, match="lot_step"):
        qrl_native.size_entry_lots(100.0, 100.0, 99.0, 1.0, 0.0, 0.01, 100.0, 1.0, 0.0)
