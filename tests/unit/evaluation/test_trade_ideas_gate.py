from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from evaluation.trade_ideas.gate import cell_gate, net_r


def _table(rows: list[dict[str, object]]) -> pd.DataFrame:
    base: dict[str, object] = {
        "year": 2025,
        "setup_family": "po3",
        "source_timeframe": "M5",
        "direction": "long",
        "stop_points": 10.0,
        "near_gross": 2.0,
        "cost": 1.0,
        "missing": np.nan,
        "entry_raw": 2.0,
    }
    return pd.DataFrame([{**base, **row} for row in rows])


def test_net_r_follows_the_tick_convention() -> None:
    gross, stop, cost = pd.Series([2.0]), pd.Series([10.0]), pd.Series([1.0])
    assert net_r(gross, stop, cost, 1.0).iloc[0] == pytest.approx(19 / 10.5)
    assert net_r(gross, stop, cost, 1.5).iloc[0] == pytest.approx(18.5 / 10.75)


def test_refused_missing_and_other_year_trades_are_left_out() -> None:
    table = _table([{}, {"entry_raw": 6.0}, {"missing": 1.0, "cost": np.nan}, {"year": 2026}])
    cells, _ = cell_gate(
        {"swing": table},
        year=2025,
        max_entry_points=5.0,
        min_cell_n=1,
        stress_multiplier=1.5,
    )
    assert cells["n"].tolist() == [1]


def test_cell_passes_only_with_enough_trades_and_the_stress_cost_holds() -> None:
    rows: list[dict[str, Any]] = (
        [{"setup_family": "po3"}] * 200  # passes: net R positive at 1x and at 1.5x
        + [{"setup_family": "fvg_retest"}] * 199  # too few trades
        + [{"setup_family": "order_block", "near_gross": 0.1}] * 200  # net R exactly 0 at 1x
        + [{"setup_family": "ifvg_retest", "near_gross": 0.12}]
        * 200  # 1.2 points gross: positive at 1x, negative at 1.5x
    )
    cells, verdict = cell_gate(
        {"swing": _table(rows)},
        year=2025,
        max_entry_points=5.0,
        min_cell_n=200,
        stress_multiplier=1.5,
    )
    assert verdict["verdict"] == "PASS"
    assert cells.set_index("setup_family")["pass"].to_dict() == {
        "po3": True,
        "fvg_retest": False,
        "order_block": False,
        "ifvg_retest": False,
    }
