"""Policy sizing: native lots equal the Python environment's ``_compute_lots_for`` in each mode.

The Python environment is built from the integration scenario and reset, so its account, cost model
and guardrails are the real ones. The native function receives those values explicitly, as the
engine would.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

qrl_native = pytest.importorskip("qrl_native")

from tests.integration.backtest.test_v1_tables_from_simulator import _scenario  # noqa: E402


def _env(risk_mode: str, **overrides: Any) -> Any:
    from simulation.environment.env import TradingEnv
    from trading.execution import CostModel

    scenario = _scenario()
    bars = scenario["bars"]
    features = scenario["features"]
    cost_model = CostModel(spread_points=0.0, point_size=0.25, commission_per_lot=3.5)
    options = dict(
        bars=bars,
        features=features,
        obs_window=1,
        cost_model=cost_model,
        risk_mode=risk_mode,
        fixed_risk_usd=250.0,
        risk_band_max_usd=400.0,
        risk_frac_range=(0.005, 0.02),
        max_loss_per_trade_usd=120.0,
    )
    options |= overrides
    env = TradingEnv(**options)
    env.reset(seed=7)
    return env


@pytest.mark.parametrize("risk_mode", ["fixed", "dollar_band", "dynamic"])
@pytest.mark.parametrize("risk_frac", [0.005, 0.01, 0.02])
@pytest.mark.parametrize(
    ("entry", "sl"), [(20_000.0, 19_990.0), (20_000.0, 19_996.5), (20_000.0, 19_950.0)]
)
def test_native_policy_sizing_matches_the_python_environment(
    risk_mode: str, risk_frac: float, entry: float, sl: float
) -> None:
    env = _env(risk_mode)
    want = env._compute_lots_for(risk_frac, entry, sl)
    guardrail = float(env.guardrails.risk_per_trade_limit_for(env.account))
    got = qrl_native.size_entry_for_policy(
        risk_mode,
        risk_frac,
        float(env.account.equity),
        float(env.fixed_risk_usd),
        float(env.risk_band_max_usd),
        float(env.risk_frac_range[0]),
        float(env.risk_frac_range[1]),
        float(env.max_loss_per_trade_usd),
        guardrail,
        entry,
        sl,
        float(env.contract_size),
        float(env.cost_model.slippage_points),
        float(env.cost_model.commission_per_lot),
        float(env.cost_model.point_value),
        float(env.min_lot),
        float(env.max_lot),
        float(env.lot_step),
    )
    assert math.isclose(got, want, rel_tol=1e-12, abs_tol=0.0), (
        risk_mode,
        risk_frac,
        entry,
        sl,
        got,
        want,
    )


def test_the_parity_grid_is_not_trivially_zero() -> None:
    lots = [
        _env(mode).__class__ and _env(mode)._compute_lots_for(0.01, 20_000.0, 19_990.0)
        for mode in ("fixed", "dollar_band", "dynamic")
    ]
    assert all(value > 0.0 for value in lots), lots
