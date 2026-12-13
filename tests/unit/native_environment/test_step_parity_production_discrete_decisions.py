"""Step-level parity of the native kernel with production ``TradingEnv`` on the full discrete decision space (D-110).

The discrete path decodes one of 20 categorical decisions per bar. The earlier bar-mode parity measured only one
decision (a long entry) and then holds. Here every episode draws decisions uniformly from all 20 indices, so opposing
entries, entries whose swing is not beyond the fill, the confirmed-swing stop trail, and the guard closes are all
exercised. Equity in cents is compared after every step, on the default guardrails and on configurations that trip the
daily loss, the maximum loss, the end-of-day drawdown and the intraday trailing drawdown.

The breach is judged on the decision bar's mark before the decision fills, as production does (D-111), so the step
of termination is compared as well as the equity before it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import simulation.environment.native_facade as facade
from simulation.environment.env import TradingEnv
from tests.unit.simulation.test_environment.test_trading_env_golden_traces import _make_features
from trading.execution import CostModel

pytest.importorskip("qrl_native")

BARS = 60
STEPS = BARS - 12
COST = CostModel(
    spread_points=0.0, slippage_points=0.0, commission_per_lot=0.0, point_value=1.0, point_size=1.0
)
DEFAULT_GUARD: dict[str, object] = {}
BREACH_GUARDS: dict[str, dict[str, object]] = {
    "daily_loss": {
        "daily_loss_limit_pct": 0.002,
        "soft_daily_loss_limit_pct": 0.002,
        "max_loss_limit_initial_pct": 0.5,
        "soft_max_loss_limit_initial_pct": 0.5,
    },
    "max_loss": {
        "daily_loss_limit_pct": 0.5,
        "soft_daily_loss_limit_pct": 0.5,
        "max_loss_limit_initial_pct": 0.003,
        "soft_max_loss_limit_initial_pct": 0.003,
    },
    "eod_drawdown": {
        "daily_loss_limit_pct": 0.5,
        "soft_daily_loss_limit_pct": 0.5,
        "max_loss_limit_initial_pct": 0.003,
        "soft_max_loss_limit_initial_pct": 0.003,
        "max_drawdown_mode": "eod",
    },
    "intraday_trailing": {
        "daily_loss_limit_pct": 0.5,
        "soft_daily_loss_limit_pct": 0.5,
        "max_loss_limit_initial_pct": 0.5,
        "soft_max_loss_limit_initial_pct": 0.5,
        "max_drawdown_mode": "intraday_trailing",
        "trailing_dd_limit": 0.003,
    },
}


def _bars_and_features(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2025-01-06 14:30", periods=BARS, freq="1min", tz="UTC")
    close = 20_000.0 + rng.integers(-6, 7, BARS).cumsum().astype(float)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 3.0,
            "low": close - 3.0,
            "close": close,
            "spread": 0.0,
            "session_id": 0,
            "session": "ny",
            "tickvol": 50,
            "volume": 2000,
            "vol": 0,
            "gap_flag": False,
        },
        index=index,
    )
    features = _make_features(bars)
    features["atr_5"] = 2.0
    features["close"] = close
    features["last_swing_low"] = close - 4.0
    features["last_swing_high"] = close + 4.0
    return bars, features


def _env(
    native: bool, bars: pd.DataFrame, features: pd.DataFrame, guard: dict[str, object]
) -> TradingEnv:
    return TradingEnv(
        bars=bars,
        features=features,
        obs_window=10,
        initial_balance=100_000.0,
        episodic=True,
        use_sweep_reward=False,
        cost_model=COST,
        tick_execution_required=False,
        allow_ema_exit=False,
        guardrail_kwargs=guard,
        native_environment=native,
    )


def _run(
    seed: int, guard: dict[str, object]
) -> tuple[list[tuple[int, int, int]], tuple[int, bool, bool]]:
    """Mismatched steps and the first termination of either side (step, production done, native done)."""
    bars, features = _bars_and_features(seed)
    reference = _env(False, bars, features, guard)
    native = _env(True, bars, features, guard)
    reference.reset(seed=seed)
    native.reset(seed=seed)
    actions = np.random.default_rng(seed + 7).integers(0, 20, size=STEPS)
    mismatches: list[tuple[int, int, int]] = []
    for step, action in enumerate(actions):
        _, _, done_py, trunc_py, info_py = reference.step(int(action))
        _, _, done_native, trunc_native, info_native = native.step(int(action))
        py_cents = round(float(info_py["equity"]) * 100)
        native_cents = int(info_native["equity_cents"])
        if py_cents != native_cents:
            mismatches.append((step, py_cents, native_cents))
        if done_py or trunc_py or done_native or trunc_native:
            return mismatches, (step, bool(done_py or trunc_py), bool(done_native or trunc_native))
    return mismatches, (len(actions), False, False)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_default_guards_equity_matches_production_over_all_discrete_decisions(seed: int) -> None:
    mismatches, _ = _run(seed, DEFAULT_GUARD)
    assert mismatches == []


@pytest.mark.parametrize("guard_name", sorted(BREACH_GUARDS))
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_breach_guards_equity_and_termination_match_production(guard_name: str, seed: int) -> None:
    mismatches, (step, py_done, native_done) = _run(seed, BREACH_GUARDS[guard_name])
    assert mismatches == []
    assert py_done == native_done, f"termination differs at step {step}"


def test_discrete_probe_uses_the_facade_without_refusal() -> None:
    """The discrete path is not refused by name for the default guardrails (the facade names no discrete feature)."""
    bars, features = _bars_and_features(1)
    assert facade.refusals(_env(False, bars, features, DEFAULT_GUARD)) == []
