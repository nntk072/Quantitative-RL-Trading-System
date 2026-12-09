"""Step-level reward and equity parity of the native kernel with production ``TradingEnv`` for each reward mode.

The kernel scores every transition with the reward of the environment's ``reward_mode``: ``survival`` (path outcome at
the boundary), ``pnl`` and ``rr`` (realized PnL or R-multiples with the band penalties), ``equity_log_growth``,
``equity_delta_r`` and ``dsr``. Earlier step-parity files compared equity only, so a reward that drifted while the
account matched would pass. This file compares the per-step reward and the equity in cents on the trade-setup strategy
path (D-101), with the entry-decoding refusal set aside for the measurement.

Non-vacuity: across the seeds each mode must produce a nonzero reward, so the comparison is not an all-zero match.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import simulation.environment.native_facade as facade
from simulation.environment.env import TradingEnv
from tests.unit.native_environment.test_step_parity_production_bar_mode import (
    BARS,
    COST,
    _bars,
    _trade_setup_features,
)
from tests.unit.native_environment.test_step_parity_production_strategy_actions import (
    _actions,
    _ContextStrategy,
)

pytest.importorskip("qrl_native")

SEEDS = list(range(1, 9))
MODES = ["survival", "pnl", "rr", "equity_log_growth", "equity_delta_r", "dsr"]
# ``equity_delta_r`` is defined in account risk units only: it needs the fixed-risk sizing mode.
MODE_CONFIG: dict[str, dict[str, Any]] = {
    "equity_delta_r": {"risk_mode": "fixed", "fixed_risk_usd": 100.0}
}
# Survival scores only the path outcome at the boundary. These episodes neither breach nor complete the data split,
# so every step scores zero and the non-vacuity check does not apply to it (D-118).
NON_VACUOUS_MODES = [mode for mode in MODES if mode != "survival"]


def _env(native: bool, bars, features, mode: str, strategy: _ContextStrategy) -> TradingEnv:
    return TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        strategy_actions=True,
        allow_agent_sl_mode=False,
        open_manipulation_bars=0,
        block_overnight=False,
        max_episode_steps=BARS,
        episodic=True,
        use_sweep_reward=False,
        cost_model=COST,
        tick_execution_required=False,
        allow_ema_exit=False,
        strategy=strategy,
        native_environment=native,
        reward_mode=mode,
        **MODE_CONFIG.get(mode, {}),
    )


def _run(monkeypatch: pytest.MonkeyPatch, seed: int, mode: str) -> list[tuple[float, float]]:
    """Per step: production reward, native reward. Equity in cents is asserted on the way."""
    bars = _bars(seed)
    features = _trade_setup_features(bars)
    reference_strategy = _ContextStrategy()
    native_strategy = _ContextStrategy()
    reference = _env(False, bars, features, mode, reference_strategy)
    original = facade.refusals
    monkeypatch.setattr(
        facade,
        "refusals",
        lambda env: [name for name in original(env) if name != facade.ENTRY_DECODING],
    )
    try:
        native = _env(True, bars, features, mode, native_strategy)
    finally:
        monkeypatch.setattr(facade, "refusals", original)
    reference.reset(seed=seed)
    native.reset(seed=seed)
    pairs: list[tuple[float, float]] = []
    for step, (side, action) in enumerate(_actions(seed)):
        reference_strategy.side = side
        native_strategy.side = side
        _, reward_py, done_py, trunc_py, info_py = reference.step(action)
        _, reward_native, done_native, trunc_native, info_native = native.step(action)
        assert round(float(info_py["equity"]) * 100) == int(info_native["equity_cents"]), (
            f"seed {seed} step {step}"
        )
        pairs.append((float(reward_py), float(reward_native)))
        if done_py or trunc_py or done_native or trunc_native:
            break
    return pairs


def _cases() -> list[Any]:
    return [pytest.param(seed, mode, id=f"{seed}-{mode}") for mode in MODES for seed in SEEDS]


@pytest.mark.parametrize(("seed", "mode"), list(_cases()))
def test_reward_and_equity_match_production_step_by_step(
    monkeypatch: pytest.MonkeyPatch, seed: int, mode: str
) -> None:
    for step, (reward_py, reward_native) in enumerate(_run(monkeypatch, seed, mode)):
        np.testing.assert_allclose(
            reward_native,
            reward_py,
            rtol=1e-9,
            atol=1e-12,
            err_msg=f"{mode} seed {seed} step {step} reward",
        )


@pytest.mark.parametrize("mode", NON_VACUOUS_MODES)
def test_reward_mode_is_exercised_across_seeds(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """The comparison is not an all-zero match: the mode scores nonzero rewards across the seeds."""
    rewards = [
        reward for seed in SEEDS for pair in _run(monkeypatch, seed, mode) for reward in pair
    ]
    assert any(abs(value) > 1e-12 for value in rewards), (
        f"{mode} scored zero on every step; the probe is vacuous"
    )
