"""Step-level parity of the native kernel with production ``TradingEnv`` on the strategy action path (D-101).

The strategy schema (``strategy_actions``) decodes an intensity, a stop, a risk, a target and an exit into a direction
and a placed order from the strategy's context side. Each episode here offers a context side per decision, drawn from
both sides, so entries, reversals (an opposing position closed at the next open before the entry places) and entries
rejected at their market fill are all exercised. Equity in cents is compared after every step.

The facade still refuses ``entry_decoding`` for callers; this measurement sets that refusal aside (see D-101). The
stop mode is the production default (``fixed``); breakeven and trailing stop modes stay refused by name.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

import simulation.environment.native_facade as facade
from simulation.environment.env import TradingEnv
from tests.unit.native_environment.test_step_parity_production_bar_mode import (
    BARS,
    COST,
    _bars,
    _SwingStrategy,
    _trade_setup_features,
)

pytest.importorskip("qrl_native")

SEEDS = list(range(1, 13))


class _ContextStrategy(_SwingStrategy):
    """A swing strategy whose context side is set per decision (the production hook ``context_direction``)."""

    def __init__(self) -> None:
        self.side = 1

    def context_direction(self, row: pd.Series) -> int:  # noqa: ARG002
        return self.side


def _env(
    native: bool, bars: pd.DataFrame, features: pd.DataFrame, strategy: _ContextStrategy
) -> TradingEnv:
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
    )


def _actions(seed: int) -> list[tuple[int, np.ndarray[Any, Any]]]:
    """Per decision: the context side (+1 or -1) and a strong intensity alternating by step, a random stop, risk and
    target, and a structural exit.
    """
    rng = np.random.default_rng(seed + 500)
    steps = []
    for step in range(BARS - 3):
        values = rng.uniform(-1, 1, size=5).astype(np.float32)
        side = 1 if rng.random() < 0.5 else -1
        values[0] = 1.0 if (seed + step) % 2 == 0 else -1.0  # intensity: a decided direction
        values[4] = -1.0  # exit: structural
        steps.append((side, values))
    return steps


@pytest.mark.parametrize("seed", SEEDS)
def test_strategy_action_equity_matches_production_step_by_step(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    bars = _bars(seed)
    features = _trade_setup_features(bars)
    reference_strategy = _ContextStrategy()
    native_strategy = _ContextStrategy()
    reference = _env(False, bars, features, reference_strategy)
    original = facade.refusals
    monkeypatch.setattr(
        facade,
        "refusals",
        lambda env: [name for name in original(env) if name != facade.ENTRY_DECODING],
    )
    try:
        native = _env(True, bars, features, native_strategy)
    finally:
        monkeypatch.setattr(facade, "refusals", original)
    reference.reset(seed=seed)
    native.reset(seed=seed)
    for step, (side, action) in enumerate(_actions(seed)):
        reference_strategy.side = side
        native_strategy.side = side
        _, _, done_py, trunc_py, info_py = reference.step(action)
        _, _, done_native, trunc_native, info_native = native.step(action)
        assert round(float(info_py["equity"]) * 100) == int(info_native["equity_cents"]), (
            f"step {step}"
        )
        if done_py or trunc_py or done_native or trunc_native:
            break
