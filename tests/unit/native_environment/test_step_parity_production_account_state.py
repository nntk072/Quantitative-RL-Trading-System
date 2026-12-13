"""Step-level parity of the account coordinates of the native kernel with production ``TradingEnv``.

Two account schemas are compared coordinate by coordinate on the explicit trade-setup path (D-101), with the entry-decoding
refusal set aside for the measurement:

- ``account-state-v1``: six coordinates, including the distance from the entry to the active stop. Production reads the
  live stop (``position.sl_price``), which the exit guard moves to breakeven and trailing levels.
- ``account-state-v2`` (``account_state_v2``, ``decisioning/observations.py``): 28 normalized coordinates. Production holds
  one target per trade on this path, right-aligned into the third take-profit slot; the probe asserts that.

Non-vacuity for v2: across the seeds production must hold open positions with a nonzero age, and in breakeven and
trailing stop modes, so the position coordinates are exercised rather than zero.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import simulation.environment.native_facade as facade
from simulation.environment.env import TradingEnv
from tests.unit.native_environment.test_step_parity_production_bar_mode import BARS, COST, _bars
from tests.unit.native_environment.test_step_parity_production_stop_modes import (
    EOD_RISK,
    _explicit_actions,
    _features,
    _ReferenceStrategy,
)

pytest.importorskip("qrl_native")

SEEDS = list(range(1, 9))
SCHEMAS = [("account-state-v1", 6), ("account-state-v2", 28)]
AGE_INDEX = 13
DIRECTION_INDEX = 1
# The stop-mode one-hot (fixed, breakeven, trailing) starts at 20 in account-state-v2.
BREAKEVEN_INDEX = 21
TRAILING_INDEX = 22


def _env(native: bool, bars, features, schema: str) -> TradingEnv:
    return TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        initial_balance=100_000.0,
        episodic=True,
        use_sweep_reward=False,
        cost_model=COST,
        tick_execution_required=False,
        allow_ema_exit=False,
        open_manipulation_bars=0,
        block_overnight=False,
        max_episode_steps=BARS,
        native_environment=native,
        strategy_actions=True,
        trade_setup_actions=True,
        agent_entry_execution=True,
        allow_agent_sl_mode=True,
        strategy=_ReferenceStrategy(),
        eod_risk=EOD_RISK,
        observation_schema_version=schema,
        observation_age_scale_bars=60.0,
    )


def _run(
    monkeypatch: pytest.MonkeyPatch, seed: int, schema: str, width: int
) -> list[np.ndarray[Any, Any]]:
    """Account-vector parity per step for one seed; returns the production account vectors on the way."""
    bars = _bars(seed)
    features = _features(bars)
    reference = _env(False, bars, features, schema)
    original = facade.refusals
    monkeypatch.setattr(
        facade,
        "refusals",
        lambda env: [name for name in original(env) if name != facade.ENTRY_DECODING],
    )
    try:
        native = _env(True, bars, features, schema)
    finally:
        monkeypatch.setattr(facade, "refusals", original)
    reference.reset(seed=seed)
    native.reset(seed=seed)
    vectors: list[np.ndarray[Any, Any]] = []
    for step, action in enumerate(_explicit_actions(seed)):
        obs_py, _, done_py, trunc_py, info_py = reference.step(action)
        obs_native, _, done_native, trunc_native, info_native = native.step(action)
        assert round(float(info_py["equity"]) * 100) == int(info_native["equity_cents"]), (
            f"seed {seed} step {step}"
        )
        position = reference.position
        if position is not None and width == 28:
            # One leg, right-aligned into the third take-profit slot (`opening.py`, the single-target fallback).
            assert (
                getattr(position, "tp1_price", None) is None
                and getattr(position, "tp2_price", None) is None
            ), (
                f"seed {seed} step {step}: production holds more than one target; v2 is ported on one target"
            )
        expected = np.asarray(obs_py["account"], dtype=np.float64)
        actual = np.asarray(obs_native["account"], dtype=np.float64)
        assert expected.shape == (width,), (
            f"seed {seed} step {step}: production width {expected.shape}"
        )
        np.testing.assert_allclose(
            actual, expected, rtol=1e-6, atol=1e-6, err_msg=f"seed {seed} step {step} {schema}"
        )
        vectors.append(expected)
        if done_py or trunc_py or done_native or trunc_native:
            break
    return vectors


@pytest.mark.parametrize(("schema", "width"), SCHEMAS, ids=["v1", "v2"])
@pytest.mark.parametrize("seed", SEEDS)
def test_account_coordinates_match_production_step_by_step(
    monkeypatch: pytest.MonkeyPatch, seed: int, schema: str, width: int
) -> None:
    _run(monkeypatch, seed, schema, width)


def test_account_state_v2_position_coordinates_are_exercised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The v2 probe is not vacuous: open positions carry a nonzero age, and breakeven and trailing are held."""
    vectors = [
        vector for seed in SEEDS for vector in _run(monkeypatch, seed, "account-state-v2", 28)
    ]
    open_positions = [vector for vector in vectors if vector[DIRECTION_INDEX] != 0.0]
    assert open_positions, "production never held a position; the probe exercised nothing"
    assert any(vector[AGE_INDEX] > 0.0 for vector in open_positions), (
        "no open position with a nonzero age"
    )
    assert any(vector[BREAKEVEN_INDEX] == 1.0 for vector in open_positions), "no breakeven position"
    assert any(vector[TRAILING_INDEX] == 1.0 for vector in open_positions), "no trailing position"


def test_account_state_v2_refuses_multi_target_ladders_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """v2 is ported on the trade-setup path (one explicit target); a target ladder is refused by name.

    The entry-decoding refusal is set aside, as in the probes, so the account-schema refusal is the one that names it.
    """
    bars = _bars(1)
    features = _features(bars)
    original = facade.refusals
    monkeypatch.setattr(
        facade,
        "refusals",
        lambda env: [name for name in original(env) if name != facade.ENTRY_DECODING],
    )
    with pytest.raises(NotImplementedError, match="trade-setup path"):
        TradingEnv(
            bars=bars,
            features=features,
            obs_window=1,
            initial_balance=100_000.0,
            episodic=True,
            use_sweep_reward=False,
            cost_model=COST,
            tick_execution_required=False,
            allow_ema_exit=False,
            open_manipulation_bars=0,
            block_overnight=False,
            max_episode_steps=BARS,
            native_environment=True,
            strategy_actions=True,
            strategy=_ReferenceStrategy(),
            eod_risk=EOD_RISK,
            observation_schema_version="account-state-v2",
        )
