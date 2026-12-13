"""Observation parity of the native environment with production ``TradingEnv`` on the candidate-geometry block (D-102).

The candidate-geometry observation (``candidate_ids``, the geometry features and the eligibility mask) and the
trade-setup mask are read from the environment at the decision index. Each episode drives the trade-setup action
schema with a candidate drawn from a small set (or no trade), market entries, and random stop and target. The candidate
arrays of the native observation are compared with the production observation after every step, and equity in cents
as well, so an observation that matches while the account diverges is caught.

The facade still refuses ``entry_decoding`` for callers; this measurement sets that refusal aside (see D-101, D-102).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

import simulation.environment.native_facade as facade
from decisioning.trade_setup import (
    NO_TRADE_ID,
    build_trade_setup_action_schema,
    trade_setup_candidate_id,
    trade_setup_center,
)
from simulation.environment.env import TradingEnv
from tests.unit.native_environment.test_step_parity_production_bar_mode import (
    BARS,
    COST,
    _bars,
    _SwingStrategy,
    _trade_setup_features,
)

pytest.importorskip("qrl_native")

SEEDS = [3, 13, 21, 34]
STEPS = (
    BARS - 3
)  # the kernel closes the episode at the last bar; production's final step is not compared
CANDIDATES = [
    NO_TRADE_ID,
    trade_setup_candidate_id("fvg_retest", "M1", 1),
    trade_setup_candidate_id("fvg_retest", "M1", -1),
]
OBSERVATION_PREFIXES = ("candidate_", "trade_setup_")


def _features(bars: pd.DataFrame) -> pd.DataFrame:
    """Trade-setup features with an FVG source zone on each side and swing levels that place a valid stop and target.

    The shared fixture has no zone bounds and no idea gate for the zone builder, so no candidate is eligible; this
    adds them so the candidate block carries real geometry.
    """
    features = _trade_setup_features(bars)
    close = bars["close"].to_numpy(dtype=float)
    for side, sign in (("bull", -1.0), ("bear", 1.0)):
        features[f"M1_fvg_{side}_active"] = 1.0
        features[f"M1_fvg_{side}_low"] = close + sign * 3.0 - 1.0
        features[f"M1_fvg_{side}_high"] = close + sign * 3.0 + 1.0
        features[f"fvg_retest_{side}"] = 1.0
    features["entry_idea_fvg_retest_long"] = 1.0
    features["entry_idea_fvg_retest_short"] = 1.0
    features["last_swing_low"] = close - 4.0
    features["last_swing_high"] = close + 12.0
    return features


def _env(native: bool, bars, features) -> TradingEnv:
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
        candidate_geometry_actions=True,
        agent_entry_execution=True,
        strategy=_SwingStrategy(),
    )


def _actions(seed: int) -> list[np.ndarray[Any, Any]]:
    schema = build_trade_setup_action_schema(has_sl_mode=True, has_entry_execution=True)
    rng = np.random.default_rng(seed + 100)
    actions = []
    for _ in range(STEPS):
        values = np.zeros(schema.width, dtype=np.float32)
        indices = schema.indices
        candidate = CANDIDATES[int(rng.integers(len(CANDIDATES)))]
        values[indices["trade_setup"]] = trade_setup_center(candidate)
        values[
            indices["entry_execution"]
        ] = -1.0  # market entries: the limit path needs a tick book
        values[indices["stop"]] = float(rng.uniform(-1, 1))
        values[indices["target"]] = float(rng.uniform(-1, 1))
        actions.append(values)
    return actions


@pytest.mark.parametrize("seed", SEEDS)
def test_candidate_geometry_observation_matches_production_step_by_step(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    bars = _bars(seed)
    features = _features(bars)
    reference = _env(False, bars, features)
    original = facade.refusals
    monkeypatch.setattr(
        facade,
        "refusals",
        lambda env: [name for name in original(env) if name != facade.ENTRY_DECODING],
    )
    try:
        native = _env(True, bars, features)
    finally:
        monkeypatch.setattr(facade, "refusals", original)
    reference_obs, _ = reference.reset(seed=seed)
    native_obs, _ = native.reset(seed=seed)
    keys = sorted(key for key in reference_obs if key.startswith(OBSERVATION_PREFIXES))
    assert keys, "the candidate-geometry block is not in the production observation"
    assert keys == sorted(key for key in native_obs if key.startswith(OBSERVATION_PREFIXES))
    for key in keys:
        np.testing.assert_array_equal(native_obs[key], reference_obs[key], err_msg=f"reset {key}")
    eligible = [int(np.sum(reference_obs["candidate_mask"]))]
    for step, action in enumerate(_actions(seed)):
        reference_obs, _, done_py, trunc_py, info_py = reference.step(action)
        native_obs, _, done_native, trunc_native, info_native = native.step(action)
        if done_native or trunc_native:
            break
        assert round(float(info_py["equity"]) * 100) == int(info_native["equity_cents"]), (
            f"step {step} equity"
        )
        for key in keys:
            np.testing.assert_array_equal(
                native_obs[key], reference_obs[key], err_msg=f"step {step} {key}"
            )
        eligible.append(int(np.sum(reference_obs["candidate_mask"])))
        if done_py or trunc_py:
            break
    # Guard against a vacuous comparison: a candidate is eligible at reset, and the eligible set changes over the episode.
    assert eligible[0] >= 2, f"no candidate is eligible at reset: {eligible}"
    assert len(set(eligible)) > 1, f"the eligible set never changes: {eligible}"
