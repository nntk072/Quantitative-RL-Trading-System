from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from simulation.environment.env import TradingEnv
from tests.unit.simulation.test_environment.test_trader_actions import (
    _bars,
    _default_schema_action,
    _features,
)
from trading.strategies import PO3IFVGStrategy


def _make_env() -> TradingEnv:
    n_bars = 80
    index = pd.date_range("2020-01-01", periods=n_bars, freq="1min")
    close = np.linspace(100.0, 101.0, n_bars)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.full(n_bars, 1000),
            "session_id": np.zeros(n_bars, dtype=np.int64),
        },
        index=index,
    )
    features = pd.DataFrame(index=index)
    return TradingEnv(bars, features, obs_window=5, episodic=True)


def _assert_transition_equal(actual: tuple[Any, ...], expected: tuple[Any, ...]) -> None:
    actual_obs, actual_reward, actual_terminated, actual_truncated, actual_info = actual
    expected_obs, expected_reward, expected_terminated, expected_truncated, expected_info = expected
    assert actual_reward == pytest.approx(expected_reward)
    assert actual_terminated is expected_terminated
    assert actual_truncated is expected_truncated
    assert actual_info == expected_info
    assert actual_obs.keys() == expected_obs.keys()
    for key in actual_obs:
        np.testing.assert_array_equal(actual_obs[key], expected_obs[key])


def test_environment_checkpoint_restores_runtime_for_identical_next_transition() -> None:
    control = _make_env()
    control.reset(seed=17)
    action = control.action_space.sample()
    for _ in range(12):
        control.step(action)

    checkpoint_state = control.checkpoint_state()
    expected = control.step(action)

    resumed = _make_env()
    resumed.reset(seed=17)
    resumed.restore_checkpoint_state(checkpoint_state)

    _assert_transition_equal(resumed.step(action), expected)


def test_environment_checkpoint_restores_open_position_and_account_history() -> None:
    bars = _bars()
    features = _features(bars, ctx_dir=1.0)
    features["po3_manipulation_low"] = np.full(len(bars), 80.0)
    features["asian_low"] = np.nan
    features["london_low"] = np.nan

    def make_env() -> TradingEnv:
        return TradingEnv(
            bars.copy(),
            features.copy(),
            strategy_actions=True,
            strategy=PO3IFVGStrategy(enforce_gate=False),
            obs_window=10,
            risk_frac_range=(0.01, 0.01),
            rr_ratio_range=(2.0, 2.0),
            min_sl_points=5.0,
            min_sl_atr_mult=0.0,
            max_loss_per_trade_usd=1_000.0,
        )

    action = _default_schema_action(0.0, 0.0, 0.0, 0.0)
    control = make_env()
    control.reset(seed=42)
    for _ in range(40):
        control.step(action)
        if control.position is not None:
            break
    assert control.position is not None

    state = control.checkpoint_state()
    expected_transition = control.step(action)
    expected_position = control.position
    expected_balance = control.account.balance
    expected_trade_log = control.trade_log

    resumed = make_env()
    resumed.reset(seed=42)
    resumed.restore_checkpoint_state(state)
    actual_transition = resumed.step(action)

    _assert_transition_equal(actual_transition, expected_transition)
    assert resumed.position == expected_position
    assert resumed.account.balance == pytest.approx(expected_balance)
    assert resumed.trade_log == expected_trade_log
