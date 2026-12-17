"""Tests for the generic three-way direction action contract."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from gymnasium.spaces import Discrete

from simulation.environment.env import TradingEnv


def _environment(
    features: pd.DataFrame | None = None, *, allow_agent_tp_mode: bool = False
) -> TradingEnv:
    index = pd.date_range("2020-01-01 08:30", periods=30, freq="1min")
    close = np.full(len(index), 100.0)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.ones(len(index)),
            "session_id": np.zeros(len(index), dtype=np.int64),
        },
        index=index,
    )
    if features is None:
        features = pd.DataFrame(
            {
                "atr_5": np.full(len(index), 2.0),
                "last_swing_low": np.full(len(index), 98.0),
                "last_swing_high": np.full(len(index), 102.0),
            },
            index=index,
        )
    return TradingEnv(
        bars,
        features,
        direction_only_actions=True,
        direction_only_stop_atr_mult=1.5,
        risk_frac_range=(0.01, 0.01),
        rr_ratio_range=(2.0, 2.0),
        allow_agent_tp_mode=allow_agent_tp_mode,
        obs_window=5,
        open_manipulation_bars=0,  # the short synthetic session must not sit inside the open blackout
    )


def test_direction_actions_expose_flat_long_short_and_decode_them() -> None:
    env = _environment()

    assert isinstance(env.action_space, Discrete)
    assert env.action_space.n == 3
    assert env.action_schema.to_dict()["coordinates"] == ["flat", "long", "short"]
    assert env._decode_action(0)[0] == 0
    assert env._decode_action(1)[0] == 1
    assert env._decode_action(2)[0] == -1


def test_direction_action_rejects_out_of_range_choice() -> None:
    env = _environment()

    with pytest.raises(ValueError, match="direction action"):
        env._decode_action(3)


@pytest.mark.parametrize("direction", [1, -1])
def test_direction_protection_uses_atr_not_supplied_swing_levels(direction: int) -> None:
    first = _environment()
    index = pd.date_range("2020-01-01 08:30", periods=30, freq="1min")
    second_features = pd.DataFrame(
        {
            "atr_5": np.full(len(first.bars), 2.0),
            "last_swing_low": np.full(len(first.bars), 90.0),
            "last_swing_high": np.full(len(first.bars), 110.0),
        },
        index=index,
    )
    second = _environment(second_features)
    first_levels = first._build_entry_levels(
        direction, 0.01, 2.0, first._feature_row_at(5), 100.0, 100.0
    )
    second_levels = second._build_entry_levels(
        direction, 0.01, 2.0, second._feature_row_at(5), 100.0, 100.0
    )

    assert first_levels[1:3] == second_levels[1:3]
    assert first_levels[1] == pytest.approx(97.0 if direction == 1 else 103.0)
    assert first_levels[2] == pytest.approx(106.0 if direction == 1 else 94.0)


def test_direction_position_management_does_not_consult_swing_state_machine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _environment(allow_agent_tp_mode=True)
    env.reset()
    for _ in range(5):
        env.step(1)
        if env.position is not None:
            break

    assert env.position is not None
    assert env.position.sl_mode == "fixed"
    assert env.position.sl_mode_overridden is True
    assert env.position.tp_mode == "fixed"
    assert env.position.tp_mode_overridden is True
    assert env.position.entry_last_swing_high is None
    assert env.position.entry_last_swing_low is None
    assert env.position.entry_tp_ref_price is None
    stop_price = env.position.sl_price
    target_price = env.position.tp_price

    def reject_swing_state(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("direction-only position management read swing state")

    monkeypatch.setattr(env, "_default_sl_mode", reject_swing_state)
    monkeypatch.setattr(env, "_default_tp_mode", reject_swing_state)
    env.step(0)

    assert env.position is not None
    assert env.position.sl_price == stop_price
    assert env.position.tp_price == target_price
