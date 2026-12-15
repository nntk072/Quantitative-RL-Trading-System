"""Session entry budget: observed by the policy, optionally lifted in training."""

from __future__ import annotations

import pytest

from decisioning.observations import build_observation_schema
from simulation.environment.env import TradingEnv
from tests.unit.simulation.test_environment.test_trading_env_golden_traces import (
    _make_deterministic_bars,
    _make_features,
)


def _env(**kwargs: object) -> TradingEnv:
    bars = _make_deterministic_bars(n=130)
    env = TradingEnv(
        bars=bars,
        features=_make_features(bars),
        obs_window=10,
        max_entries_per_session=3,
        entry_cooldown_bars=15,
        strategy_actions=True,
        **kwargs,  # type: ignore[arg-type]
    )
    env.reset(seed=0)
    return env


def _session(env: TradingEnv) -> int:
    assert env._session_ids_arr is not None
    return int(env._session_ids_arr[env.step_idx])


def test_budget_inputs_follow_used_entries_and_cooldown() -> None:
    env = _env(entry_budget_observation=True)
    assert env._get_observation()["account"].size == _env()._get_observation()["account"].size + 2

    def budget() -> list[float]:
        return [float(v) for v in env._get_observation()["account"][-2:]]

    assert budget() == [1.0, 0.0]
    session = _session(env)
    env._session_entry_counts[session] = 3
    env._cooldown_until_bar = env.step_idx + 6
    assert budget() == pytest.approx([0.0, 0.4])


def test_uncapped_session_ignores_the_cap_and_reads_as_full() -> None:
    env = _env(entry_budget_observation=True, uncapped_session_fraction=1.0)
    session = _session(env)
    env._session_entry_counts[session] = 7
    assert env._session_cap(session) == 0
    assert env._get_observation()["account"][-2] == 1.0
    assert _env()._session_cap(session) == 3


def test_schema_keeps_entry_state_as_the_tail() -> None:
    names = build_observation_schema(
        "account-state-v2", entry_state_visibility=True, entry_budget_visibility=True
    ).coordinates
    assert names.index("entry_trades_left_fraction") < names.index("entry_state_flat")


def test_invalid_uncapped_fraction_is_rejected() -> None:
    with pytest.raises(ValueError, match="uncapped_session_fraction"):
        _env(uncapped_session_fraction=1.5)
