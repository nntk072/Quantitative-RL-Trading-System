"""Session entry rules apply to the direction-only action contract, not to plain baselines.

``env.max_entries_per_session``, ``env.entry_cooldown_bars`` and the session-open blackout are
enforced whenever ``entry_rules_active`` is set, which is ``strategy_actions`` or
``direction_only_actions``. A plain baseline (neither flag) must keep its unrestricted entries.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from simulation.environment.env import TradingEnv


def _bars_and_features(n: int = 40) -> tuple[pd.DataFrame, pd.DataFrame]:
    index = pd.date_range("2020-01-01 08:30", periods=n, freq="1min")
    close = np.full(n, 100.0)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.ones(n),
            "session_id": np.zeros(n, dtype=np.int64),
        },
        index=index,
    )
    features = pd.DataFrame(
        {
            "atr_5": np.full(n, 2.0),
            "last_swing_low": np.full(n, 98.0),
            "last_swing_high": np.full(n, 102.0),
        },
        index=index,
    )
    return bars, features


def _direction_env(**kwargs: object) -> TradingEnv:
    bars, features = _bars_and_features()
    settings: dict[str, object] = {
        "direction_only_actions": True,
        "direction_only_stop_atr_mult": 1.5,
        "risk_frac_range": (0.01, 0.01),
        "rr_ratio_range": (2.0, 2.0),
        "obs_window": 5,
    }
    settings.update(kwargs)
    return TradingEnv(bars, features, **settings)  # type: ignore[arg-type]


def _plain_env(**kwargs: object) -> TradingEnv:
    bars, features = _bars_and_features()
    settings: dict[str, object] = {"obs_window": 5}
    settings.update(kwargs)
    return TradingEnv(bars, features, **settings)  # type: ignore[arg-type]


def _session(env: TradingEnv) -> int:
    assert env._session_ids_arr is not None
    return int(env._session_ids_arr[env.step_idx])


def test_direction_only_entry_counts_and_rejects_past_session_cap() -> None:
    env = _direction_env(max_entries_per_session=1, open_manipulation_bars=0)
    env.reset(seed=0)
    session = _session(env)
    for _ in range(5):
        env.step(1)
        if env.position is not None:
            break
    assert env.position is not None
    assert env._session_entry_counts[session] == 1

    capped = _direction_env(max_entries_per_session=1, open_manipulation_bars=0)
    capped.reset(seed=0)
    capped._session_entry_counts[_session(capped)] = 1
    capped.step(1)
    assert capped.position is None
    assert capped._entry_rejection_reason == "session_cap"


def test_direction_only_cooldown_blocks_reentry_until_it_ends() -> None:
    env = _direction_env(entry_cooldown_bars=3, open_manipulation_bars=0)
    env.reset(seed=0)
    env._cooldown_until_bar = env.step_idx + 3
    env.step(1)
    assert env.position is None
    assert env._entry_rejection_reason == "entry_cooldown"

    for _ in range(3):
        env.step(0)
    for _ in range(3):
        env.step(1)
        if env.position is not None:
            break
    assert env.position is not None


def test_direction_only_open_blackout_blocks_first_bars_of_session() -> None:
    env = _direction_env(open_manipulation_bars=3)
    env.reset(seed=0)
    env.step(1)
    assert env.position is None
    assert env._entry_rejection_reason == "open_blackout"

    for _ in range(3):
        env.step(0)
    for _ in range(3):
        env.step(1)
        if env.position is not None:
            break
    assert env.position is not None


def test_plain_baseline_ignores_session_cap_cooldown_and_blackout() -> None:
    env = _plain_env(
        max_entries_per_session=1,
        entry_cooldown_bars=3,
        open_manipulation_bars=3,
    )
    env.reset(seed=0)
    env._session_entry_counts[_session(env)] = 1
    env._cooldown_until_bar = env.step_idx + 3
    for _ in range(3):
        env.step(1)
        if env.position is not None:
            break
    assert env.position is not None
    assert env._entry_rejection_reason not in {"session_cap", "entry_cooldown", "open_blackout"}
