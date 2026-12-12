"""Reset start position: first eligible NY bar, or a seeded random NY session start."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from market_data.transforms.sessions import add_session_id, add_session_labels
from simulation.environment.env import TradingEnv
from simulation.environment.trading_environment_factory import reset_start_mode

_OBS_WINDOW = 10


def _multi_session_frame(days: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    parts = [
        pd.date_range(f"2025-01-{6 + day:02d} 15:00", periods=180, freq="1min", tz="Etc/GMT-3")
        for day in range(days)
    ]
    idx = pd.DatetimeIndex(parts[0].append(parts[1:]))
    close = 20000.0 + np.arange(len(idx), dtype=float) * 0.1
    bars = pd.DataFrame(
        {
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "tickvol": 50,
            "volume": 2000,
            "vol": 0,
            "spread": 0.6,
            "gap_flag": False,
        },
        index=idx,
    )
    bars.index.name = "datetime"
    bars = add_session_id(add_session_labels(bars))
    features = pd.DataFrame(
        {
            "london_high": 20500.0,
            "london_low": 19500.0,
            "asian_high": 20300.0,
            "asian_low": 19700.0,
            "volume_spike": 1.0,
            "last_swing_high": close + 50,
            "last_swing_low": close - 50,
            "atr_5": np.full(len(idx), 2.0),
        },
        index=idx,
    )
    return bars, features


def _env(**kwargs: Any) -> TradingEnv:
    bars, features = _multi_session_frame()
    kwargs.setdefault(
        "eod_risk", {"max_age_hours": 1000.0, "stale_bars": 10_000, "max_loss_usd": 1e12}
    )
    return TradingEnv(bars=bars, features=features, obs_window=_OBS_WINDOW, **kwargs)


def _session_starts(env: TradingEnv) -> set[int]:
    ny = np.asarray(env._ny_indices)
    first = int(ny[np.searchsorted(ny, _OBS_WINDOW)])
    starts = {first}
    starts.update(int(ny[p]) for p in range(1, len(ny)) if ny[p] > ny[p - 1] + 1)
    return {s for s in starts if s >= first}


def _starts(env: TradingEnv, seed: int, resets: int) -> list[int]:
    env.reset(seed=seed)
    out = [int(env.step_idx)]
    for _ in range(resets - 1):
        env.reset()
        out.append(int(env.step_idx))
    return out


@pytest.mark.unit
def test_first_bar_mode_is_default_and_starts_at_first_eligible_ny_bar() -> None:
    env = _env(episodic=True)
    first = int(env._ny_indices[np.searchsorted(env._ny_indices, _OBS_WINDOW)])

    assert env.reset_start_mode == "first_bar"
    assert _starts(env, seed=1, resets=5) == [first] * 5


@pytest.mark.unit
def test_random_session_starts_are_session_starts_after_obs_window() -> None:
    env = _env(episodic=True, reset_start_mode="random_session")
    allowed = _session_starts(env)

    starts = _starts(env, seed=7, resets=40)

    assert len(allowed) >= 5
    assert set(starts) <= allowed
    assert len(set(starts)) >= 3
    assert int(env._ny_indices[env._ny_pos]) == int(env.step_idx)


@pytest.mark.unit
def test_random_session_starts_are_reproducible_per_seed() -> None:
    a = _starts(_env(episodic=True, reset_start_mode="random_session"), seed=3, resets=12)
    b = _starts(_env(episodic=True, reset_start_mode="random_session"), seed=3, resets=12)
    c = _starts(_env(episodic=True, reset_start_mode="random_session"), seed=4, resets=12)

    assert a == b
    assert a != c


@pytest.mark.unit
def test_random_session_reset_gives_a_fresh_account() -> None:
    env = _env(episodic=True, reset_start_mode="random_session")
    env.reset(seed=0)
    env._year_failed = True

    env.reset()

    assert env._year_failed is False
    assert env.account.equity == pytest.approx(env.initial_balance)


@pytest.mark.unit
def test_random_session_requires_episodic_env() -> None:
    with pytest.raises(ValueError, match="random_session"):
        _env(episodic=False, reset_start_mode="random_session")


@pytest.mark.unit
def test_unknown_reset_start_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="reset_start_mode"):
        _env(episodic=True, reset_start_mode="middle")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("configured", "episodic", "expected"),
    [
        ("random_session", True, "random_session"),
        ("random_session", False, "first_bar"),
        ("first_bar", True, "first_bar"),
        (None, True, "first_bar"),
    ],
)
def test_factory_applies_random_start_only_to_episodic_envs(
    configured: str | None, episodic: bool, expected: str
) -> None:
    env_cfg: dict[str, Any] = {} if configured is None else {"reset_start_mode": configured}
    cfg = OmegaConf.create({"env": env_cfg})

    assert reset_start_mode(cfg, episodic=episodic) == expected


@pytest.mark.parametrize("episodic", [True, False])
def test_factory_caps_episode_steps_only_for_training_envs(
    monkeypatch: pytest.MonkeyPatch, episodic: bool
) -> None:
    from configuration.configuration_loader import load_config
    from simulation.environment import trading_environment_factory as factory

    captured: dict[str, Any] = {}

    def fake_env(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return OmegaConf.create({})

    monkeypatch.setattr(factory, "TradingEnv", fake_env)
    cfg = load_config(["env.max_episode_steps=7800"])
    bars, features = _multi_session_frame()

    factory.make_env(bars, features, cfg, algo="ppo", reward="equity_log_growth", episodic=episodic)

    assert captured["max_episode_steps"] == (7800 if episodic else None)
    assert captured["episodic"] is episodic
