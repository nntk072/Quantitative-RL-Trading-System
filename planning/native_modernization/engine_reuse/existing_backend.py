"""Existing optimised Python backend (contender 1): ``TradingEnv`` on the oracle episode.

``TradingEnv`` takes native action schemas, and its stop and target distances come
from its features. It cannot consume the explicit-intent tape used by the other two
contenders. This module therefore runs the frozen SEMANTIC-ORACLE episode
(``env_trace.v1``) and reports what the environment exposes: per-step equity,
reward, flags, trades and the ordering keys. The bar and feature generators are
copied verbatim from ``tests/unit/simulation/test_environment/test_trading_env_golden_traces.py``.
A unit test asserts that the copy and the test helpers produce identical frames.
"""

from __future__ import annotations

import pickle
import time
from typing import Any

import numpy as np
import pandas as pd

from simulation.environment.env import TradingEnv

ORACLE_ACTIONS = [1, 2, 0, 1, 1, 2, 0, 0] * 10
ENGINE_NAME = "trading_env_v1_oracle_episode"


def make_deterministic_bars(n: int = 120) -> pd.DataFrame:
    """Deterministic M1 bars, copied from the golden-trace test helper.

    Args:
        n: Number of bars.

    Returns:
        OHLC frame indexed by tz-aware timestamps.
    """
    idx = pd.date_range("2025-01-06 16:30", periods=n, freq="1min", tz="Etc/GMT-3")
    rng = np.random.default_rng(42)
    close = 20000.0 + np.cumsum(rng.normal(0, 1.0, n))
    df = pd.DataFrame(
        {
            "open": close - rng.uniform(0.1, 0.5, n),
            "high": close + rng.uniform(0.1, 1.0, n),
            "low": close - rng.uniform(0.1, 1.0, n),
            "close": close,
            "tickvol": rng.integers(10, 100, n),
            "volume": rng.integers(1000, 5000, n),
            "vol": 0,
            "spread": 0.6,
            "gap_flag": False,
            "session_id": (pd.Series(idx).dt.floor("D").astype(np.int64) // 86400000000000).values,
        },
        index=idx,
    )
    df.index.name = "datetime"
    return df


def make_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Minimal feature matrix, copied from the golden-trace test helper.

    Args:
        bars: Bar frame from :func:`make_deterministic_bars`.

    Returns:
        Feature frame with the columns the environment requires.
    """
    n = len(bars)
    idx = bars.index
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "london_high": 20010.0 + rng.uniform(0, 5, n),
            "london_low": 19990.0 + rng.uniform(0, 5, n),
            "asian_high": 20005.0 + rng.uniform(0, 5, n),
            "asian_low": 19995.0 + rng.uniform(0, 5, n),
            "volume_spike": rng.uniform(0.5, 2.0, n),
            "last_swing_high": 20015.0 + rng.uniform(0, 3, n),
            "last_swing_low": 19985.0 + rng.uniform(0, 3, n),
        },
        index=idx,
    )


def make_env(n_bars: int = 120) -> TradingEnv:
    """Build the oracle environment for the frozen episode.

    Args:
        n_bars: Number of bars in the episode.

    Returns:
        Environment reset with seed 42, as in the oracle trace.
    """
    bars = make_deterministic_bars(n_bars)
    features = make_features(bars)
    env = TradingEnv(
        bars=bars,
        features=features,
        obs_window=10,
        initial_balance=100_000.0,
        episodic=True,
        use_sweep_reward=False,
    )
    env.reset(seed=42)
    return env


def run_oracle_episode(n_bars: int = 120) -> dict[str, Any]:
    """Run the oracle episode and collect per-step facts exposed by the environment.

    Args:
        n_bars: Number of bars.

    Returns:
        Document with per-step equity, reward, flags, position state and trades.
    """
    env = make_env(n_bars)
    steps: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for ordinal, action in enumerate(ORACLE_ACTIONS):
        before = len(env.trade_log)
        _obs, reward, done, truncated, _info = env.step(int(action))
        index = int(env.step_idx)
        trades = [
            {
                "key": [index, ordinal, seq],
                "type": str(rec.get("type")),
                "reason": str(rec.get("reason", "")),
                "bar": rec.get("bar"),
            }
            for seq, rec in enumerate(env.trade_log[before:])
        ]
        steps.append(
            {
                "key": [index, ordinal],
                "action": int(action),
                "reward": float(reward),
                "terminated": bool(done),
                "truncated": bool(truncated),
                "equity": float(env.account.equity),
                "position_open": env.position is not None,
                "trades": trades,
            }
        )
        if done or truncated:
            break
    return {
        "schema_version": "engine-reuse-existing-run.v1",
        "engine": ENGINE_NAME,
        "scenario": "oracle_trading_env_120",
        "n_steps": len(steps),
        "step_seconds_total": time.perf_counter() - t0,
        "steps": steps,
    }


def snapshot_probe(n_bars: int = 120) -> dict[str, Any]:
    """Probe whether the environment can be serialised mid-episode.

    Args:
        n_bars: Number of bars.

    Returns:
        Dict with the pickle outcome and the exception text when pickling fails.
    """
    env = make_env(n_bars)
    env.step(int(ORACLE_ACTIONS[0]))
    try:
        blob = pickle.dumps(env)
    except Exception as exc:  # noqa: BLE001 - the probe records the exact failure
        return {"pickle_ok": False, "error_type": type(exc).__name__, "error": str(exc)[:300]}
    return {"pickle_ok": True, "bytes": len(blob)}


__all__ = [
    "ENGINE_NAME",
    "ORACLE_ACTIONS",
    "make_deterministic_bars",
    "make_env",
    "make_features",
    "run_oracle_episode",
    "snapshot_probe",
]
