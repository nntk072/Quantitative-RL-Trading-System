"""Parity of the opt-in native candidate observation with the reference, on the same live environment.

``TradingEnv(native_candidate_observation=...)`` is off by default. With it on, the candidate observation
and the trade-setup mask come from the ``qrl_native`` binding (``simulation/environment/native_candidate_bridge``).
This module toggles the flag on the same env object and asserts that every observation array and the trade-setup
mask are equal, exactly, to the reference path, on the recorded env snapshot (every step) and on additional
synthetic runs. The recorded snapshot values are also checked against the native path.

Requires the ``qrl_native`` wheel that carries the bridge functions; without it the module is skipped.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from market_data.loading.ticks import TickBook
from tests.integration.parity.test_native_env_candidate_snapshot_fixture import (
    _env,
    _features_with_live_zone,
)

qrl_native = pytest.importorskip("qrl_native")
if not hasattr(qrl_native, "NativeTickBook") or not hasattr(qrl_native, "native_candidate_step"):
    pytest.skip("the installed qrl_native lacks the candidate bridge", allow_module_level=True)

from simulation.environment.env import TradingEnv  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
SNAPSHOT = (
    REPO
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "decisioning"
    / "env_candidate_snapshot_v1.json"
)
OBSERVATION_KEYS = ("candidate_ids", "candidate_features", "candidate_mask", "trade_setup_mask")


def _observation(env: TradingEnv, step: int, native: bool) -> dict[str, Any]:
    env.native_candidate_observation = native
    env.step_idx = step
    observation = env._get_observation()
    return {key: observation[key] for key in OBSERVATION_KEYS if key in observation}


def _assert_same(env: TradingEnv, steps: range | tuple[int, ...]) -> int:
    live_slots = 0
    for step in steps:
        reference = _observation(env, step, native=False)
        native = _observation(env, step, native=True)
        assert reference.keys() == native.keys(), f"keys differ at step {step}"
        for key, value in reference.items():
            assert native[key].dtype == value.dtype, f"{key} dtype at step {step}"
            assert np.array_equal(native[key], value), f"{key} differs at step {step}"
        live_slots += int(reference["candidate_mask"].sum()) - 1
    env.native_candidate_observation = False
    return live_slots


def test_flag_defaults_off_and_is_a_plain_attribute() -> None:
    env = _env()
    assert env.native_candidate_observation is False


def test_recorded_snapshot_env_matches_the_reference_at_every_step() -> None:
    env = _env()
    live = _assert_same(env, range(int(env._n_bars)))
    assert live >= 6, "the recorded env must exercise admitted candidate slots"


def test_native_path_reproduces_the_recorded_snapshot_values() -> None:
    recorded = json.loads(SNAPSHOT.read_text(encoding="utf-8"))["snapshots"]
    env = _env()
    for snapshot in recorded:
        native = _observation(env, int(snapshot["step_index"]), native=True)
        np.testing.assert_array_equal(
            native["candidate_ids"], np.asarray(snapshot["candidate_ids"], dtype=np.int64)
        )
        np.testing.assert_array_equal(
            native["candidate_mask"], np.asarray(snapshot["candidate_mask"], dtype=np.bool_)
        )
        expected = np.asarray(
            [[_float(cell) for cell in row] for row in snapshot["candidate_features"]],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(native["candidate_features"], expected)
    env.native_candidate_observation = False


def _float(value: Any) -> float:
    if isinstance(value, str):
        return {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}[value]
    return float(value)


def _synthetic_env(live: slice, tick_seed: int) -> TradingEnv:
    """The recorded env with its live window moved to ``live`` and a tick book from ``tick_seed``."""
    bars, features = _features_with_live_zone()
    flag_columns = [
        name
        for name in features.columns
        if name.startswith("entry_idea_fvg_retest_") or name.endswith("fvg_retest_bull")
    ]
    features.loc[:, flag_columns] = 0.0
    features.loc[bars.index[live], "entry_idea_fvg_retest_long"] = 1.0
    features.loc[bars.index[live], "entry_idea_fvg_retest_M5_long"] = 1.0
    features.loc[bars.index[live], "M5_fvg_retest_bull"] = 1.0
    stamps = np.array([pd.Timestamp(stamp).value for stamp in bars.index], dtype=np.float64)
    features["M5_fvg_bull_retest_confirmed_at_time_ns"] = 0.0
    features["M5_fvg_bull_retest_origin_time_ns"] = 0.0
    features.loc[bars.index[live], "M5_fvg_bull_retest_confirmed_at_time_ns"] = stamps[live]
    features.loc[bars.index[live], "M5_fvg_bull_retest_origin_time_ns"] = stamps[live]
    rng = np.random.default_rng(tick_seed)
    close = bars["close"].to_numpy(dtype=float)
    ts: list[int] = []
    bid: list[float] = []
    ask: list[float] = []
    for bar_time, price in zip(bars.index, close, strict=True):
        for offset in (5, 20, 41):
            mid = float(price) + float(rng.uniform(-0.2, 0.2))
            ts.append(pd.Timestamp(bar_time).value + offset * 1_000_000_000)
            bid.append(mid - 0.05)
            ask.append(mid + 0.05)
    order = np.argsort(np.asarray(ts, dtype=np.int64), kind="stable")
    book = TickBook(
        np.asarray(ts, dtype=np.int64)[order],
        np.asarray(bid, dtype=np.float64)[order],
        np.asarray(ask, dtype=np.float64)[order],
    )
    return TradingEnv(
        bars=bars,
        features=features,
        obs_window=10,
        strategy_actions=True,
        trade_setup_actions=True,
        candidate_geometry_actions=True,
        agent_entry_execution=True,
        scheduled_session_closes={bars.index[50].date().isoformat(): "23:59"},
        session_start="00:00",
        open_manipulation_bars=0,
        tickbook=book,
    )


@pytest.mark.parametrize(
    ("live", "tick_seed"),
    [(slice(30, 42), 11), (slice(55, 70), 23), (slice(80, 96), 37)],
)
def test_synthetic_runs_match_the_reference(live: slice, tick_seed: int) -> None:
    env = _synthetic_env(live, tick_seed)
    steps = range(0, int(env._n_bars), 3)
    live_slots = _assert_same(env, steps)
    assert live_slots >= 1, "the synthetic run must exercise admitted candidate slots"
