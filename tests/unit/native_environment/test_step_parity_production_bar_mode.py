"""Step-level parity of the native kernel with production ``TradingEnv`` in bar mode (NATIVE-ENVIRONMENT, D-107).

Both environments are built from the same bars and features and run the same action sequence. Equity in cents is
compared after every step. Covered: the discrete path with swing stops (stops, the entry while open, the mark of the
decision bar) and the trade-setup path with market entries (placed stops and targets, the candidate mask, the
entry while open). Limit entries and tick execution need a tick book and are measured in
``test_step_parity_production_tick_mode``.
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
from features.context.trade_setup_candidates import (
    trade_setup_candidate_feature_columns,
)
from simulation.environment.env import TradingEnv
from tests.unit.simulation.test_environment.test_trading_env_golden_traces import (
    _make_features,
)
from trading.execution import CostModel
from trading.strategies.baseline import BaselineStrategy

pytest.importorskip("qrl_native")

BARS = 40
STEPS = (
    BARS - 3
)  # the last bar closes the episode in the kernel; production's final step is not compared
CAND_LONG = trade_setup_candidate_id("fvg_retest", "M1", 1)
COST = CostModel(
    spread_points=0.0, slippage_points=0.0, commission_per_lot=0.0, point_value=1.0, point_size=1.0
)


class _SwingStrategy(BaselineStrategy):
    name = "swing_geometry_test"

    def sl_candidates(self, *, direction: int, row: pd.Series) -> list[tuple[str, float]]:
        column = "last_swing_low" if direction == 1 else "last_swing_high"
        return [(column, float(row[column]))]


def _bars(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2025-01-06 14:30", periods=BARS, freq="1min", tz="UTC")
    close = 20_000.0 + rng.integers(-3, 4, BARS).cumsum().astype(float)
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 2.0,
            "low": close - 2.0,
            "close": close,
            "spread": 0.0,
            "session_id": 0,
            "session": "ny",
            "tickvol": 50,
            "volume": 2000,
            "vol": 0,
            "gap_flag": False,
        },
        index=index,
    )


def _discrete_features(bars: pd.DataFrame) -> pd.DataFrame:
    features = _make_features(bars)
    features["atr_5"] = 2.0
    features["close"] = bars["close"].to_numpy(dtype=float)
    features["last_swing_low"] = 19_990.0
    features["last_swing_high"] = 20_010.0
    return features


def _trade_setup_features(bars: pd.DataFrame) -> pd.DataFrame:
    index = bars.index
    features = pd.DataFrame(
        0.0, index=index, columns=[name for _, name in trade_setup_candidate_feature_columns()]
    )
    features["atr_5"] = 1.0
    features["close"] = bars["close"].to_numpy(dtype=float)
    features["last_swing_low"] = 19_990.0
    features["last_swing_high"] = 20_010.0
    features.loc[index[1:], "entry_idea_fvg_retest_M1_long"] = 1.0
    features.loc[index[1:], "fvg_bull_active"] = 1.0
    features.loc[index[1:], "fvg_bull_retest_confirmed_at_time_ns"] = index[1].value
    features.loc[index[1:], "fvg_bull_retest_origin_time_ns"] = index[0].value
    return features


def _env(native: bool, bars: pd.DataFrame, features: pd.DataFrame, **flags: Any) -> TradingEnv:
    return TradingEnv(
        bars=bars,
        features=features,
        obs_window=1 if flags else 10,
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
        **flags,
    )


def _native_with_entry_refusal_lifted(
    monkeypatch: pytest.MonkeyPatch,
    bars: pd.DataFrame,
    features: pd.DataFrame,
    flags: dict[str, Any],
) -> TradingEnv:
    """Constructs a native environment with the entry-decoding refusal set aside for this measurement only.

    The facade still refuses these configurations for callers; the measurement compares the kernel's path with the
    reference on bar mode, where the market-entry path is ported (see D-107).
    """
    original = facade.refusals
    monkeypatch.setattr(
        facade,
        "refusals",
        lambda env: [name for name in original(env) if name != facade.ENTRY_DECODING],
    )
    try:
        return _env(True, bars, features, **flags)
    finally:
        monkeypatch.setattr(facade, "refusals", original)


def _equity_mismatches(
    reference: TradingEnv, native: TradingEnv, actions: list[Any]
) -> list[tuple[int, int, int]]:
    """Steps whose equity differs. The kernel closes the episode at the last bar, so that step is not compared."""
    mismatches = []
    for step, action in enumerate(actions):
        _, _, _, _, info_py = reference.step(action)
        _, _, done_native, trunc_native, info_native = native.step(action)
        if done_native or trunc_native:
            break
        py_cents = round(float(info_py["equity"]) * 100)
        native_cents = int(info_native["equity_cents"])
        if py_cents != native_cents:
            mismatches.append((step, py_cents, native_cents))
    return mismatches


@pytest.mark.parametrize("seed", [1, 5, 9])
def test_discrete_bar_mode_equity_matches_production_step_by_step(seed: int) -> None:
    bars = _bars(seed)
    features = _discrete_features(bars)
    reference = _env(False, bars, features)
    native = _env(True, bars, features)
    reference.reset(seed=seed)
    native.reset(seed=seed)
    actions = [1 if step == 0 else 0 for step in range(STEPS)]
    assert _equity_mismatches(reference, native, actions) == []


@pytest.mark.parametrize("seed", [3, 13])
def test_trade_setup_market_entries_match_production_step_by_step(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    bars = _bars(seed)
    features = _trade_setup_features(bars)
    flags = {
        "strategy_actions": True,
        "trade_setup_actions": True,
        "agent_entry_execution": True,
        "strategy": _SwingStrategy(),
    }
    reference = _env(False, bars, features, **flags)
    native = _native_with_entry_refusal_lifted(monkeypatch, bars, features, flags)
    reference.reset(seed=seed)
    native.reset(seed=seed)
    schema = build_trade_setup_action_schema(has_sl_mode=True, has_entry_execution=True)
    rng = np.random.default_rng(seed + 100)
    actions = []
    for _ in range(STEPS):
        values = np.zeros(schema.width, dtype=np.float32)
        indices = schema.indices
        candidate = CAND_LONG if rng.random() < 0.6 else NO_TRADE_ID
        values[indices["trade_setup"]] = trade_setup_center(candidate)
        values[
            indices["entry_execution"]
        ] = -1.0  # market entries: the limit path needs a tick book
        values[indices["stop"]] = float(rng.uniform(-1, 1))
        values[indices["target"]] = float(rng.uniform(-1, 1))
        actions.append(values)
    assert _equity_mismatches(reference, native, actions) == []


def test_discrete_bar_mode_observations_match_production_and_space() -> None:
    bars = _bars(1)
    features = _discrete_features(bars)
    reference = _env(False, bars, features)
    native = _env(True, bars, features)
    py_obs, _ = reference.reset(seed=1)
    nat_obs, _ = native.reset(seed=1)
    assert native.observation_space.contains(nat_obs)
    assert set(nat_obs.keys()) == set(py_obs.keys())
    for key in py_obs:
        assert nat_obs[key].shape == py_obs[key].shape
        assert np.allclose(nat_obs[key], py_obs[key], atol=1e-5)

    for step in range(20):
        action = 1 if step == 0 else 0
        py_obs, _, py_done, py_trunc, _ = reference.step(action)
        nat_obs, _, nat_done, nat_trunc, _ = native.step(action)
        assert py_done == nat_done
        assert py_trunc == nat_trunc
        if nat_done or nat_trunc:
            break
        assert native.observation_space.contains(nat_obs)
        assert set(nat_obs.keys()) == set(py_obs.keys())
        for key in py_obs:
            assert nat_obs[key].shape == py_obs[key].shape
            assert np.allclose(nat_obs[key], py_obs[key], atol=1e-5)


def test_max_room_risk_frac_matches_production_step_by_step() -> None:
    bars = _bars(5)
    features = _discrete_features(bars)
    reference = _env(False, bars, features, guardrail_kwargs={"max_room_risk_frac": 0.25})
    native = _env(True, bars, features, guardrail_kwargs={"max_room_risk_frac": 0.25})
    reference.reset(seed=5)
    native.reset(seed=5)
    actions = [1 if step == 0 else 0 for step in range(STEPS)]
    assert _equity_mismatches(reference, native, actions) == []


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_random_session_reset_matches_production_step_by_step(seed: int) -> None:
    bars = _bars(seed)
    bars["session_id"] = np.arange(len(bars)) // 12
    bars["session"] = "ny"
    # Non-NY gaps between sessions so _reset_start_position sees multiple session starts
    bars.loc[bars.index[[i for i in (11, 23, 35) if i < len(bars)]], "session"] = "london"
    features = _discrete_features(bars)
    reference = _env(False, bars, features, reset_start_mode="random_session")
    native = _env(True, bars, features, reset_start_mode="random_session")
    py_obs, _ = reference.reset(seed=seed)
    nat_obs, _ = native.reset(seed=seed)
    assert native.step_idx == reference.step_idx
    for key in py_obs:
        assert nat_obs[key].shape == py_obs[key].shape
        assert np.allclose(nat_obs[key], py_obs[key], atol=1e-5)
    actions = [1 if step == 0 else 0 for step in range(10)]
    assert _equity_mismatches(reference, native, actions) == []


def test_nonzero_bar_spread_with_fractional_point_size_matches_production() -> None:
    bars = _bars(7)
    bars["spread"] = 2.0  # 2 broker points * 0.25 point_size = 0.50 price units
    features = _discrete_features(bars)
    cost = CostModel(
        spread_points=0.50,
        slippage_points=0.0,
        commission_per_lot=0.0,
        point_value=1.0,
        point_size=0.25,
    )
    reference = TradingEnv(
        bars=bars,
        features=features,
        obs_window=10,
        initial_balance=100_000.0,
        episodic=True,
        use_sweep_reward=False,
        cost_model=cost,
        tick_execution_required=False,
        allow_ema_exit=False,
        open_manipulation_bars=0,
        block_overnight=False,
        max_episode_steps=BARS,
        native_environment=False,
    )
    native = TradingEnv(
        bars=bars,
        features=features,
        obs_window=10,
        initial_balance=100_000.0,
        episodic=True,
        use_sweep_reward=False,
        cost_model=cost,
        tick_execution_required=False,
        allow_ema_exit=False,
        open_manipulation_bars=0,
        block_overnight=False,
        max_episode_steps=BARS,
        native_environment=True,
    )
    py_obs, _ = reference.reset(seed=7)
    nat_obs, _ = native.reset(seed=7)
    for key in py_obs:
        assert np.allclose(nat_obs[key], py_obs[key], atol=1e-5)
    for action in [0, 1, 0, 0, 2, 0]:
        py_obs, py_r, py_done, py_trunc, py_info = reference.step(action)
        nat_obs, nat_r, nat_done, nat_trunc, nat_info = native.step(action)
        assert py_done == nat_done and py_trunc == nat_trunc
        assert np.isclose(py_r, nat_r, atol=1e-6)
        assert np.isclose(py_info["equity"], nat_info["equity_cents"] / 100.0, atol=1e-2)
        for key in py_obs:
            assert np.allclose(nat_obs[key], py_obs[key], atol=1e-5)


def test_max_episode_steps_truncation_and_liquidation_match_production() -> None:
    bars = _bars(11)
    features = _discrete_features(bars)
    reference = TradingEnv(
        bars=bars,
        features=features,
        obs_window=10,
        initial_balance=100_000.0,
        episodic=True,
        use_sweep_reward=False,
        cost_model=COST,
        tick_execution_required=False,
        allow_ema_exit=False,
        open_manipulation_bars=0,
        block_overnight=False,
        max_episode_steps=8,
        native_environment=False,
    )
    native = TradingEnv(
        bars=bars,
        features=features,
        obs_window=10,
        initial_balance=100_000.0,
        episodic=True,
        use_sweep_reward=False,
        cost_model=COST,
        tick_execution_required=False,
        allow_ema_exit=False,
        open_manipulation_bars=0,
        block_overnight=False,
        max_episode_steps=8,
        native_environment=True,
    )
    reference.reset(seed=11)
    native.reset(seed=11)
    for step in range(8):
        act = 1 if step == 1 else 0
        _, py_r, py_done, py_trunc, py_info = reference.step(act)
        _, nat_r, nat_done, nat_trunc, nat_info = native.step(act)
        assert py_done == nat_done
        assert py_trunc == nat_trunc
        assert np.isclose(py_r, nat_r, atol=1e-6)
        assert np.isclose(py_info["equity"], nat_info["equity_cents"] / 100.0, atol=1e-2)
    assert py_trunc and nat_trunc


def test_equity_log_growth_drawdown_shaping_matches_production() -> None:
    bars = _bars(17)
    features = _discrete_features(bars)
    kwargs: dict[str, Any] = {
        "reward_mode": "equity_log_growth_drawdown",
        "equity_log_growth_scale": 100.0,
        "equity_log_growth_peak_dd_weight": 0.5,
        "equity_log_growth_daily_dd_weight": 1.0,
        "equity_log_growth_daily_room_weight": 0.5,
        "equity_log_growth_max_loss_room_weight": 0.5,
        "equity_log_growth_entry_friction_weight": 0.05,
        "equity_log_growth_entry_friction_free": 1,
        "equity_log_growth_realized_r_weight": 0.25,
    }
    reference = _env(False, bars, features, **kwargs)
    native = _env(True, bars, features, **kwargs)
    reference.reset(seed=17)
    native.reset(seed=17)
    for act in [0, 1, 0, 2, 0, 1, 0, 0, 2, 0, 1, 0]:
        _, py_r, py_done, py_trunc, py_info = reference.step(act)
        _, nat_r, nat_done, nat_trunc, nat_info = native.step(act)
        assert py_done == nat_done and py_trunc == nat_trunc
        assert np.isclose(py_r, nat_r, atol=1e-6), f"py={py_r} nat={nat_r}"
        assert np.isclose(py_info["equity"], nat_info["equity_cents"] / 100.0, atol=1e-2)


def test_entry_not_before_index_matches_production_step_by_step() -> None:
    bars = _bars(13)
    features = _discrete_features(bars)
    reference = _env(False, bars, features, entry_not_before_index=15)
    native = _env(True, bars, features, entry_not_before_index=15)
    reference.reset(seed=13)
    native.reset(seed=13)
    actions = [1] * 12 + [0] * 10
    assert _equity_mismatches(reference, native, actions) == []
