"""Stage A observation columns and train/live observation parity."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from gymnasium import spaces

from decisioning.actions import build_discrete_trading_action_schema
from decisioning.observations import OBSERVATION_SCHEMA_V2, build_observation_schema
from features import (
    attach_reachable_r,
    ensure_london_atr_distances,
    select_obs_columns,
)
from features.context.reachability import max_tp_distance, rr_reaches
from features.technical.indicators import ny_session_clock
from live.runtime.strategy import RLStrategyAdapter
from simulation.environment.env import TradingEnv


class _StubModel:
    _observation_schema = build_observation_schema(OBSERVATION_SCHEMA_V2).to_dict()
    _action_schema = build_discrete_trading_action_schema().to_dict()
    action_space: Any = spaces.Discrete(20)

    def predict(self, obs: dict[str, Any], deterministic: bool = True) -> np.ndarray[Any, Any]:  # noqa: ARG002
        return np.array([1])


def test_london_distances_use_explicit_atr_signs() -> None:
    feat = pd.DataFrame(
        {
            "london_high": [110.0, 110.0],
            "london_low": [90.0, 90.0],
            "atr_5": [2.0, 2.0],
        }
    )
    close = pd.Series([100.0, 104.0])
    out = ensure_london_atr_distances(feat, close)
    assert out["price_to_london_high_atr"].iloc[0] == (110.0 - 100.0) / 2.0
    assert out["price_to_london_low_atr"].iloc[0] == (100.0 - 90.0) / 2.0
    assert out["price_to_london_high_atr"].iloc[1] == (110.0 - 104.0) / 2.0
    assert out["price_to_london_low_atr"].iloc[1] == (104.0 - 90.0) / 2.0


def test_london_distances_skipped_when_pd_context_present() -> None:
    feat = pd.DataFrame(
        {
            "london_high": [110.0],
            "london_low": [90.0],
            "atr_5": [2.0],
            "ctx_london_high_dist_atr": [1.5],
            "ctx_london_low_dist_atr": [0.5],
        }
    )
    out = ensure_london_atr_distances(feat, pd.Series([100.0]))
    assert "price_to_london_high_atr" not in out.columns
    assert "price_to_london_low_atr" not in out.columns


def test_session_clock_clips_outside_the_session() -> None:
    index = pd.DatetimeIndex(
        [
            "2025-01-06 10:00",
            "2025-01-06 16:30",
            "2025-01-06 23:00",
            "2025-01-06 23:30",
        ]
    )
    clock = ny_session_clock(index, "16:30", "23:00")
    assert clock["ny_session_sin"].between(-1.0, 1.0).all()
    assert clock["ny_session_cos"].between(-1.0, 1.0).all()
    assert clock["ny_minutes_to_close"].between(0.0, 1.0).all()
    assert clock["ny_minutes_to_close"].iloc[0] == 1.0
    assert clock["ny_minutes_to_close"].iloc[1] == 1.0
    assert clock["ny_minutes_to_close"].iloc[2] == 0.0
    assert clock["ny_minutes_to_close"].iloc[3] == 0.0
    assert clock["ny_session_sin"].iloc[1] == 0.0


def test_session_clock_converts_helsinki_chart_labels_to_chicago_time() -> None:
    index = pd.DatetimeIndex(
        ["2025-03-10 15:30", "2025-03-10 22:00", "2025-04-07 16:30", "2025-04-07 23:00"]
    ).tz_localize("Etc/GMT-3")

    clock = ny_session_clock(
        index,
        "08:30",
        "15:00",
        session_tz="America/Chicago",
        source_clock_model="europe_helsinki",
    )

    assert clock["ny_session_sin"].iloc[np.array([0, 2])].tolist() == [0.0, 0.0]
    assert clock["ny_minutes_to_close"].tolist() == [1.0, 0.0, 1.0, 0.0]


def test_session_clock_localizes_naive_native_index_to_session_timezone() -> None:
    index = pd.DatetimeIndex(["2025-02-03 08:30", "2025-02-03 15:00"])

    clock = ny_session_clock(
        index,
        "08:30",
        "15:00",
        session_tz="America/Chicago",
        source_clock_model="native",
    )

    assert clock.index.equals(index)
    assert clock["ny_minutes_to_close"].tolist() == [1.0, 0.0]


def test_train_live_observation_parity() -> None:
    n = 40
    idx = pd.date_range("2025-01-06 16:30", periods=n, freq="1min", tz="Etc/GMT-3")
    close = 20000.0 + np.linspace(0.0, 10.0, n)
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
            "session_id": 0,
        },
        index=idx,
    )
    features = pd.DataFrame(
        {
            "volume_spike": 1.0,
            "M5_last_swing_high": close + 5,
            "signal": np.linspace(-1.0, 1.0, n),
        },
        index=idx,
    )
    env = TradingEnv(
        bars=bars,
        features=features,
        obs_window=10,
        initial_balance=100_000.0,
        observation_schema_version=OBSERVATION_SCHEMA_V2,
    )
    env.account.update_equity(-250.0)
    env_obs = env._get_observation()

    adapter = RLStrategyAdapter(
        model=_StubModel(),
        config_path="config/base/default.yaml",
        allow_runtime_normalization_fallback=True,
    )
    adapter._features = features
    adapter._bars = bars
    adapter.obs_window = 10
    adapter._initial_balance = 100_000.0
    step = int(env.step_idx)
    live_obs = adapter.build_observation(
        {
            "equity": float(env.account.equity),
            "open_pnl": 0.0,
            "position_direction": 0.0,
            "dist_to_sl": 0.0,
            "trailing_dd": float(env.account.trailing_drawdown_pct()),
            "planned_risk_usd": 0.0,
            "trailing_drawdown_limit": float(env.guardrails.trailing_dd_limit),
            "daily_loss": float(env.account.canonical_daily_loss()),
            "daily_loss_limit": float(env.guardrails.daily_limit_for(env.account)),
            "loss_from_initial": float(env.account.loss_from_initial()),
            "max_loss_limit": float(env.guardrails.max_loss_limit_for(env.account)),
            "risk_per_trade_limit": float(env.guardrails.risk_per_trade_limit_for(env.account)),
            "entry_price": 0.0,
            "initial_sl_price": 0.0,
            "active_sl_price": 0.0,
            "remaining_size": 0.0,
            "initial_size": 0.0,
            "position_age_bars": 0.0,
            "tp_hit_mask": 0,
            "tp1_price": 0.0,
            "tp2_price": 0.0,
            "tp3_price": 0.0,
            "sl_mode": "fixed",
            "tp_mode": "fixed",
            "exit_mode": "structural",
            "close": float(bars["close"].iloc[step]),
        }
    )

    assert set(env_obs) >= {"seq", "seq_mask", "account"}
    assert set(live_obs) == {"seq", "seq_mask", "account"}
    assert env_obs["seq"].shape == live_obs["seq"].shape
    assert env_obs["seq_mask"].shape == live_obs["seq_mask"].shape
    assert env_obs["account"].shape == live_obs["account"].shape == (28,)
    assert list(env._obs_features.columns) == list(
        attach_reachable_r(select_obs_columns(features), bars, features).columns
    )
    assert "reachable_r" in env._obs_features.columns
    assert "M5_last_swing_high" not in env._obs_features.columns
    np.testing.assert_allclose(env_obs["account"], live_obs["account"])


def test_reachable_r_is_room_over_the_structural_stop() -> None:
    idx = pd.date_range("2024-01-02 16:30", periods=4, freq="1min")
    nxt = pd.date_range("2024-01-03 16:30", periods=4, freq="1min")
    index = idx.append(nxt)
    close = pd.Series(100.0, index=index)
    bars = pd.DataFrame(
        {"open": close, "high": close + 5.0, "low": close - 5.0, "close": close},
        index=index,
    )
    features = pd.DataFrame(
        {
            "atr_5": 1.0,
            "po3_manipulation_low": 98.0,
            "po3_manipulation_high": 110.0,
            "po3_distribution_direction": 1.0,
        },
        index=index,
    )
    series = attach_reachable_r(features[["atr_5"]], bars, features)["reachable_r"]
    # First session has no completed range yet. The next session's stop is 2 points
    # and the prior session range is 10, so the room is 10 / 2.
    assert float(series.iloc[0]) == 0.0
    assert float(series.iloc[-1]) == np.log1p(5.0)  # observed values are log-compressed


def test_reachable_r_validity_separates_unknown_from_valid_zero() -> None:
    idx = pd.date_range("2024-01-02 16:30", periods=4, freq="1min").append(
        pd.date_range("2024-01-03 16:30", periods=4, freq="1min")
    )
    close = pd.Series(100.0, index=idx)
    bars = pd.DataFrame({"open": close, "high": close, "low": close, "close": close}, index=idx)
    features = pd.DataFrame(
        {
            "atr_5": 1.0,
            "po3_manipulation_low": 98.0,
            "po3_manipulation_high": 102.0,
            "po3_distribution_direction": 1.0,
        },
        index=idx,
    )
    obs = pd.DataFrame({"ema_9": 0.0}, index=idx)

    legacy = attach_reachable_r(obs, bars, features)
    with_validity = attach_reachable_r(obs, bars, features, include_validity_mask=True)

    assert list(legacy.columns) == ["ema_9", "reachable_r"]
    assert list(with_validity.columns) == ["ema_9", "reachable_r", "reachable_r_valid"]
    np.testing.assert_array_equal(with_validity["reachable_r"], legacy["reachable_r"])
    assert with_validity["reachable_r"].eq(0.0).all()
    assert with_validity["reachable_r_valid"].iloc[:4].eq(0.0).all()
    assert with_validity["reachable_r_valid"].iloc[4:].eq(1.0).all()


def test_reachability_uses_dst_aware_new_york_session_window() -> None:
    # On 2025-03-10 New York is already on daylight time while Helsinki is
    # still on standard time: 08:30 Chicago is therefore 15:30 Helsinki.
    idx = pd.date_range("2025-03-10 15:30+03:00", periods=4, freq="1min").append(
        pd.date_range("2025-03-11 15:30+03:00", periods=4, freq="1min")
    )
    close = pd.Series(100.0, index=idx)
    bars = pd.DataFrame(
        {"open": close, "high": close + 5.0, "low": close - 5.0, "close": close}, index=idx
    )
    atr = pd.Series(1.0, index=idx)

    distances = max_tp_distance(
        bars,
        atr,
        session_tz="America/Chicago",
        source_clock_model="europe_helsinki",
    )

    assert distances.iloc[:4].isna().all()
    assert distances.iloc[4:].eq(10.0).all()


def test_reachability_remains_unknown_when_bars_have_no_new_york_session() -> None:
    idx = pd.date_range("2025-01-06 00:00", periods=4, freq="1min", tz="UTC")
    close = pd.Series(100.0, index=idx)
    bars = pd.DataFrame(
        {"open": close, "high": close + 5.0, "low": close - 5.0, "close": close}, index=idx
    )

    distances = max_tp_distance(
        bars,
        pd.Series(1.0, index=idx),
        session_tz="America/New_York",
        source_clock_model="native",
    )

    assert distances.isna().all()


def test_reachability_falls_back_to_higher_timeframe_day_bias() -> None:
    index = pd.date_range("2024-01-02 16:30", periods=4, freq="1min").append(
        pd.date_range("2024-01-03 16:30", periods=2, freq="1min")
    )
    close = pd.Series(100.0, index=index)
    bars = pd.DataFrame(
        {"open": close, "high": close + 5.0, "low": close - 5.0, "close": close},
        index=index,
    )
    features = pd.DataFrame(
        {
            "atr_5": 1.0,
            "po3_manipulation_low": 98.0,
            "po3_manipulation_high": 104.0,
            "htf_day_bias": -1.0,
        },
        index=index,
    )

    reachable = max_tp_distance(bars, features["atr_5"])
    obs = attach_reachable_r(features, bars, features)

    assert reachable.iloc[4:].eq(10.0).all()
    assert obs["reachable_r"].iloc[4:].eq(np.log1p(2.5)).all()


def test_reachability_allows_trade_before_any_session_range_is_known() -> None:
    assert rr_reaches(100.0, 98.0, 10.0, float("nan"))
    assert rr_reaches(100.0, 98.0, 10.0, float("inf"))
