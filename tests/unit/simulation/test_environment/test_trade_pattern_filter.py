from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from decisioning.trade_setup import (
    NO_TRADE_ID,
    TradeSetupActionSchema,
    trade_setup_candidate_id,
    trade_setup_center,
)
from features.context.trade_setup_candidates import trade_setup_candidate_feature_columns
from simulation import entry_candidate_mask
from simulation.backtest import run_backtest
from simulation.environment.bundles import build_env_bundle
from simulation.environment.entries import orders
from simulation.environment.env import TradingEnv
from trading.execution import CostModel
from trading.orders import OrderGeometry, entries, place_strategy_order
from trading.orders.targets import target_menu
from trading.strategies import BaselineStrategy


def _market_inputs(*, periods: int = 16) -> tuple[pd.DataFrame, pd.DataFrame]:
    index = pd.date_range("2025-01-06 14:30", periods=periods, freq="1min", tz="UTC")
    close = np.full(periods, 20_000.0)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 2.0,
            "low": close - 2.0,
            "close": close,
            "spread": 0.6,
            "session_id": 0,
        },
        index=index,
    )
    features = pd.DataFrame(
        0.0,
        index=index,
        columns=[name for _, name in trade_setup_candidate_feature_columns()],
    )
    features["entry_idea_fvg_retest_M5_long"] = 1.0
    features["M5_fvg_bull_retest_confirmed_at_time_ns"] = float(index[0].value)
    features["M5_fvg_bull_retest_origin_time_ns"] = float(index[0].value - 300_000_000_000)
    features["last_swing_low"] = close - 20.0
    features["last_swing_high"] = close + 40.0
    return bars, features


def _setup_action(env: TradingEnv, candidate_id: int) -> np.ndarray[Any, Any]:
    schema = env.action_schema
    assert isinstance(schema, TradeSetupActionSchema)
    action = np.zeros(schema.width, dtype=np.float32)
    action[schema.indices["trade_setup"]] = trade_setup_center(candidate_id)
    return action


def _env(bars: pd.DataFrame, features: pd.DataFrame, **kwargs: Any) -> TradingEnv:
    return TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        strategy_actions=True,
        trade_setup_actions=True,
        open_manipulation_bars=0,
        max_episode_steps=4,
        episodic=False,
        **kwargs,
    )


def _fixed_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every order a valid 20-point stop so only the pattern filter can refuse it."""

    def place(*_args: Any, **kwargs: Any) -> OrderGeometry:
        entry = float(kwargs["entry_price"]) if "entry_price" in kwargs else 20_000.0
        return OrderGeometry(
            sl_price=entry - 20.0,
            tp_price=entry + 40.0,
            sl_ref="test",
            tp_ref="test",
            sl_buffer=0.0,
            planned_rr=2.0,
            exit_mode="structural",
            manipulation="",
            n_sl=1,
            n_tp=1,
            rejected=False,
            reject_kind="",
        )

    monkeypatch.setattr(orders, "place_strategy_order", place)
    monkeypatch.setattr(entry_candidate_mask, "place_strategy_order", place)


def test_disallowed_setup_is_rejected_and_allowed_setup_opens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fixed_stop(monkeypatch)
    bars, features = _market_inputs()
    setup_id = trade_setup_candidate_id("fvg_retest", "M5", 1)

    blocked = _env(
        bars, features, trade_pattern_filter=True, allowed_trade_patterns=[{"setup": "po3"}]
    )
    blocked.reset(seed=7)
    blocked.step(_setup_action(blocked, setup_id))
    rejections = [e for e in blocked.trade_log if e.get("type") == "reject"]
    # The candidate is hidden from the mask, so the policy's pick is refused as inactive.
    assert any(e.get("entry_rejection_reason") == "trade_setup_inactive" for e in rejections)
    assert not any(e.get("type") == "order_fill" for e in blocked.trade_log)

    allowed = _env(
        bars,
        features,
        trade_pattern_filter=True,
        allowed_trade_patterns=({"setup": "fvg_retest", "timeframe": "M5", "direction": "long"},),
    )
    allowed.reset(seed=7)
    allowed.step(_setup_action(allowed, setup_id))
    assert any(e.get("type") == "order_fill" for e in allowed.trade_log)
    assert allowed._entry_diag["rejected_pattern"] == 0


def test_filter_requires_trade_setup_identity() -> None:
    bars, features = _market_inputs()
    with pytest.raises(ValueError, match="trade_pattern_filter requires trade_setup_actions"):
        TradingEnv(
            bars=bars,
            features=features,
            obs_window=1,
            trade_pattern_filter=True,
            allowed_trade_patterns=({"setup": "po3"},),
            episodic=False,
        )


def test_naive_helsinki_labels_use_the_source_clock() -> None:
    bars, features = _market_inputs()
    # 16:30 Helsinki = 08:30 Chicago, so the first session, not the middle one.
    labels = pd.date_range("2025-01-06 16:30", periods=len(bars), freq="1min")
    bars, features = bars.set_axis(labels), features.set_axis(labels)
    env = _env(
        bars,
        features,
        source_clock_model="europe_helsinki",
        trade_pattern_filter=True,
        allowed_trade_patterns=({"session": "first"},),
    )
    env.reset(seed=7)
    env.step(_setup_action(env, trade_setup_candidate_id("fvg_retest", "M5", 1)))
    assert env._entry_diag["rejected_pattern"] == 0


def test_bundle_env_computes_the_same_pattern_context(tmp_path: Path) -> None:
    bars, features = _market_inputs()
    settings = {"strategy_actions": True, "trade_setup_actions": True, "obs_window": 1}
    config = OmegaConf.create(
        {
            "env": settings,
            "data": {"raw_dir": str(tmp_path), "m1_files": {}, "tick_files": {}},
        }
    )
    bundle_path = build_env_bundle(
        tmp_path,
        bars,
        features,
        config,
        raw_columns=BaselineStrategy().raw_columns,
        feature_config_hash="pattern-filter-v1",
        tickbook=None,
        pre_ny_by_date=None,
    )
    filtered = {"trade_pattern_filter": True, "allowed_trade_patterns": ({"setup": "po3"},)}
    frames = _env(bars, features, **filtered)
    shared = TradingEnv.from_bundle(
        bundle_path,
        open_manipulation_bars=0,
        max_episode_steps=4,
        episodic=False,
        **settings,
        **filtered,
    )

    assert shared._pattern_times.equals(frames._pattern_times)
    np.testing.assert_array_equal(shared._pattern_h1_trend, frames._pattern_h1_trend)
    np.testing.assert_array_equal(shared._pattern_atr_m15, frames._pattern_atr_m15)


def test_trade_setup_mask_offers_only_tradable_candidates_and_matches_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fixed_stop(monkeypatch)
    bars, features = _market_inputs()
    setup_id = trade_setup_candidate_id("fvg_retest", "M5", 1)
    allowed_patterns = ({"setup": "fvg_retest", "timeframe": "M5", "direction": "long"},)

    disallowed = _env(
        bars, features, trade_pattern_filter=True, allowed_trade_patterns=[{"setup": "po3"}]
    )
    disallowed.reset(seed=7)
    mask = disallowed._trade_setup_mask_for_step()
    assert mask[setup_id] == 0.0
    assert mask[NO_TRADE_ID] == 1.0

    allowed = _env(
        bars, features, trade_pattern_filter=True, allowed_trade_patterns=allowed_patterns
    )
    allowed.reset(seed=7)
    assert allowed._trade_setup_mask_for_step()[setup_id] == 1.0

    monkeypatch.setattr(allowed, "_news_spike_blocked", lambda step_idx: True)
    blocked = allowed._trade_setup_mask_for_step()
    np.testing.assert_array_equal(blocked, np.eye(len(blocked), dtype=np.float32)[NO_TRADE_ID])

    # Replay must show the same mask for the same bars as the environment.
    costs = CostModel(spread_points=0.0, point_size=0.01, commission_per_lot=0.0)
    schema = allowed.action_schema
    assert isinstance(schema, TradeSetupActionSchema)
    hold_action = np.zeros(schema.width, dtype=np.float32)
    hold_action[schema.indices["trade_setup"]] = trade_setup_center(NO_TRADE_ID)
    seen: list[np.ndarray[Any, Any]] = []

    def hold(observation: Any) -> np.ndarray[Any, Any]:
        seen.append(np.asarray(observation["trade_setup_mask"]).copy())
        return hold_action

    run_backtest(
        bars,
        features,
        hold,
        obs_window=1,
        cost_model=costs,
        hold_on_zero=True,
        block_overnight=False,
        trade_setup_actions=True,
        trade_setup_action_schema=schema,
        trade_pattern_filter=True,
        allowed_trade_patterns=allowed_patterns,
    )
    # Replay decides on a contiguous run of bars ending at the last bar (warm-up is skipped).
    first_bar = len(bars) - len(seen)
    assert 0 <= first_bar < len(bars)
    replay_env = _env(
        bars, features, trade_pattern_filter=True, allowed_trade_patterns=allowed_patterns
    )
    replay_env.reset(seed=7)
    for offset, replay_mask in enumerate(seen):
        np.testing.assert_array_equal(
            replay_mask, replay_env._trade_setup_mask_for_step(first_bar + offset)
        )


def test_action_is_judged_against_the_offered_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    _fixed_stop(monkeypatch)
    bars, features = _market_inputs()
    setup_id = trade_setup_candidate_id("fvg_retest", "M5", 1)
    env = _env(bars, features, entry_cooldown_bars=15, max_entries_per_session=3)
    env.reset(seed=7)
    # A close inside the step starts the cooldown after the policy already saw the setup.
    env._cooldown_until_bar = env.step_idx + 15
    _, _, _, _, info = env.step(_setup_action(env, setup_id))
    assert info["trade_setup_eligible"] is True
    assert not any(e.get("type") == "order_fill" for e in env.trade_log)
    assert env._entry_diag["rejected_cooldown"] == 1


def test_stop_filter_limits_the_order_to_allowed_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    near, far = ("near", 19_990.0, 10.0), ("far", 19_950.0, 50.0)
    monkeypatch.setattr(entries, "stop_menu", lambda *_a, **_k: ([near, far], []))
    monkeypatch.setattr(entries, "target_menu", lambda **_k: [("t", 20_100.0, 100.0)])
    _, features = _market_inputs()

    def place(**kwargs: Any) -> OrderGeometry:
        return place_strategy_order(
            BaselineStrategy(),
            direction=1,
            entry_price=20_000.0,
            feat_row=features.iloc[0],
            min_dist=1.0,
            sl_fraction=1.0,
            tp_fraction=0.5,
            exit_mode="structural",
            buffer_pts=0.0,
            max_tp_distance=float("nan"),
            **kwargs,
        )

    assert place().sl_price == near[1]
    assert place(stop_allowed=lambda sl: sl == far[1]).sl_price == far[1]
    refused = place(stop_allowed=lambda _sl: False)
    assert refused.sl_price is None
    assert refused.reject_kind == "pattern"


def test_mask_hides_a_setup_with_no_allowed_stop() -> None:
    bars, features = _market_inputs()
    setup_id = trade_setup_candidate_id("fvg_retest", "M5", 1)
    # No stop can sit 1000 M15 ATRs away, so the setup must not be offered.
    env = _env(
        bars,
        features,
        trade_pattern_filter=True,
        allowed_trade_patterns=({"setup": "fvg_retest", "stop_atr": [1000, None]},),
    )
    env.reset(seed=7)
    assert env._trade_setup_mask_for_step()[setup_id] == 0.0


def test_swing_stop_sets_the_loss_and_real_levels_from_one_r_set_the_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = ("london_low", 19_995.0, 5.0)
    swing, wider = ("M5_swing_low", 19_990.0, 10.0), ("M15_swing_low", 19_950.0, 50.0)
    stops = [session, swing, wider]
    levels = [
        ("short_of_1r", 20_008.0, 8.0),
        ("first", 20_012.0, 12.0),
        ("further", 20_100.0, 100.0),
    ]
    seen: dict[str, object] = {}

    def targets(**kwargs: object) -> list[tuple[str, float, float]]:
        seen.update(kwargs)
        return [level for level in levels if level[2] >= float(str(kwargs["stop_dist"]))]

    monkeypatch.setattr(entries, "stop_menu", lambda *_a, **_k: (list(stops), []))
    monkeypatch.setattr(entries, "target_menu", targets)
    _, features = _market_inputs()
    strategy = BaselineStrategy()
    strategy.min_reward_risk = 1.0

    def place(tp_fraction: float, exit_mode: str = "structural") -> OrderGeometry:
        return place_strategy_order(
            strategy,
            direction=1,
            entry_price=20_000.0,
            feat_row=features.iloc[0],
            min_dist=1.0,
            sl_fraction=5.0,
            tp_fraction=tp_fraction,
            exit_mode=exit_mode,
            buffer_pts=0.0,
            max_tp_distance=float("nan"),
        )

    # The stop is the nearest swing whatever the policy asks for; the target is its choice.
    near, far = place(0.0), place(1.0)
    assert (near.sl_price, near.tp_price) == (swing[1], 20_012.0)
    assert (far.sl_price, far.tp_price) == (swing[1], 20_100.0)
    assert seen["include_projections"] is False
    assert place(0.0, "ema_21").exit_mode == "structural"  # no signal exit

    stops[:] = [session]  # no swing level: the nearest structural level stands in
    assert place(0.0).sl_price == session[1]

    levels[:] = [("short_of_1r", 20_004.0, 4.0)]
    assert place(0.0).reject_kind == "tp"


def test_real_levels_exclude_projections_and_empty_zones() -> None:
    row = pd.Series(
        {
            "last_swing_low": 19_900.0,
            "standard_deviation_level_neg_2_price": 19_800.0,
            "ifvg_bull_high": 0.0,
        }
    )

    def levels(include_projections: bool) -> list[float]:
        menu = target_menu(
            direction=-1,
            entry_price=20_000.0,
            row=row,
            stop_dist=0.0,
            max_tp_distance=float("nan"),
            include_projections=include_projections,
        )
        return [price for _, price, _ in menu]

    assert levels(include_projections=False) == [19_900.0]
    assert levels(include_projections=True) == [19_900.0, 19_800.0]


@pytest.mark.parametrize(
    ("min_reward_risk", "mode", "locked"), [(1.0, "fixed", True), (None, "trailing", False)]
)
def test_structural_exits_keep_the_stop_where_the_trade_was_opened(
    min_reward_risk: float | None, mode: str, locked: bool
) -> None:
    bars, features = _market_inputs()
    env = TradingEnv(bars=bars, features=features, obs_window=1, block_overnight=False)
    env.reset()
    env.strategy.min_reward_risk = min_reward_risk
    env._selected_sl_mode, env._sl_mode_explicit = "trailing", False

    price = float(bars["close"].iloc[0])

    env._open_entry_position(1, price, price, 0.1, price - 10.0)
    env._initialize_open_position(
        discrete_action=1,
        risk_frac=0.001,
        rr_ratio=1.0,
        entry_price=price,
        sl_price=price - 10.0,
        tp_price=price + 20.0,
        placed=None,
        feat_row=features.iloc[0],
        fill_time=bars.index[0],
        session_id=0,
        entry_candidate=None,
        bar_time=bars.index[0],
        signal_bar_idx=0,
    )

    assert env.position is not None
    assert (env.position.sl_mode, env.position.sl_mode_overridden) == (mode, locked)


def test_zone_setup_stop_is_the_nearest_swing_beyond_the_zone() -> None:
    row = pd.Series(
        {
            "M5_ob_bear_active": 1.0,
            "M5_ob_bear_low": 104.0,
            "M5_ob_bear_high": 106.0,
            "last_swing_high": 105.0,  # M1 swing inside the zone
            "M3_last_swing_high": 108.0,  # nearest one above it
            "M5_last_swing_high": 140.0,
            "swing_high_unswept_4": 107.0,  # older M1 swing, nearer to the zone
            "H4_last_swing_low": 80.0,
        },
        name=pd.Timestamp("2025-01-06 15:00", tz="UTC"),
    )

    def place(min_dist: float, atr_mult: float = 0.0, atr_cap: float = 0.0) -> OrderGeometry:
        return place_strategy_order(
            SimpleNamespace(
                min_reward_risk=1.0,
                min_stop_setup_atr_mult=atr_mult,
                max_stop_setup_atr_mult=atr_cap,
                sl_candidates=lambda **_: [],
            ),
            direction=-1,
            entry_price=102.0,
            feat_row=row,
            min_dist=min_dist,
            sl_fraction=1.0,
            tp_fraction=0.0,
            exit_mode="structural",
            buffer_pts=0.0,
            max_tp_distance=100.0,
            htf=("M3", "M5", "H4"),
            trade_setup=SimpleNamespace(idea="order_block", setup_timeframe="M5"),
        )

    order = place(1.0)
    assert order.sl_price == 107.0
    assert order.sl_ref == "M1_swing_high_unswept_4"
    # 107 is 5 points away: below the minimum there is no trade, not a stop at 108.
    assert place(5.5).rejected and place(5.5).reject_kind == "sl"
    # The setup is on M5, so its own timeframe's ATR is the minimum.
    row["atr_points"], row["M5_atr_points"] = 50.0, 4.0
    assert place(1.0, atr_mult=1.0).sl_price == 107.0
    row["M5_atr_points"] = 6.0
    assert place(1.0, atr_mult=1.0).reject_kind == "sl"
    # The 5-point stop is wider than 3 ATR of 1.6, so there is no trade; 3 ATR of 1.7 allows it.
    row["M5_atr_points"] = 1.6
    assert place(1.0, atr_cap=3.0).reject_kind == "sl"
    row["M5_atr_points"] = 1.7
    assert place(1.0, atr_cap=3.0).sl_price == 107.0
