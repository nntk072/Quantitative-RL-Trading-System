"""The native environment builder: whole-unit mapping and the multi-symbol manager (NATIVE-ENVIRONMENT, D-82, D-83).

These tests use no compiled extension: the unit helpers and the manager's routing are plain Python.
"""

from __future__ import annotations

from typing import Any

import pytest

from simulation.environment.native_environment_builder import (
    MultiSymbolNativeEpisode,
    NativeBuildRefused,
    _cents,
    _whole,
)


class _FakeEpisode:
    """Records the actions it receives and returns a tuple shaped like ``NativeEpisode.step``."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.received: list[Any] = []

    def reset(self, seed: int | None = None) -> dict[str, str]:
        return {"symbol": self.name, "seed": str(seed)}

    def step(self, action: Any) -> tuple[str, float, bool, bool, dict[str, Any]]:
        self.received.append(action)
        return (self.name, float(action), False, False, {"symbol": self.name})


def test_whole_accepts_integral_values_and_refuses_fractional_ones_by_name() -> None:
    assert _whole(2.0, "lot steps") == 2
    with pytest.raises(NativeBuildRefused) as refusal:
        _whole(0.3, "lot steps")
    assert refusal.value.reason == "lot_resolution"


def test_cents_refuses_a_fraction_of_a_cent_rather_than_rounding_it() -> None:
    assert _cents(1.25, "commission") == 12_500
    with pytest.raises(NativeBuildRefused) as refusal:
        _cents(0.000001, "commission")
    assert refusal.value.reason == "cents_resolution"


def _fake_episodes() -> dict[str, Any]:
    return {"US100": _FakeEpisode("US100"), "US500": _FakeEpisode("US500")}


def test_multi_symbol_routes_each_symbol_its_own_action() -> None:
    episodes = _fake_episodes()
    manager = MultiSymbolNativeEpisode(episodes)
    results = manager.step({"US100": 3, "US500": 7})
    assert results["US100"][1] == 3.0
    assert results["US500"][1] == 7.0
    assert episodes["US100"].received == [3]
    assert episodes["US500"].received == [7]


def test_multi_symbol_refuses_a_missing_or_extra_symbol_action() -> None:
    manager = MultiSymbolNativeEpisode(_fake_episodes())
    with pytest.raises(ValueError):
        manager.step({"US100": 0})
    with pytest.raises(ValueError):
        manager.step({"US100": 0, "US500": 0, "EURUSD": 0})


def test_multi_symbol_needs_at_least_one_symbol() -> None:
    with pytest.raises(ValueError):
        MultiSymbolNativeEpisode({})


def test_multi_symbol_reset_returns_each_symbols_observation() -> None:
    manager = MultiSymbolNativeEpisode(_fake_episodes())
    observed = manager.reset(seed=5)
    assert observed == {
        "US100": {"symbol": "US100", "seed": "5"},
        "US500": {"symbol": "US500", "seed": "5"},
    }


def _setup_env(*, entry_execution: bool, strategy: bool = False) -> Any:
    from types import SimpleNamespace

    schema = SimpleNamespace(
        has_sl_mode=True,
        has_tp_mode=False,
        has_multi_tp=True,
        has_simplex=False,
        has_entry_execution=entry_execution,
    )
    return SimpleNamespace(
        action_schema=schema,
        trade_setup_actions=not strategy,
        strategy_actions=strategy,
        risk_frac_range=(0.1, 0.5),
        allow_ema_exit=True,
        sl_mode="atr",
        tp_mode="rr",
        allow_agent_tp_mode=False,
        sl_mode_defer_threshold=0.2,
        tp_mode_defer_threshold=0.3,
        limit_order_max_offset_atr=1.5,
        limit_order_max_ttl_bars=4,
        sl_buffer_pts=2.0,
        cost_model=SimpleNamespace(point_size=0.25),
        _target_timeframes=["H1", "D1"],
        rr_ratio_range=(1.0, 3.0),
        allow_multi_tp=True,
        allow_simplex=False,
        ema_runner_fraction=0.5,
        limit_order_require_trade_through=True,
        min_sl_points=5.0,
        min_sl_atr_mult=2.0,
        _n_bars=2,
        _max_tp_dist=[10.0],
    )


def test_trade_setup_spec_entry_limits_follow_schema() -> None:
    from simulation.environment.native_trade_setup_bridge import trade_setup_spec

    with_entry = trade_setup_spec(_setup_env(entry_execution=True))
    assert with_entry["params"]["entry_limits"] == {"max_offset_atr": 1.5, "max_ttl_bars": 4}
    assert with_entry["placement"]["htf"] == ["H1", "D1"]
    assert with_entry["has_entry_execution"] is True
    without = trade_setup_spec(_setup_env(entry_execution=False, strategy=True))
    assert without["params"]["entry_limits"] is None


def test_trade_setup_spec_refuses_missing_schema() -> None:
    from types import SimpleNamespace

    from simulation.environment.native_trade_setup_bridge import trade_setup_spec

    with pytest.raises(ValueError, match="trade_setup_actions"):
        trade_setup_spec(SimpleNamespace(action_schema=None))
    env = _setup_env(entry_execution=False)
    env.trade_setup_actions = False
    with pytest.raises(ValueError, match="strategy_actions"):
        trade_setup_spec(env)


def test_trade_setup_bars_and_attach(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from simulation.environment import candidate_geometry_observation as geometry
    from simulation.environment import native_trade_setup_bridge as bridge

    row = SimpleNamespace(index={"b": 1, "a": 0}, _values=[1.0, 2.0], decision_at_ms=7)
    env = _setup_env(entry_execution=False)
    env._feature_row_at = lambda index: row
    atrs: list[float | None] = [None, 4.0]
    monkeypatch.setattr(geometry, "_resolve_atr", lambda _row: atrs.pop(0))
    monkeypatch.setattr(
        bridge, "_strategy_reads", lambda _env, _direction, _row: ([("sl", 9.0)], 8.0, "f")
    )
    monkeypatch.setattr(bridge, "_entry_reference", lambda _env, _direction, _row: 6.0)
    monkeypatch.setattr(bridge, "native_trade_setup_mask", lambda _env, _index: [1, 0])
    bars = bridge.trade_setup_bars(env)
    assert [bar["columns"] for bar in bars] == [[("a", 1.0), ("b", 2.0)]] * 2
    assert bars[0]["decision_ns"] == 7_000_000
    assert bars[0]["min_dist"] == 5.0
    assert bars[0]["atr"] != bars[0]["atr"]
    assert bars[0]["max_tp_distance"] == 10.0
    assert bars[1]["min_dist"] == 8.0
    assert bars[1]["max_tp_distance"] != bars[1]["max_tp_distance"]
    assert bars[0]["strategy_long"]["manipulation_filter"] == "f"
    received: list[Any] = []
    native = SimpleNamespace(attach_trade_setup=lambda spec, built: received.append((spec, built)))
    atrs[:] = [None, 4.0]
    bridge.attach_trade_setup(native, env)
    assert len(received) == 1 and len(received[0][1]) == 2


def _builder_env(**overrides: Any) -> Any:
    from types import SimpleNamespace

    import numpy as np

    guard = SimpleNamespace(
        daily_loss_limit_pct=0.05,
        soft_daily_loss_limit_pct=0.03,
        max_loss_limit_initial_pct=0.1,
        soft_max_loss_limit_initial_pct=0.06,
        trailing_dd_limit=0.04,
        soft_trailing_dd_limit=0.02,
        max_drawdown_mode="static",
    )
    values: dict[str, Any] = {
        "cost_model": SimpleNamespace(point_size=0.25),
        "_bundle_arrays": {"bar_time_ns": [10, 20]},
        "_spread_arr": np.array([2.0, 1.0]),
        "_minutes_per_step": 1,
        "_n_bars": 2,
        "_open_arr": [100.0, 100.25],
        "_high_arr": [101.0, 101.0],
        "_low_arr": [99.0, 99.5],
        "_close_arr": [100.5, 100.75],
        "_features_arr": np.array([[1.0, float("nan"), 2.0], [100.25, 100.0, 99.5]]),
        "_features_col_to_idx": {"last_swing_high": 0, "atr": 1, "last_swing_low": 2},
        "guardrails": guard,
        "initial_balance": 100000.0,
        "reward_mode": "survival",
        "use_sweep_reward": False,
        "reward_fn": SimpleNamespace(
            scale=2.0, eta=0.1, soft_band_weight=0.05, breach_penalty=-3.0
        ),
        "fixed_risk_usd": 100.0,
        "episodic": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_native_bars_and_features_map_whole_units() -> None:
    from simulation.environment import native_environment_builder as builder

    env = _builder_env()
    bars = builder.native_bars(env)
    assert [bar["time_ns"] for bar in bars] == [10, 20]
    assert bars[0]["close_time_ns"] == 10 + builder.NS_PER_MINUTE
    assert bars[0]["spread_ticks"] == 2
    assert builder.native_features(env) == [[1.0, None, 2.0], [100.25, 100.0, 99.5]]


def test_native_bars_refuse_bad_spread_and_times() -> None:
    import numpy as np

    from simulation.environment import native_environment_builder as builder

    with pytest.raises(NativeBuildRefused, match="spread"):
        builder.native_bars(_builder_env(_spread_arr=np.array([float("nan"), 1.0])))
    with pytest.raises(NativeBuildRefused, match="spread"):
        builder.native_bars(_builder_env(_spread_arr=np.array([0.5, 1.0])))
    with pytest.raises(NativeBuildRefused, match="strictly increasing"):
        builder.native_bars(_builder_env(_bundle_arrays={"bar_time_ns": [20, 10]}))


def test_bar_times_fall_back_to_the_bar_index() -> None:
    import pandas as pd

    from simulation.environment import native_environment_builder as builder

    index = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 00:01"], tz="UTC")
    env = _builder_env(_bundle_arrays=None, bars=pd.DataFrame({"x": [1, 2]}, index=index))
    times = builder._bar_times_ns(env)
    assert int(times[1] - times[0]) == builder.NS_PER_MINUTE


def test_column_atr_and_swing_grid_checks() -> None:
    import numpy as np

    from simulation.environment import native_environment_builder as builder

    env = _builder_env()
    assert builder._column(env, "atr") == 1
    assert builder._atr_column(env) == "atr"
    builder._check_swing_grid(env)
    with pytest.raises(NativeBuildRefused, match="not in the feature set"):
        builder._column(env, "missing")
    with pytest.raises(NativeBuildRefused, match="ATR column"):
        builder._atr_column(
            _builder_env(_features_col_to_idx={"last_swing_high": 0, "last_swing_low": 2})
        )
    off_grid = _builder_env(_features_arr=np.array([[1.1, 1.0, 1.0], [1.0, 1.0, 1.0]]))
    with pytest.raises(NativeBuildRefused, match="integer tick grid"):
        builder._check_swing_grid(off_grid)


def test_guardrail_limits_band_fields_and_breach_spec() -> None:
    from simulation.environment import native_environment_builder as builder

    env = _builder_env()
    limits = builder._guardrail_limits(env)
    assert limits["max_loss"] == pytest.approx(10000.0)
    assert limits["anchor"] == "static"
    fields = builder._band_fields(env)
    assert fields["soft_max_loss_usd"] == pytest.approx(6000.0)
    assert fields["soft_trailing_dd"] == pytest.approx(0.02)
    spec = builder._breach_spec(env, limits)
    assert spec["breach_penalty"] == -1.0
    assert spec["max_loss_allowance_cents"] is None
    trailing = dict(limits, anchor="intraday_trailing")
    spec = builder._breach_spec(_builder_env(reward_mode="pnl"), trailing)
    assert spec["breach_penalty"] == -3.0
    assert spec["max_loss_floor_cents"] is None
    assert spec["max_loss_allowance_cents"] == 100_000_000
    with pytest.raises(NativeBuildRefused, match="max-loss mode"):
        builder._breach_spec(env, dict(limits, anchor=None))
    zero = _builder_env()
    zero.guardrails.soft_max_loss_limit_initial_pct = 0.0
    zero.guardrails.soft_trailing_dd_limit = 0.0
    assert set(builder._band_fields(zero)) == {"max_loss_usd", "trailing_dd_limit"}


@pytest.mark.parametrize(
    ("mode", "kind"),
    [
        ("survival", "survival"),
        ("equity_delta_r", "equity_delta_r"),
        ("equity_log_growth", "equity_log_growth"),
        ("dsr", "dsr"),
        ("pnl", "pnl"),
        ("rr", "rr"),
    ],
)
def test_reward_spec_kinds(mode: str, kind: str) -> None:
    from simulation.environment import native_environment_builder as builder

    assert builder._reward_spec(_builder_env(reward_mode=mode))["kind"] == kind


def test_reward_spec_refusals() -> None:
    from simulation.environment import native_environment_builder as builder
    from simulation.environment.sweep_reward import CompositeReward, SweepConfirmationReward

    composite = CompositeReward(sweep_reward=SweepConfirmationReward())
    sweep_spec = builder._reward_spec(
        _builder_env(reward_mode="dsr", use_sweep_reward=True, reward_fn=composite)
    )
    assert sweep_spec["kind"] == "sweep"
    assert sweep_spec["base"] == "dsr"
    with pytest.raises(NativeBuildRefused, match="not ported"):
        builder._reward_spec(_builder_env(reward_mode="other"))


def test_facade_refuses_unsupported_main_features_by_name() -> None:
    from types import SimpleNamespace

    from simulation.environment import native_facade as facade

    env = SimpleNamespace(
        reset_start_mode="unknown_mode",
        trade_pattern_filter=True,
        guardrails=SimpleNamespace(max_room_risk_frac=0.5),
    )
    reasons = facade.refusals(env)
    assert "reset_start_mode_unknown_mode" in reasons
    assert facade.TRADE_PATTERN_FILTER not in reasons
    assert facade.MAX_ROOM_RISK_FRAC not in reasons
    for mode in ("first_bar", "random_session"):
        clean = SimpleNamespace(
            reset_start_mode=mode,
            trade_pattern_filter=True,
            guardrails=SimpleNamespace(max_room_risk_frac=0.0),
        )
        assert facade.refusals(clean) == []


def test_reward_spec_maps_equity_log_growth_drawdown() -> None:
    from types import SimpleNamespace

    from simulation.environment import native_environment_builder as builder

    fn = SimpleNamespace(
        scale=100.0,
        peak_drawdown_weight=0.5,
        daily_drawdown_weight=1.0,
        breach_penalty=-10.0,
        daily_room_weight=0.2,
        max_loss_room_weight=0.3,
        daily_room_start=0.5,
        daily_room_end=0.8,
        max_loss_room_start=0.5,
        max_loss_room_end=0.8,
        entry_friction_weight=0.05,
        entry_friction_free=1,
        realized_r_weight=0.25,
    )
    spec = builder._reward_spec(
        _builder_env(
            reward_mode="equity_log_growth_drawdown",
            reward_fn=fn,
            entry_rules_active=True,
        )
    )
    assert spec["kind"] == "equity_log_growth_drawdown"
    assert spec["entry_friction_weight"] == 0.05
    assert spec["entry_friction_free"] == 1
    assert spec["realized_r_weight"] == 0.25
