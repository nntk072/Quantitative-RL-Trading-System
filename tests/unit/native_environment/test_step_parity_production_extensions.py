"""Step-level parity tests for ported native environment extensions.

Covers:
1. Non-trade-setup ``account-state-v2`` and multi-target TP ladders (``tp_hit_mask`` & ``distance_to_tp1..3``).
2. ``use_sweep_reward=True`` and ``CompositeReward`` with ``PO3Reward`` and ``DistributionReward``.
3. ``entry_state_machine=True`` with ``entry_state_observation=True`` (v1 width 10 and v2 width 32).
4. ``trade_setup_actions=True`` with ``trade_pattern_filter=True``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import simulation.environment.native_facade as facade
from simulation.environment.distribution_reward import DistributionReward
from simulation.environment.env import TradingEnv
from simulation.environment.po3_reward import PO3Reward
from tests.unit.native_environment.test_step_parity_production_bar_mode import (
    BARS,
    COST,
    _bars,
    _trade_setup_features,
)
from tests.unit.native_environment.test_step_parity_production_stop_modes import (
    EOD_RISK,
    _explicit_actions,
    _features,
    _ReferenceStrategy,
)
from tests.unit.native_environment.test_step_parity_production_strategy_actions import (
    _actions,
    _ContextStrategy,
)

pytest.importorskip("qrl_native")


def _build_pair(
    monkeypatch: pytest.MonkeyPatch,
    factory: Any,
    *,
    allow_entry_decoding: bool = False,
) -> tuple[TradingEnv, TradingEnv]:
    reference = factory(False)
    if allow_entry_decoding:
        original = facade.refusals
        monkeypatch.setattr(
            facade,
            "refusals",
            lambda env: [name for name in original(env) if name != facade.ENTRY_DECODING],
        )
        try:
            native = factory(True)
        finally:
            monkeypatch.setattr(facade, "refusals", original)
    else:
        native = factory(True)
    return reference, native


def test_account_state_v2_without_trade_setup_matches_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``account-state-v2`` works on the strategy path (without ``trade_setup_actions``)."""
    nonzero_open = 0
    for seed in (1, 2, 3):
        bars = _bars(seed)
        features = _trade_setup_features(bars)

        def _make(native_flag: bool, bars: Any = bars, features: Any = features) -> TradingEnv:
            return TradingEnv(
                bars=bars,
                features=features,
                obs_window=1,
                strategy_actions=True,
                trade_setup_actions=False,
                allow_agent_sl_mode=False,
                open_manipulation_bars=0,
                block_overnight=False,
                max_episode_steps=BARS,
                episodic=True,
                use_sweep_reward=False,
                cost_model=COST,
                tick_execution_required=False,
                allow_ema_exit=False,
                strategy=_ContextStrategy(),
                native_environment=native_flag,
                observation_schema_version="account-state-v2",
                normalize_account=True,
                eod_risk=EOD_RISK,
            )

        ref, nat = _build_pair(monkeypatch, _make, allow_entry_decoding=True)
        obs_py, _ = ref.reset(seed=seed)
        obs_nat, _ = nat.reset(seed=seed)
        assert obs_py["account"].shape == (28,)
        np.testing.assert_allclose(obs_py["account"], obs_nat["account"], atol=1e-5, rtol=1e-5)
        for _, action in _actions(seed):
            obs_py, rew_py, done_py, trunc_py, info_py = ref.step(action)
            obs_nat, rew_nat, done_nat, trunc_nat, info_nat = nat.step(action)
            assert round(float(info_py["equity"]) * 100) == int(info_nat["equity_cents"])
            assert done_py == done_nat and trunc_py == trunc_nat
            assert float(rew_py) == pytest.approx(float(rew_nat), abs=1e-6, rel=1e-6)
            np.testing.assert_allclose(obs_py["account"], obs_nat["account"], atol=1e-5, rtol=1e-5)
            if abs(float(obs_py["account"][1])) > 0.0:
                nonzero_open += 1
            if done_py or trunc_py:
                break
    assert nonzero_open > 0


def test_multi_tp_ladder_account_v2_matches_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-target TP ladders update ``tp_hit_mask`` and ``distance_to_tp1..3`` identically."""
    saw_multi_tp_position = False
    for seed in (1, 2, 3, 4):
        bars = _bars(seed)
        features = _features(bars)
        # Ensure multiple structural targets exist within R:R bounds so multi-TP ladders trigger.
        features["prev_day_high"] = features["close"] + 4.0
        features["prev_day_low"] = features["close"] - 4.0
        features["london_high"] = features["close"] + 6.0
        features["london_low"] = features["close"] - 6.0
        features["asian_high"] = features["close"] + 8.0
        features["asian_low"] = features["close"] - 8.0

        def _make(native_flag: bool, bars: Any = bars, features: Any = features) -> TradingEnv:
            return TradingEnv(
                bars=bars,
                features=features,
                obs_window=1,
                initial_balance=100_000.0,
                episodic=True,
                use_sweep_reward=False,
                cost_model=COST,
                tick_execution_required=False,
                allow_ema_exit=False,
                open_manipulation_bars=0,
                block_overnight=False,
                max_episode_steps=BARS,
                native_environment=native_flag,
                strategy_actions=True,
                trade_setup_actions=True,
                agent_entry_execution=True,
                allow_agent_sl_mode=True,
                allow_multi_tp=True,
                strategy=_ReferenceStrategy(),
                eod_risk=EOD_RISK,
                observation_schema_version="account-state-v2",
                normalize_account=True,
                observation_age_scale_bars=60.0,
            )

        ref, nat = _build_pair(monkeypatch, _make, allow_entry_decoding=True)
        ref.reset(seed=seed)
        nat.reset(seed=seed)
        for base_action in _explicit_actions(seed):
            # trade-setup-entry-execution-action-v2 with allow_multi_tp=True has width 13:
            # (trade_setup, stop, risk, tp1_sel, tp2_sel, tp3_sel, sl_mode, z1, z2, entry_execution, limit_offset_atr, limit_ttl_bars, exit)
            action = np.array(
                [
                    base_action[0],
                    base_action[1],
                    base_action[2],
                    0.2,
                    0.6,
                    1.0,
                    base_action[4],
                    0.0,
                    0.0,
                    base_action[5],
                    base_action[6],
                    base_action[7],
                    base_action[8],
                ],
                dtype=np.float32,
            )
            obs_py, rew_py, done_py, trunc_py, info_py = ref.step(action)
            obs_nat, rew_nat, done_nat, trunc_nat, info_nat = nat.step(action)
            assert round(float(info_py["equity"]) * 100) == int(info_nat["equity_cents"])
            assert done_py == done_nat and trunc_py == trunc_nat
            assert float(rew_py) == pytest.approx(float(rew_nat), abs=1e-6, rel=1e-6)
            np.testing.assert_allclose(obs_py["account"], obs_nat["account"], atol=1e-5, rtol=1e-5)
            if ref.position is not None and (
                ref.position.tp1_price is not None or ref.position.tp2_price is not None
            ):
                saw_multi_tp_position = True
            if done_py or trunc_py:
                break
    assert saw_multi_tp_position


@pytest.mark.parametrize("strategy_kind", ["none", "po3", "distribution"])
def test_sweep_and_composite_strategy_rewards_match_python(
    monkeypatch: pytest.MonkeyPatch,
    strategy_kind: str,
) -> None:
    """``use_sweep_reward=True`` and ``CompositeReward`` (with PO3/Distribution) match Python."""
    nonzero_rewards = 0
    for seed in (1, 2, 3):
        bars = _bars(seed)
        features = _trade_setup_features(bars)
        features["london_high"] = features["close"] + 1.0
        features["london_low"] = features["close"] - 1.0
        features["asian_high"] = features["close"] + 0.5
        features["asian_low"] = features["close"] - 0.5
        features["po3_manipulation_active"] = 0.0
        features["po3_manipulation_end"] = 1.0
        features["po3_distribution"] = 1.0

        def _make_sr() -> Any:
            if strategy_kind == "po3":
                return PO3Reward(
                    entry_bonus=0.2,
                    manipulation_penalty=0.1,
                    invalid_ifvg_penalty=0.05,
                    distribution_bonus=0.1,
                )
            if strategy_kind == "distribution":
                return DistributionReward(
                    entry_bonus=0.2,
                    sweep_penalty=0.05,
                    distribution_bonus=0.1,
                )
            return None

        def _make(native_flag: bool, bars: Any = bars, features: Any = features) -> TradingEnv:
            return TradingEnv(
                bars=bars,
                features=features,
                obs_window=1,
                strategy_actions=True,
                allow_agent_sl_mode=False,
                open_manipulation_bars=0,
                block_overnight=False,
                max_episode_steps=BARS,
                episodic=True,
                use_sweep_reward=True,
                strategy_reward=_make_sr(),
                strategy_weight=0.5,
                cost_model=COST,
                tick_execution_required=False,
                allow_ema_exit=False,
                strategy=_ContextStrategy(),
                native_environment=native_flag,
            )

        ref, nat = _build_pair(monkeypatch, _make, allow_entry_decoding=True)
        ref.reset(seed=seed)
        nat.reset(seed=seed)
        for _, action in _actions(seed):
            _, rew_py, done_py, trunc_py, info_py = ref.step(action)
            _, rew_nat, done_nat, trunc_nat, info_nat = nat.step(action)
            assert round(float(info_py["equity"]) * 100) == int(info_nat["equity_cents"])
            assert done_py == done_nat and trunc_py == trunc_nat
            assert float(rew_py) == pytest.approx(float(rew_nat), abs=1e-5, rel=1e-5)
            if abs(float(rew_py)) > 1e-6:
                nonzero_rewards += 1
            if done_py or trunc_py:
                break
    assert nonzero_rewards > 0


@pytest.mark.parametrize(
    "schema,expected_width", [("account-state-v1", 10), ("account-state-v2", 32)]
)
def test_entry_state_visibility_matches_python(
    monkeypatch: pytest.MonkeyPatch,
    schema: str,
    expected_width: int,
) -> None:
    """``entry_state_observation=True`` appends the 4-element one-hot identically."""
    bars = _bars(1)
    features = _trade_setup_features(bars)
    features["fvg_bull"] = 1.0
    features["price_in_ifvg_bull"] = 1.0

    def _make(native_flag: bool) -> TradingEnv:
        return TradingEnv(
            bars=bars,
            features=features,
            obs_window=1,
            strategy_actions=True,
            allow_agent_sl_mode=False,
            open_manipulation_bars=0,
            block_overnight=False,
            max_episode_steps=BARS,
            episodic=True,
            use_sweep_reward=False,
            cost_model=COST,
            tick_execution_required=False,
            allow_ema_exit=False,
            strategy=_ContextStrategy(),
            native_environment=native_flag,
            entry_state_machine=True,
            entry_state_observation=True,
            observation_schema_version=schema,
            normalize_account=True,
        )

    ref, nat = _build_pair(monkeypatch, _make, allow_entry_decoding=True)
    obs_py, _ = ref.reset(seed=1)
    obs_nat, _ = nat.reset(seed=1)
    assert obs_py["account"].shape == (expected_width,)
    assert obs_nat["account"].shape == (expected_width,)
    np.testing.assert_allclose(obs_py["account"], obs_nat["account"], atol=1e-5, rtol=1e-5)
    for _, action in _actions(1)[:15]:
        obs_py, rew_py, done_py, trunc_py, info_py = ref.step(action)
        obs_nat, rew_nat, done_nat, trunc_nat, info_nat = nat.step(action)
        assert round(float(info_py["equity"]) * 100) == int(info_nat["equity_cents"])
        assert float(rew_py) == pytest.approx(float(rew_nat), abs=1e-6, rel=1e-6)
        np.testing.assert_allclose(obs_py["account"], obs_nat["account"], atol=1e-5, rtol=1e-5)
        if done_py or trunc_py:
            break


def test_trade_pattern_filter_matches_python() -> None:
    """``trade_pattern_filter=True`` matches Python candidate masking and stop-distance filtering."""
    bars = _bars(1)
    features = _features(bars)
    features["h1_trend"] = 1.0
    features["m15_atr_14"] = 5.0
    patterns: tuple[dict[str, Any], ...] = (
        {"direction": "long", "h1_trend": "with", "stop_atr": [0.01, 10.0]},
    )

    def _make(native_flag: bool) -> TradingEnv:
        return TradingEnv(
            bars=bars,
            features=features,
            obs_window=1,
            initial_balance=100_000.0,
            episodic=True,
            use_sweep_reward=False,
            cost_model=COST,
            tick_execution_required=False,
            allow_ema_exit=False,
            open_manipulation_bars=0,
            block_overnight=False,
            max_episode_steps=BARS,
            native_environment=native_flag,
            strategy_actions=True,
            trade_setup_actions=True,
            agent_entry_execution=True,
            allow_agent_sl_mode=True,
            strategy=_ReferenceStrategy(),
            eod_risk=EOD_RISK,
            trade_pattern_filter=True,
            allowed_trade_patterns=patterns,
        )

    ref = _make(False)
    nat = _make(True)
    ref.reset(seed=1)
    nat.reset(seed=1)
    for action in _explicit_actions(1):
        obs_py, rew_py, done_py, trunc_py, info_py = ref.step(action)
        obs_nat, rew_nat, done_nat, trunc_nat, info_nat = nat.step(action)
        assert round(float(info_py["equity"]) * 100) == int(info_nat["equity_cents"])
        assert done_py == done_nat and trunc_py == trunc_nat
        assert float(rew_py) == pytest.approx(float(rew_nat), abs=1e-6, rel=1e-6)
        if done_py or trunc_py:
            break
