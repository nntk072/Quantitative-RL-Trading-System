"""Step-level parity of the native kernel with production ``TradingEnv`` on the stop-mode state machine (breakeven and
trailing).

Production moves a position's stop with its default state machine (``_default_sl_mode``, ``positions/lifecycle.py``):
``fixed`` until the entry's reference level is tested (breakeven, ``eod_risk.breakeven_trigger_r``) or a new swing forms
(trailing, the confirmed-swing stop). The kernel ports the same machine (``exits.rs``, D-20..D-22). This probe enables the
breakeven trigger and feeds causal swing columns that move with the price, so both transitions occur, and compares the
equity in cents after every step with production on the strategy path (D-101) with the entry-decoding refusal set aside
for the measurement.

Two strategies cover the two transitions. A strategy whose stop candidate is ``sl_reference`` records the entry's stop
reference (production's ``entry_sl_ref_price``), which breakeven needs; the swing strategy never does, so it exercises
the trailing transition only. Non-vacuity: across the seeds production's state machine must produce both modes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

import simulation.environment.native_facade as facade
from decisioning.trade_setup import build_trade_setup_action_schema, trade_setup_center
from simulation.environment.env import TradingEnv
from tests.unit.native_environment.test_step_parity_production_bar_mode import (
    BARS,
    COST,
    _bars,
    _trade_setup_features,
)
from tests.unit.native_environment.test_step_parity_production_candidate_geometry import CANDIDATES
from tests.unit.native_environment.test_step_parity_production_strategy_actions import (
    _actions,
    _ContextStrategy,
)

pytest.importorskip("qrl_native")

SEEDS = list(range(1, 9))
EOD_RISK = {"breakeven_trigger_r": 0.5, "breakeven_buffer_pts": 0.0}


def _features(bars: pd.DataFrame) -> pd.DataFrame:
    """Trade-setup features whose swing columns move causally with the close (the prior three bars' extremes)."""
    features = _trade_setup_features(bars)
    close = bars["close"]
    features["last_swing_low"] = close.rolling(3).min().shift(1).fillna(close.iloc[0]) - 2.0
    features["last_swing_high"] = close.rolling(3).max().shift(1).fillna(close.iloc[0]) + 2.0
    return features


def _env(
    native: bool, bars: pd.DataFrame, features: pd.DataFrame, strategy: _ContextStrategy
) -> TradingEnv:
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
        strategy=strategy,
        eod_risk=EOD_RISK,
        native_environment=native,
    )


class _ReferenceStrategy(_ContextStrategy):
    """Stop candidate ``sl_reference`` (the swing) with an inner reference one point inside the decision close."""

    def sl_candidates(self, *, direction: int, row: pd.Series) -> list[tuple[str, float]]:
        column = "last_swing_low" if direction == 1 else "last_swing_high"
        return [("sl_reference", float(row[column]))]

    def sl_reference(self, *, direction: int, row: Any) -> float:
        return float(row["close"]) - direction * 1.0


def _run(
    monkeypatch: pytest.MonkeyPatch, seed: int, strategy_type: type[_ContextStrategy]
) -> list[str]:
    """Equity parity per step for one seed; returns the non-fixed stop modes production's state machine produced."""
    bars = _bars(seed)
    features = _features(bars)
    reference_strategy = strategy_type()
    native_strategy = strategy_type()
    reference = _env(False, bars, features, reference_strategy)
    original = facade.refusals
    monkeypatch.setattr(
        facade,
        "refusals",
        lambda env: [name for name in original(env) if name != facade.ENTRY_DECODING],
    )
    try:
        native = _env(True, bars, features, native_strategy)
    finally:
        monkeypatch.setattr(facade, "refusals", original)
    transitions: list[str] = []
    default_sl_mode = reference._default_sl_mode

    def _recording_default(pos=None):
        mode = default_sl_mode(pos)
        if mode != "fixed" and (pos is not None or reference.position is not None):
            transitions.append(mode)
        return mode

    monkeypatch.setattr(reference, "_default_sl_mode", _recording_default)
    reference.reset(seed=seed)
    native.reset(seed=seed)
    for step, (side, action) in enumerate(_actions(seed)):
        reference_strategy.side = side
        native_strategy.side = side
        _, _, done_py, trunc_py, info_py = reference.step(action)
        _, _, done_native, trunc_native, info_native = native.step(action)
        assert round(float(info_py["equity"]) * 100) == int(info_native["equity_cents"]), (
            f"seed {seed} step {step}"
        )
        if done_py or trunc_py or done_native or trunc_native:
            break
    return transitions


@pytest.mark.parametrize(
    "strategy_type", [_ContextStrategy, _ReferenceStrategy], ids=["swing", "reference"]
)
@pytest.mark.parametrize("seed", SEEDS)
def test_stop_mode_state_machine_equity_matches_production_step_by_step(
    monkeypatch: pytest.MonkeyPatch, seed: int, strategy_type: type[_ContextStrategy]
) -> None:
    _run(monkeypatch, seed, strategy_type)


def test_stop_mode_transitions_are_exercised_across_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    """The probe is not vacuous: production's state machine produces breakeven and trailing across the seeds."""
    breakeven: list[str] = []
    trailing: list[str] = []
    for seed in range(1, 25):
        breakeven.extend(_run(monkeypatch, seed, _ReferenceStrategy))
        trailing.extend(_run(monkeypatch, seed, _ContextStrategy))
    assert "breakeven" in breakeven, (
        "production never reached breakeven; the probe exercised nothing"
    )
    assert "trailing" in trailing, "production never reached trailing; the probe exercised nothing"


# The explicit stop mode of a trade-setup action: the unit value is ``(raw + 1) / 2``; a unit outside the defer band
# around 0.5 is explicit, in thirds ``fixed < 1/3 <= breakeven < 2/3 <= trailing`` (``decisioning/trade_setup.py``).
_SL_RAW = {"fixed": -0.4, "breakeven": -0.2, "trailing": 0.6, "defer": 0.0}
_EXPLICIT_SEEDS = list(range(1, 13))


def _trade_setup_env(native: bool, bars: pd.DataFrame, features: pd.DataFrame) -> TradingEnv:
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
        native_environment=native,
        strategy_actions=True,
        trade_setup_actions=True,
        agent_entry_execution=True,
        allow_agent_sl_mode=True,
        strategy=_ReferenceStrategy(),
        eod_risk=EOD_RISK,
    )


def _explicit_actions(seed: int) -> list[np.ndarray[Any, Any]]:
    """Trade-setup actions with a random candidate, market entry, random stop and target, and a random stop mode."""
    schema = build_trade_setup_action_schema(has_sl_mode=True, has_entry_execution=True)
    indices = schema.indices
    rng = np.random.default_rng(seed + 900)
    actions = []
    for _ in range(BARS - 3):
        values = np.zeros(schema.width, dtype=np.float32)
        values[indices["trade_setup"]] = trade_setup_center(
            CANDIDATES[int(rng.integers(len(CANDIDATES)))]
        )
        values[indices["entry_execution"]] = -1.0
        values[indices["stop"]] = float(rng.uniform(-1, 1))
        values[indices["target"]] = float(rng.uniform(-1, 1))
        values[indices["sl_mode"]] = _SL_RAW[
            ("fixed", "breakeven", "trailing", "defer")[int(rng.integers(4))]
        ]
        actions.append(values)
    return actions


def _run_explicit(monkeypatch: pytest.MonkeyPatch, seed: int) -> list[tuple[str, bool]]:
    """Equity parity per step on the trade-setup path with explicit stop modes; returns the production position modes."""
    bars = _bars(seed)
    features = _features(bars)
    reference = _trade_setup_env(False, bars, features)
    original = facade.refusals
    monkeypatch.setattr(
        facade,
        "refusals",
        lambda env: [name for name in original(env) if name != facade.ENTRY_DECODING],
    )
    try:
        native = _trade_setup_env(True, bars, features)
    finally:
        monkeypatch.setattr(facade, "refusals", original)
    reference.reset(seed=seed)
    native.reset(seed=seed)
    modes: list[tuple[str, bool]] = []
    for step, action in enumerate(_explicit_actions(seed)):
        _, _, done_py, trunc_py, info_py = reference.step(action)
        _, _, done_native, trunc_native, info_native = native.step(action)
        position = reference.position
        if position is not None:
            modes.append((str(position.sl_mode), bool(position.sl_mode_overridden)))
        assert round(float(info_py["equity"]) * 100) == int(info_native["equity_cents"]), (
            f"seed {seed} step {step}"
        )
        if done_py or trunc_py or done_native or trunc_native:
            break
    return modes


@pytest.mark.parametrize("seed", _EXPLICIT_SEEDS)
def test_trade_setup_explicit_stop_modes_match_production_step_by_step(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    _run_explicit(monkeypatch, seed)


def test_trade_setup_explicit_stop_modes_are_exercised(monkeypatch: pytest.MonkeyPatch) -> None:
    """The explicit breakeven and trailing modes are held by production positions across the seeds."""
    modes: list[tuple[str, bool]] = []
    for seed in _EXPLICIT_SEEDS:
        modes.extend(_run_explicit(monkeypatch, seed))
    assert ("breakeven", True) in modes, (
        "no explicit breakeven position; the probe exercised nothing"
    )
    assert ("trailing", True) in modes, "no explicit trailing position; the probe exercised nothing"
