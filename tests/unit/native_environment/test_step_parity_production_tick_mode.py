"""Step-level parity of the native kernel with production ``TradingEnv`` in tick mode (NATIVE-ENVIRONMENT, D-108).

Both environments run the trade-setup path on the same bars, features and two-quote tick tape, with the same seeded
action sequence. Equity in cents is compared after every step. Covered: market and resting limit entries (the limit
expiry on the decision bar, the entry decided on the expiry step), the tick and bar-range exits, and the nearest-tick
fill of a bar-range touch. The last bar is not compared: the kernel closes the episode there (see the bar-mode module).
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
    trade_setup_center,
)
from market_data.loading.ticks import TickBook
from simulation.environment.env import TradingEnv
from tests.unit.native_environment.test_step_parity_production_bar_mode import (
    BARS,
    CAND_LONG,
    COST,
    STEPS,
    _bars,
    _equity_mismatches,
    _SwingStrategy,
    _trade_setup_features,
)

pytest.importorskip("qrl_native")


def _tape(bars: pd.DataFrame) -> TickBook:
    """Two quotes per bar, at 5 s and 40 s, both at the bar close: the production tick fixture of the probe."""
    ts, px = [], []
    for stamp, close in zip(bars.index, bars["close"].to_numpy(), strict=True):
        base = pd.Timestamp(stamp).value
        for offset_s in (5, 40):
            ts.append(base + offset_s * 1_000_000_000)
            px.append(float(round(close)))
    return TickBook(np.asarray(ts, dtype=np.int64), np.asarray(px), np.asarray(px))


def _tick_env(
    native: bool, bars: pd.DataFrame, features: pd.DataFrame, guard: dict[str, object] | None = None
) -> TradingEnv:
    return TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        strategy_actions=True,
        trade_setup_actions=True,
        agent_entry_execution=True,
        tickbook=_tape(bars),
        cost_model=COST,
        tick_execution_required=True,
        allow_ema_exit=False,
        open_manipulation_bars=0,
        block_overnight=False,
        max_episode_steps=BARS,
        strategy=_SwingStrategy(),
        native_environment=native,
        guardrail_kwargs=guard or {},
    )


def _actions(seed: int) -> list[np.ndarray[Any, Any]]:
    """Trade-setup actions: a long candidate 60% of the steps, a limit or a market entry on each, seeded."""
    schema = build_trade_setup_action_schema(has_sl_mode=True, has_entry_execution=True)
    indices = schema.indices
    rng = np.random.default_rng(seed + 100)
    actions = []
    for _ in range(STEPS):
        values = np.zeros(schema.width, dtype=np.float32)
        candidate = CAND_LONG if rng.random() < 0.6 else NO_TRADE_ID
        values[indices["trade_setup"]] = trade_setup_center(candidate)
        values[indices["entry_execution"]] = 1.0 if rng.random() < 0.5 else -1.0
        values[indices["limit_offset_atr"]] = -1.0
        values[indices["limit_ttl_bars"]] = -1.0
        values[indices["stop"]] = float(rng.uniform(-1, 1))
        values[indices["target"]] = float(rng.uniform(-1, 1))
        values[indices["exit"]] = -1.0
        actions.append(values)
    return actions


@pytest.mark.parametrize("seed", [3, 7, 11, 19, 23, 26, 47, 52, 56, 59])
def test_trade_setup_tick_entries_match_production_step_by_step(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    bars = _bars(seed)
    features = _trade_setup_features(bars)
    reference = _tick_env(False, bars, features)
    original = facade.refusals
    monkeypatch.setattr(
        facade,
        "refusals",
        lambda env: [name for name in original(env) if name != facade.ENTRY_DECODING],
    )
    try:
        native = _tick_env(True, bars, features)
    finally:
        monkeypatch.setattr(facade, "refusals", original)
    reference.reset(seed=seed)
    native.reset(seed=seed)
    assert _equity_mismatches(reference, native, _actions(seed)) == []


# A max-loss floor that trips inside the probe's episodes (seeds 3, 23 and 30 end on a breach; the breach is judged
# before the decision fills, D-112).
TICK_BREACH_GUARD: dict[str, object] = {
    "daily_loss_limit_pct": 0.5,
    "soft_daily_loss_limit_pct": 0.5,
    "max_loss_limit_initial_pct": 0.001,
    "soft_max_loss_limit_initial_pct": 0.001,
}


@pytest.mark.parametrize("seed", [3, 23, 30])
def test_tick_breach_equity_and_termination_match_production(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    bars = _bars(seed)
    features = _trade_setup_features(bars)
    reference = _tick_env(False, bars, features, TICK_BREACH_GUARD)
    original = facade.refusals
    monkeypatch.setattr(
        facade,
        "refusals",
        lambda env: [name for name in original(env) if name != facade.ENTRY_DECODING],
    )
    try:
        native = _tick_env(True, bars, features, TICK_BREACH_GUARD)
    finally:
        monkeypatch.setattr(facade, "refusals", original)
    reference.reset(seed=seed)
    native.reset(seed=seed)
    for step, action in enumerate(_actions(seed)):
        _, _, done_py, trunc_py, info_py = reference.step(action)
        _, _, done_native, trunc_native, info_native = native.step(action)
        assert round(float(info_py["equity"]) * 100) == int(info_native["equity_cents"]), step
        ended_py = bool(done_py or trunc_py)
        assert ended_py == bool(done_native or trunc_native), f"termination differs at step {step}"
        if ended_py:
            return
