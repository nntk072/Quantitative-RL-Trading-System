"""Recorded TradingEnv snapshot for the candidate-geometry observation (NATIVE-DECISIONING item 5).

The committed ``tests/fixtures/parity/native/decisioning/env_candidate_snapshot_v1.json`` is recorded from a real
``TradingEnv`` built on synthetic bars, features and a synthetic tick book. For each recorded decision
step it stores the inputs that the Python reference reads for the candidate-geometry observation (the
bar time, the tick-book quotes of the decision bar, the reference quote, the bar-price fallback quote
and the trade-setup mask) and the observation that ``build_candidate_geometry_observation`` returns.

Recording is read-only: the env is used through its public observation path and the reference
helpers, and ``step_idx`` is verified unchanged after each build. TradingEnv itself is not modified,
and the native entry state machine is not used; the switch of TradingEnv to the native
EntryStateMachine is NATIVE-ENVIRONMENT work and is not part of this snapshot.

Encoding: a float is a JSON number, except that NaN is ``"nan"`` and infinities are ``"inf"`` and
``"-inf"``. ``null`` is ``None``.

Set ``QRL_REGENERATE_NATIVE_DECISIONING_ENV_CANDIDATE_SNAPSHOT=1`` to rewrite the file after an
intentional change to the Python reference.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from decisioning.trade_setup import CANDIDATE_GEOMETRY_FEATURE_NAMES
from market_data.loading.ticks import TickBook
from simulation.environment.candidate_geometry_observation import (
    _reference_quote,
    build_candidate_geometry_observation,
)
from simulation.environment.env import TradingEnv
from tests.unit.simulation.test_environment.test_trade_setup_observation import (
    _features_with_trade_setup_columns,
)

REPO = Path(__file__).resolve().parents[3]
FIXTURE = (
    REPO
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "decisioning"
    / "env_candidate_snapshot_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_NATIVE_DECISIONING_ENV_CANDIDATE_SNAPSHOT"
SEED = 0x5152_4C44_0009_0001
RECORDED_STEPS = tuple(range(46, 66))
LIVE_BARS = slice(50, 61)
TICK_OFFSETS_S = (5, 20, 41)


def _encode(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    number = float(value)
    if math.isnan(number):
        return "nan"
    if math.isinf(number):
        return "inf" if number > 0 else "-inf"
    return number


def _tickbook(bars: pd.DataFrame) -> TickBook:
    """Deterministic ticks inside each bar, in timestamp order."""
    rng = np.random.default_rng(SEED)
    stamps: list[int] = []
    bids: list[float] = []
    asks: list[float] = []
    for bar_time, close in zip(bars.index, bars["close"].to_numpy(), strict=True):
        for offset in TICK_OFFSETS_S:
            mid = float(close) + float(rng.uniform(-0.2, 0.2))
            stamps.append(pd.Timestamp(bar_time).value + offset * 1_000_000_000)
            bids.append(mid - 0.05)
            asks.append(mid + 0.05)
    order = np.argsort(np.asarray(stamps, dtype=np.int64), kind="stable")
    return TickBook(
        np.asarray(stamps, dtype=np.int64)[order],
        np.asarray(bids, dtype=np.float64)[order],
        np.asarray(asks, dtype=np.float64)[order],
    )


def _features_with_live_zone() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic features with one live M5 FVG retest on the long side over ``LIVE_BARS``.

    The zone and identity columns are the ones the reference reads for candidate geometry: the ATR,
    the M5 FVG zone on both sides, the timeframe retest flag, the idea flags and the retest
    identity times (each live bar's own time, so the source is one bar old at the decision).
    """
    bars, features = _features_with_trade_setup_columns()
    close = bars["close"].to_numpy(dtype=float)
    stamps = np.array([pd.Timestamp(stamp).value for stamp in bars.index], dtype=np.float64)
    live = bars.index[LIVE_BARS]
    features["atr_5"] = 5.0
    features["M5_fvg_bull_active"] = 1.0
    features["M5_fvg_bear_active"] = 1.0
    features["M5_fvg_bull_low"] = close - 3.0
    features["M5_fvg_bull_high"] = close - 1.0
    features["M5_fvg_bear_low"] = close + 1.0
    features["M5_fvg_bear_high"] = close + 3.0
    features["entry_idea_fvg_retest_long"] = 0.0
    features.loc[live, "entry_idea_fvg_retest_long"] = 1.0
    features.loc[live, "entry_idea_fvg_retest_M5_long"] = 1.0
    features.loc[live, "M5_fvg_retest_bull"] = 1.0
    features["M5_fvg_bull_retest_confirmed_at_time_ns"] = 0.0
    features["M5_fvg_bull_retest_origin_time_ns"] = 0.0
    features.loc[live, "M5_fvg_bull_retest_confirmed_at_time_ns"] = stamps[LIVE_BARS]
    features.loc[live, "M5_fvg_bull_retest_origin_time_ns"] = stamps[LIVE_BARS]
    return bars, features


def _env() -> TradingEnv:
    bars, features = _features_with_live_zone()
    close_date = bars.index[50].date().isoformat()
    return TradingEnv(
        bars=bars,
        features=features,
        obs_window=10,
        strategy_actions=True,
        trade_setup_actions=True,
        candidate_geometry_actions=True,
        agent_entry_execution=True,
        scheduled_session_closes={close_date: "23:59"},
        session_start="00:00",
        open_manipulation_bars=0,
        tickbook=_tickbook(bars),
    )


def _record(env: TradingEnv, step: int) -> dict[str, Any]:
    """One decision step: the inputs read by the reference and the observation it builds."""
    before = env.step_idx
    env.step_idx = step
    bar_time = pd.Timestamp(env._bar_time(step))
    minutes = max(1, int(round(float(env._minutes_per_step))))
    tickbook = env._tickbook
    if tickbook is None:
        raise AssertionError("the snapshot env must carry a tick book")
    quotes = [
        [quote_time.value, float(bid), float(ask)]
        for quote_time, bid, ask in tickbook.bar_quotes(bar_time, bar_minutes=minutes)
    ]
    reference = _reference_quote(env, step)
    fallback = env._bar_quote(env._bar_at(step))
    mask = env._trade_setup_mask_for_step(step)
    observation = build_candidate_geometry_observation(env)
    if env.step_idx != step:
        raise AssertionError("the observation build moved step_idx")
    env.step_idx = before
    return {
        "step_index": step,
        "bar_time_ns": bar_time.value,
        "tick_quotes": quotes,
        "reference_quote": None if reference is None else [_encode(v) for v in reference],
        "bar_quote_fallback": None if fallback is None else [_encode(v) for v in fallback],
        "trade_setup_mask": [_encode(v) for v in np.asarray(mask).tolist()],
        "candidate_ids": [int(v) for v in observation["candidate_ids"].tolist()],
        "candidate_features": [
            [_encode(v) for v in row] for row in observation["candidate_features"].tolist()
        ],
        "candidate_mask": [bool(v) for v in observation["candidate_mask"].tolist()],
    }


def _records() -> list[dict[str, Any]]:
    env = _env()
    return [_record(env, step) for step in RECORDED_STEPS]


def _document() -> dict[str, Any]:
    return {
        "schema_version": "native_env_candidate_snapshot.v1",
        "semantics_version": "native-decisioning.env-candidate-snapshot.v1",
        "generator": "tests/integration/parity/test_native_env_candidate_snapshot_fixture.py",
        "seed": SEED,
        "recorded_from": "TradingEnv (read-only; no TradingEnv change; no native entry state machine)",
        "feature_names": list(CANDIDATE_GEOMETRY_FEATURE_NAMES),
        "recorded_steps": list(RECORDED_STEPS),
        "snapshots": _records(),
    }


def test_committed_snapshot_equals_the_python_reference() -> None:
    document = _document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert committed == document


def test_recording_is_pure_and_repeatable() -> None:
    assert _records() == _records()


def test_snapshot_covers_a_live_candidate_and_a_quote_source() -> None:
    snapshots = _document()["snapshots"]
    assert any(sum(snapshot["candidate_mask"]) > 1 for snapshot in snapshots)
    assert all(snapshot["tick_quotes"] for snapshot in snapshots)
    assert all(snapshot["reference_quote"] is not None for snapshot in snapshots)
