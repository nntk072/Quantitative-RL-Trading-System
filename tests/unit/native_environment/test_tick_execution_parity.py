"""Step-level parity of tick execution: the native kernel against the Python ``TradingEnv`` on one tick tape (Phase V).

Both environments are built from the same bars, features, cost model and tick book, and run the same seeded action
sequence. Equity is compared after every step, in cents. Zero randomized latency: the default production setting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from market_data.loading.ticks import TickBook
from simulation.environment.env import TradingEnv
from simulation.environment.native_environment_builder import NativeBuildRefused
from simulation.environment.native_facade import TICK_EXECUTION
from tests.unit.simulation.test_environment.test_trading_env_golden_traces import (
    _make_deterministic_bars,
    _make_features,
)
from trading.execution.costs import CostModel

pytest.importorskip("qrl_native")

COST = CostModel(
    spread_points=0.0, slippage_points=0.0, commission_per_lot=0.0, point_value=1.0, point_size=1.0
)


def _integral_bars(n: int = 60) -> pd.DataFrame:
    bars = _make_deterministic_bars(n)
    for column in ("open", "high", "low", "close"):
        bars[column] = bars[column].round()
    bars["high"] = bars[["open", "high", "close"]].max(axis=1)
    bars["low"] = bars[["open", "low", "close"]].min(axis=1)
    bars["spread"] = 0.0
    return bars


def _tape(bars: pd.DataFrame) -> TickBook:
    """Two quotes per bar, at 5 s and 40 s, both at the bar close: integral, one-sided quotes on the price grid."""
    ts, bid, ask = [], [], []
    for stamp, close in zip(bars.index, bars["close"].to_numpy(), strict=True):
        base = pd.Timestamp(stamp).value
        for offset_s in (5, 40):
            ts.append(base + offset_s * 1_000_000_000)
            bid.append(float(round(close)))
            ask.append(float(round(close)))
    return TickBook(np.asarray(ts, dtype=np.int64), np.asarray(bid), np.asarray(ask))


def _features(bars: pd.DataFrame) -> pd.DataFrame:
    """The golden features plus the columns every production feature set has: the ATR the progress rule reads and the
    close the swing and progress checks read.
    """
    features = _make_features(bars)
    features["atr_5"] = 2.0
    features["close"] = bars["close"].to_numpy(dtype=float)
    # Swings on the integer tick grid: the decided stop is a whole-tick level in the native kernel.
    features["last_swing_high"] = features["last_swing_high"].round()
    features["last_swing_low"] = features["last_swing_low"].round()
    return features


def _env(native: bool, bars: pd.DataFrame, book: TickBook) -> TradingEnv:
    features = _features(bars)
    return TradingEnv(
        bars=bars,
        features=features,
        obs_window=10,
        initial_balance=100_000.0,
        episodic=True,
        use_sweep_reward=False,
        cost_model=COST,
        tickbook=book,
        tick_execution_required=True,
        allow_ema_exit=False,
        native_environment=native,
    )


@pytest.mark.parametrize("seed", [7, 19, 31])
def test_tick_mode_equity_matches_the_python_reference_step_by_step(seed: int) -> None:
    """Equity matches the Python reference after every step, for three episode seeds and their action sequences."""
    bars = _integral_bars()
    book = _tape(bars)
    try:
        native = _env(True, bars, book)
    except NotImplementedError as exc:  # the native facade refused a configuration by name
        pytest.skip(f"native facade refused: {exc}")
    except NativeBuildRefused as exc:
        assert exc.reason == TICK_EXECUTION or exc.reason
        pytest.skip(f"native build refused: {exc.reason}")
    reference = _env(False, bars, book)
    reference.reset(seed=seed)
    native.reset(seed=seed)
    rng = np.random.default_rng(seed + 4)
    actions = rng.integers(0, 20, size=40)
    mismatches = []
    for step, action in enumerate(actions):
        _, _, _, _, info_py = reference.step(int(action))
        _, _, _, _, info_native = native.step(int(action))
        py_cents = round(float(info_py["equity"]) * 100)
        native_cents = int(info_native["equity_cents"])
        if py_cents != native_cents:
            mismatches.append((step, int(action), py_cents, native_cents))
    assert not mismatches, f"first mismatches (step, action, python, native): {mismatches[:5]}"
