"""Batch vs streaming equivalence for the window-based indicator kernels (CAUSAL-FEATURE-GRAPH).

Each kernel in :mod:`features.technical.streaming` must reproduce its batch column from
:mod:`features.technical.indicators` on the same bars, including warm-up NaNs and zero denominators.
The fixture contains flat closes, zero-range bars and zero volumes so those branches are exercised.
ADX, swing/structure and higher-timeframe families are not covered here.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from numpy.typing import ArrayLike
from omegaconf import DictConfig

from configuration.configuration_loader import load_config
from features.technical import indicators as ind
from features.technical.streaming import (
    StreamingAtrNormalizedPrice,
    StreamingBollinger,
    StreamingLogReturns,
    StreamingMacd,
    StreamingRealizedVol,
    StreamingRsi,
    StreamingStochastic,
    StreamingVolumeSpike,
    time_features_at,
)

RTOL = 1e-9
ATOL = 1e-10


def _features_node(config: DictConfig) -> DictConfig:
    features = config.features
    assert isinstance(features, DictConfig)
    return features


@pytest.fixture(scope="module")
def cfg() -> DictConfig:
    return _features_node(load_config())


@pytest.fixture(scope="module")
def bars() -> pd.DataFrame:
    rng = np.random.default_rng(23)
    n = 1500
    index = pd.date_range("2025-01-06 00:00", periods=n, freq="min", tz="UTC")
    close = 100 + np.cumsum(rng.normal(0.0, 0.1, n))
    close[300:340] = close[300]  # flat closes: zero deviation and zero band
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0.0, 0.05, n))
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    high[300:340] = close[300]  # zero-range bars
    low[300:340] = close[300]
    volume = rng.integers(0, 6, n).astype(float)
    volume[500:520] = 0.0  # zero median volume
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=index,
    )


def _assert_matches(streamed: ArrayLike, batch: ArrayLike) -> None:
    """Compare streamed values to a batch column, treating NaN as equal to NaN."""
    np.testing.assert_allclose(
        np.asarray(streamed, dtype=float),
        np.asarray(batch, dtype=float),
        rtol=RTOL,
        atol=ATOL,
        equal_nan=True,
    )


def test_streaming_rsi_equals_batch_rsi(bars: pd.DataFrame, cfg: DictConfig) -> None:
    state = StreamingRsi.start(int(cfg.rsi_period))
    streamed: list[float] = []
    for close in bars["close"].to_numpy(dtype=float):
        state = state.update(close)
        streamed.append(float("nan") if state.value is None else float(state.value))
    _assert_matches(streamed, ind.rsi(bars["close"], int(cfg.rsi_period)))


def test_streaming_rsi_matches_boundary_conventions() -> None:
    gain_state = StreamingRsi.start(5)
    gain_values = []
    for close in (100.0, 101.0, 102.5, 104.0):  # gain-only after first bar -> 100.0
        gain_state = gain_state.update(close)
        gain_values.append(gain_state.value)
    assert gain_values[0] is not None and math.isnan(gain_values[0])
    assert gain_values[1:] == [100.0, 100.0, 100.0]

    loss_state = StreamingRsi.start(5)
    loss_values = []
    for close in (104.0, 102.5, 101.0):  # loss-only after first bar -> 0.0
        loss_state = loss_state.update(close)
        loss_values.append(loss_state.value)
    assert loss_values[0] is not None and math.isnan(loss_values[0])
    assert loss_values[1:] == [0.0, 0.0]

    flat_state = StreamingRsi.start(5)
    flat_values = []
    for close in (100.0, 100.0, 100.0):  # zero gain & zero loss -> 50.0
        flat_state = flat_state.update(close)
        flat_values.append(flat_state.value)
    assert flat_values[0] is not None and math.isnan(flat_values[0])
    assert flat_values[1:] == [50.0, 50.0]


def test_streaming_macd_equals_batch_macd(bars: pd.DataFrame, cfg: DictConfig) -> None:
    close = bars["close"]
    batch = ind.macd(close, int(cfg.macd_fast), int(cfg.macd_slow), int(cfg.macd_signal))
    state = StreamingMacd.start(int(cfg.macd_fast), int(cfg.macd_slow), int(cfg.macd_signal))
    rows = []
    for value in close.to_numpy(dtype=float):
        state = state.update(value)
        rows.append(state.value)
    streamed = np.asarray(rows, dtype=float)
    for column, index in (("macd", 0), ("macd_signal", 1), ("macd_hist", 2)):
        _assert_matches(streamed[:, index], batch[column])


def test_streaming_bollinger_equals_batch_bands(bars: pd.DataFrame, cfg: DictConfig) -> None:
    close = bars["close"]
    batch = ind.bollinger(close, int(cfg.bb_period), float(cfg.bb_std))
    state = StreamingBollinger.start(int(cfg.bb_period), float(cfg.bb_std))
    rows = []
    for value in close.to_numpy(dtype=float):
        state = state.update(value)
        rows.append(state.value)
    streamed = np.asarray(rows, dtype=float)
    for column, index in (("bb_pct_b", 0), ("bb_width", 1), ("bb_mid", 2)):
        _assert_matches(streamed[:, index], batch[column])


def test_streaming_stochastic_equals_batch_k_and_d(bars: pd.DataFrame, cfg: DictConfig) -> None:
    batch = ind.stochastic(bars, int(cfg.stoch_k), int(cfg.stoch_d))
    state = StreamingStochastic.start(int(cfg.stoch_k), int(cfg.stoch_d))
    rows = []
    for high, low, close in bars[["high", "low", "close"]].to_numpy(dtype=float):
        state = state.update(high, low, close)
        rows.append(state.value)
    streamed = np.asarray(rows, dtype=float)
    _assert_matches(streamed[:, 0], batch["stoch_k"])
    _assert_matches(streamed[:, 1], batch["stoch_d"])


def test_streaming_log_returns_equal_batch_at_every_horizon(
    bars: pd.DataFrame, cfg: DictConfig
) -> None:
    horizons = [int(h) for h in cfg.return_horizons]
    batch = ind.returns(bars["close"], horizons)
    state = StreamingLogReturns.start(horizons)
    rows = []
    for value in bars["close"].to_numpy(dtype=float):
        state = state.update(value)
        rows.append(state.value)
    streamed = np.asarray(rows, dtype=float)
    for position, horizon in enumerate(horizons):
        _assert_matches(streamed[:, position], batch[f"ret_{horizon}"])


def test_streaming_realized_vol_equals_batch(bars: pd.DataFrame, cfg: DictConfig) -> None:
    period = int(cfg.realized_vol_period)
    batch = ind.realized_vol(bars["close"], period)
    state = StreamingRealizedVol.start(period)
    streamed: list[float] = []
    for value in bars["close"].to_numpy(dtype=float):
        state = state.update(value)
        streamed.append(float("nan") if state.value is None else float(state.value))
    _assert_matches(streamed, batch)


def test_streaming_atr_normalized_price_equals_batch(bars: pd.DataFrame, cfg: DictConfig) -> None:
    period = int(cfg.atr_period)
    batch = ind.atr_normalized_price(bars, period)
    state = StreamingAtrNormalizedPrice.start(period)
    streamed: list[float] = []
    for high, low, close in bars[["high", "low", "close"]].to_numpy(dtype=float):
        state = state.update(high, low, close)
        streamed.append(float("nan") if state.value is None else float(state.value))
    _assert_matches(streamed, batch)


def test_streaming_volume_spike_equals_batch_rolling_median(bars: pd.DataFrame) -> None:
    batch = ind.volume_spike(bars["volume"], window=20)
    state = StreamingVolumeSpike.start(20)
    streamed: list[float] = []
    for volume in bars["volume"].to_numpy(dtype=float):
        state = state.update(volume)
        streamed.append(float("nan") if state.value is None else float(state.value))
    _assert_matches(streamed, batch)


def test_time_features_at_equal_batch_time_features(bars: pd.DataFrame) -> None:
    batch = ind.time_features(pd.DatetimeIndex(bars.index))
    streamed = np.asarray([time_features_at(moment) for moment in bars.index], dtype=float)
    for position, column in enumerate(("tod_sin", "tod_cos", "dow_sin", "dow_cos")):
        _assert_matches(streamed[:, position], batch[column])


@pytest.mark.parametrize("prefix", [1, 2, 20, 21, 340, 1000])
def test_prefix_state_equals_batch_on_the_prefix(
    bars: pd.DataFrame, cfg: DictConfig, prefix: int
) -> None:
    """The state after m bars equals the batch value at bar m-1: no value depends on later bars."""
    head = bars.iloc[:prefix]
    batch = ind.build_indicators(head, cfg)
    state = StreamingBollinger.start(int(cfg.bb_period), float(cfg.bb_std))
    stoch = StreamingStochastic.start(int(cfg.stoch_k), int(cfg.stoch_d))
    rsi = StreamingRsi.start(int(cfg.rsi_period))
    for high, low, close in head[["high", "low", "close"]].to_numpy(dtype=float):
        state = state.update(close)
        stoch = stoch.update(high, low, close)
        rsi = rsi.update(close)
    bands, oscillator, rsi_value = state.value, stoch.value, rsi.value
    assert bands is not None and oscillator is not None and rsi_value is not None
    _assert_matches([bands[0]], [batch["bb_pct_b"].iloc[-1]])
    _assert_matches([oscillator[1]], [batch["stoch_d"].iloc[-1]])
    _assert_matches([rsi_value], [batch["rsi"].iloc[-1]])


def test_warm_up_values_are_undefined_until_the_window_is_full() -> None:
    bollinger = StreamingBollinger.start(3, 2.0)
    stochastic = StreamingStochastic.start(3, 2)
    log_returns = StreamingLogReturns.start([2])
    realized = StreamingRealizedVol.start(2)
    for close in (100.0, 101.0):
        bollinger = bollinger.update(close)
        stochastic = stochastic.update(close + 1.0, close - 1.0, close)
        log_returns = log_returns.update(close)
        realized = realized.update(close)
    bands = bollinger.value
    assert bands is not None and all(np.isnan(bands))
    k_value, d_value = stochastic.value  # type: ignore[misc]
    assert np.isnan(k_value)  # K is undefined before k_period bars
    assert np.isnan(d_value)
    assert np.isnan(log_returns.value[0])  # type: ignore[index]
    assert np.isnan(realized.value)  # type: ignore[arg-type]


def test_zero_range_and_zero_span_give_nan_not_infinity() -> None:
    stochastic = StreamingStochastic.start(2, 1)
    for _ in range(2):
        stochastic = stochastic.update(100.0, 100.0, 100.0)
    k_value, d_value = stochastic.value  # type: ignore[misc]
    assert np.isnan(k_value) and np.isnan(d_value)


@pytest.mark.parametrize(
    "factory, update_args",
    [
        (lambda: StreamingLogReturns.start([1]), (0.0,)),
        (lambda: StreamingLogReturns.start([1]), (-1.0,)),
        (lambda: StreamingRealizedVol.start(3), (float("nan"),)),
        (lambda: StreamingRsi.start(3), (float("inf"),)),
        (lambda: StreamingBollinger.start(3, 2.0), (float("nan"),)),
        (lambda: StreamingVolumeSpike.start(3), (float("nan"),)),
    ],
)
def test_missing_or_non_positive_inputs_are_refused(
    factory: Callable[[], Any], update_args: tuple[float, ...]
) -> None:
    with pytest.raises(ValueError):
        factory().update(*update_args)


def test_stochastic_refuses_low_above_high() -> None:
    with pytest.raises(ValueError, match="low"):
        StreamingStochastic.start(2, 2).update(high=99.0, low=100.0, close=99.5)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: StreamingRsi.start(0),
        lambda: StreamingBollinger.start(0, 2.0),
        lambda: StreamingStochastic.start(0, 3),
        lambda: StreamingStochastic.start(3, 0),
        lambda: StreamingLogReturns.start([]),
        lambda: StreamingLogReturns.start([0]),
        lambda: StreamingRealizedVol.start(0),
        lambda: StreamingVolumeSpike.start(0),
    ],
)
def test_invalid_periods_are_refused(factory: Callable[[], Any]) -> None:
    with pytest.raises(ValueError):
        factory()
