"""Leading-null runs of the H4 and D1 technical blocks on a fixture long enough to observe them (item 9c).

The two-day example leaves every H4 and D1 block null, so the leading-run classes of those nodes are
not observed there. This module uses a deterministic 40-day synthetic minute series, a 24-hour
index with no session schedule, which is not the exposed 2026 reporting interval. It checks three
things for every technical family of the H4 and D1 blocks:

- for each constant-warm-up node, the largest measured leading-null run over its columns is at most
  the declared ``warmup_bars``, and the declaration exceeds it by at most one bar. The one-bar slack
  is the batch convention (a first value that needs ``n`` bars is declared ``n``) and is not
  corrected here;
- the RSI run is not a constant: it ends at the first down move. It is declared as a confirmation
  event, and its first finite value is the first bar whose change is negative;
- known answers from the batch definitions: the ADX leading run is ``2 * period - 1`` bars;
- after alignment to the M1 spine, each column is finite from its first available value onward, and
  its first available value is not before the close of the first finite higher-timeframe bar, so no
  value is back-filled into a bar that has not closed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig

from configuration.configuration_loader import load_config
from features.pipeline.feature_registry import technical_nodes
from features.technical.indicators import TECHNICAL_FAMILIES, technical_family_frame
from market_data.transforms.align import align_timeframes, timeframe_close_times
from market_data.transforms.resample import resample

TIMEFRAMES = ("H4", "D1")
DAYS = 40
SEED = 20250106
# Rows per day, minutes. The synthetic index is continuous over 24 hours.
MINUTES_PER_DAY = 1440


@pytest.fixture(scope="module")
def cfg() -> DictConfig:
    return load_config()


@pytest.fixture(scope="module")
def minute_bars() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    index = pd.date_range("2025-01-06 00:00", periods=DAYS * MINUTES_PER_DAY, freq="min", tz="UTC")
    close = 2.0e4 + np.cumsum(rng.normal(0.0, 1.0, len(index)))
    high = close + np.abs(rng.normal(0.0, 0.8, len(index)))
    low = close - np.abs(rng.normal(0.0, 0.8, len(index)))
    return pd.DataFrame(
        {
            "open": close,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.integers(1, 50, len(index)).astype(float),
        },
        index=index,
    )


def _leading_nulls(values: pd.Series) -> int:
    """Return the number of leading null entries of a series.

    Args:
        values: A block column.

    Returns:
        The count of nulls before the first finite value, or the length if there is none.
    """
    finite = np.isfinite(values.to_numpy(dtype=float))
    return int(np.argmax(finite)) if finite.any() else len(values)


def _declared_families(cfg: DictConfig, timeframe: str) -> dict[str, tuple[list[str], int, str]]:
    """Map each technical family of one timeframe to its block columns and declared policy.

    Args:
        cfg: The resolved configuration.
        timeframe: Higher timeframe label.

    Returns:
        Family node id to ``(block column names, warmup_bars, validity)``.
    """
    prefix = f"{timeframe}_"
    families: dict[str, tuple[list[str], int, str]] = {}
    for node in technical_nodes(cfg.features, [timeframe]):
        if not node.outputs:
            continue  # the bars node carries no output
        columns = [
            column.name[len(prefix) :] if column.name.startswith(prefix) else column.name
            for column in node.outputs
        ]
        families[node.node_id] = (columns, node.warmup_bars, node.validity)
    return families


@pytest.fixture(scope="module")
def blocks(minute_bars: pd.DataFrame, cfg: DictConfig) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for timeframe in TIMEFRAMES:
        bars = resample(minute_bars, timeframe)  # type: ignore[arg-type]
        parts = [
            technical_family_frame(bars, cfg.features, family) for family in TECHNICAL_FAMILIES
        ]
        out[timeframe] = pd.concat(parts, axis=1)
    return out


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_fixture_is_long_enough_for_the_slowest_declared_warmup(
    blocks: dict[str, pd.DataFrame], timeframe: str
) -> None:
    # The daily block needs more bars than its largest declared warm-up; the H4 block needs more than
    # its own. Otherwise the test would observe only nulls.
    assert len(blocks[timeframe]) > 30


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_measured_leading_nulls_are_within_the_declared_warmup(
    blocks: dict[str, pd.DataFrame], cfg: DictConfig, timeframe: str
) -> None:
    families = _declared_families(cfg, timeframe)
    block = blocks[timeframe]
    declared_columns = [c for columns, _, _ in families.values() for c in columns]
    assert sorted(declared_columns) == sorted(block.columns)
    observed_nonzero = 0
    for node_id, (columns, warmup, validity) in families.items():
        if validity != "finite_after_warmup":
            continue
        measured = [_leading_nulls(block[column]) for column in columns]
        observed_nonzero += sum(run > 0 for run in measured)
        assert max(measured) <= warmup, (node_id, measured, warmup)
        assert warmup - max(measured) <= 1, (node_id, measured, warmup)
        for column, run in zip(columns, measured, strict=True):
            tail = block[column].iloc[run:].to_numpy(dtype=float)
            assert np.isfinite(tail).all(), column
    # Non-vacuity: this fixture does observe leading runs on the block.
    assert observed_nonzero >= 10


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_rsi_leading_null_is_first_bar_only(
    minute_bars: pd.DataFrame, blocks: dict[str, pd.DataFrame], timeframe: str
) -> None:
    # The first bar has no close-to-close delta; gain-only prefix bars resolve to 100.0.
    bars = resample(minute_bars, timeframe)  # type: ignore[arg-type]
    delta = bars["close"].diff().to_numpy(dtype=float)
    first_down = int(np.flatnonzero(delta < 0)[0])
    rsi = blocks[timeframe]["rsi"].to_numpy(dtype=float)
    assert _leading_nulls(blocks[timeframe]["rsi"]) == 1
    if first_down > 1:
        assert np.allclose(rsi[1:first_down], 100.0)
    assert np.isfinite(rsi[1:]).all()


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_adx_leading_run_is_two_period_minus_one(
    blocks: dict[str, pd.DataFrame], cfg: DictConfig, timeframe: str
) -> None:
    block = blocks[timeframe]
    period = int(cfg.features.adx_period)
    assert _leading_nulls(block["adx"]) == 2 * period - 1
    assert _leading_nulls(block["plus_di"]) == period


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_aligned_columns_are_finite_after_their_first_value_and_not_before_close(
    minute_bars: pd.DataFrame, blocks: dict[str, pd.DataFrame], timeframe: str
) -> None:
    bars = resample(minute_bars, timeframe)  # type: ignore[arg-type]
    block = blocks[timeframe]
    closes = timeframe_close_times(bars, timeframe, {}, "08:30")
    spine = pd.DataFrame(index=minute_bars.index)
    aligned = align_timeframes(spine, {timeframe: block}, availability_times={timeframe: closes})
    for column in block.columns:
        name = f"{timeframe}_{column}" if f"{timeframe}_{column}" in aligned.columns else column
        series = aligned[name]
        valid = series.notna().to_numpy()
        if not valid.any():
            continue  # a column the fixture leaves null on the spine is not a counterexample
        first = int(np.argmax(valid))
        assert valid[first:].all(), name
        first_bar = block[column].notna().to_numpy()
        first_tf = int(np.argmax(first_bar))
        assert minute_bars.index[first] >= closes.iloc[first_tf], (name, first)


def test_every_declared_higher_timeframe_family_is_observed_on_the_spine(
    minute_bars: pd.DataFrame, blocks: dict[str, pd.DataFrame], cfg: DictConfig
) -> None:
    # Without this, the alignment test would pass vacuously on an all-null block.
    for timeframe in TIMEFRAMES:
        bars = resample(minute_bars, timeframe)  # type: ignore[arg-type]
        closes = timeframe_close_times(bars, timeframe, {}, "08:30")
        aligned = align_timeframes(
            pd.DataFrame(index=minute_bars.index),
            {timeframe: blocks[timeframe]},
            availability_times={timeframe: closes},
        )
        observed = [name for name in aligned.columns if aligned[name].notna().any()]
        assert len(observed) == len(blocks[timeframe].columns), timeframe
