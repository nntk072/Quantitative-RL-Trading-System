"""Batch-versus-streaming equivalence and prefix causality of the structure kernels (CAUSAL-FEATURE-GRAPH items 5, 7).

Each streaming kernel in ``features.technical.streaming_structure`` must reproduce its batch definition
column for column and value for value, on synthetic series, the example bars, a partial final
higher-timeframe bin, a flat final candle, a flat series, NaN-injected bars and series shorter than the
fractal window. The row at bar ``t`` must be the same whether or not later bars are present.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.context.liquidity import detect_bos
from features.pipeline.structure_stage import (
    htf_structure_block,
    htf_structure_params,
    m1_structure_block,
    m1_structure_params,
)
from features.technical.indicators import atr
from features.technical.streaming_structure import (
    classify_structure_streaming,
    detect_bos_streaming,
    recent_unswept_swing_candidates_streaming,
    retained_swing_levels_streaming,
    swing_features_streaming,
    swing_history_streaming,
)
from features.technical.streaming_swings import swing_frame
from features.technical.structure import structure_levels
from features.technical.swings import (
    classify_structure,
    recent_unswept_swing_candidates,
    retained_swing_levels,
    swing_features,
    swing_history,
)
from market_data.arrow_schemas import mt5_export_to_bars
from market_data.transforms.resample import resample

REPO = Path(__file__).resolve().parents[3]
EXAMPLE = REPO / "data" / "examples" / "US100.cash_M1_202412300105_202501020334.csv"
CASES = (
    "synthetic0",
    "synthetic1",
    "example",
    "partial_h1",
    "flat_final",
    "flat_series",
    "nan_injected",
    "short1",
    "short2",
    "short5",
    "short8",
)


def _synthetic(seed: int, n: int = 700) -> pd.DataFrame:
    """Return a random OHLC series with a minute index.

    Args:
        seed: Random seed.
        n: Number of bars.

    Returns:
        OHLC and volume columns on a datetime index.
    """
    rng = np.random.default_rng(seed)
    close = 100.0 + (rng.normal(0.0, 1.0, n).cumsum() * 0.5)
    open_ = np.r_[close[0], close[:-1]] + rng.normal(0.0, 0.1, n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0.0, 0.4, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.0, 0.4, n))
    index = pd.date_range("2025-01-02 08:00", periods=n, freq="min")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": 1.0},
        index=index,
    )


@pytest.fixture(scope="module")
def example_bars() -> pd.DataFrame:
    raw = pd.read_csv(EXAMPLE, sep="\t", dtype=str).rename(columns=lambda n: n.strip("<>"))
    table, problems = mt5_export_to_bars(raw, instrument_id="US100.cash", timeframe="M1")
    assert problems == []
    frame: pd.DataFrame = table.select(
        ["event_time", "open", "high", "low", "close", "volume"]
    ).to_pandas()
    frame.index = pd.DatetimeIndex(frame.pop("event_time"))
    return frame


def _bars(case: str, example: pd.DataFrame) -> pd.DataFrame:
    """Return the bars of one named case.

    Args:
        case: One of ``CASES``.
        example: The example M1 bars.

    Returns:
        OHLC bars with a datetime index.
    """
    if case == "synthetic0":
        return _synthetic(0)
    if case == "synthetic1":
        return _synthetic(1)
    if case == "example":
        return example.iloc[:1500].copy()
    if case == "partial_h1":
        # The last hour is covered by fewer M1 bars than a full hour.
        return resample(_synthetic(6, n=1000).iloc[:603], "H1")  # type: ignore[arg-type]
    if case == "flat_final":
        bars = _synthetic(4).copy()
        last = bars.index[-1]
        bars.loc[last, ["open", "high", "low", "close"]] = bars.iloc[-2]["close"]
        return bars
    if case == "flat_series":
        bars = _synthetic(5, n=60).copy()
        bars[["open", "high", "low", "close"]] = 100.0
        return bars
    if case == "nan_injected":
        bars = _synthetic(7, n=500).copy()
        bars.iloc[[40, 41, 200, 350], bars.columns.get_loc("close")] = np.nan
        bars.iloc[[120, 301], bars.columns.get_loc("high")] = np.nan
        bars.iloc[[260], bars.columns.get_loc("low")] = np.nan
        return bars
    length = int(case.removeprefix("short"))
    return _synthetic(8, n=length)


@pytest.fixture(scope="module")
def case_bars(example_bars: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {case: _bars(case, example_bars) for case in CASES}


def _batch_swings(bars: pd.DataFrame) -> pd.DataFrame:
    return swing_frame(bars, left=3, right=3, atr_mult=0.5, engine="batch")


def _streaming_swings(bars: pd.DataFrame) -> pd.DataFrame:
    return swing_frame(bars, left=3, right=3, atr_mult=0.5, engine="streaming")


def _has_events(swings: pd.DataFrame) -> bool:
    return bool(swings["swing_high_event"].any() or swings["swing_low_event"].any())


@pytest.mark.parametrize("case", CASES)
def test_classify_structure_streaming_equals_batch(
    case: str, case_bars: dict[str, pd.DataFrame]
) -> None:
    swings = _batch_swings(case_bars[case])
    streamed = classify_structure_streaming(swings)
    pd.testing.assert_frame_equal(streamed, classify_structure(swings), check_exact=True)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("obs_window", [1, 60])
def test_swing_features_streaming_equals_batch(
    case: str, obs_window: int, case_bars: dict[str, pd.DataFrame]
) -> None:
    bars = case_bars[case]
    swings = _batch_swings(bars)
    structure = classify_structure(swings)
    batch = swing_features(bars, swings, structure, obs_window=obs_window)
    streamed = swing_features_streaming(bars, swings, structure, obs_window=obs_window)
    pd.testing.assert_frame_equal(streamed, batch, check_exact=True)


@pytest.mark.parametrize("case", CASES)
def test_swing_features_streaming_equals_batch_with_explicit_atr(
    case: str, case_bars: dict[str, pd.DataFrame]
) -> None:
    bars = case_bars[case]
    swings = _batch_swings(bars)
    structure = classify_structure(swings)
    # A zero ATR at the start and a NaN ATR inside the series exercise the non-positive branch.
    values = atr(bars, period=14).copy()
    values.iloc[: min(3, len(values))] = 0.0
    if len(values) > 10:
        values.iloc[10] = np.nan
    batch = swing_features(bars, swings, structure, atr=values, obs_window=30)
    streamed = swing_features_streaming(bars, swings, structure, atr=values, obs_window=30)
    pd.testing.assert_frame_equal(streamed, batch, check_exact=True)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("n", [1, 3])
def test_swing_history_streaming_equals_batch(
    case: str, n: int, case_bars: dict[str, pd.DataFrame]
) -> None:
    swings = _batch_swings(case_bars[case])
    streamed = swing_history_streaming(swings, n=n)
    pd.testing.assert_frame_equal(streamed, swing_history(swings, n=n), check_exact=True)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("max_levels", [1, 8])
def test_retained_levels_streaming_equals_batch(
    case: str, max_levels: int, case_bars: dict[str, pd.DataFrame]
) -> None:
    bars = case_bars[case]
    swings = _batch_swings(bars)
    streamed = retained_swing_levels_streaming(swings, bars, max_levels=max_levels)
    batch = retained_swing_levels(swings, bars, max_levels=max_levels)
    pd.testing.assert_frame_equal(streamed, batch, check_exact=True)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("price_increment", [None, 0.5])
@pytest.mark.parametrize("delay_ms", [0, 60_000])
def test_candidates_streaming_equals_batch(
    case: str,
    count: int,
    price_increment: float | None,
    delay_ms: int,
    case_bars: dict[str, pd.DataFrame],
) -> None:
    bars = case_bars[case]
    swings = _batch_swings(bars)
    streamed = recent_unswept_swing_candidates_streaming(
        swings,
        bars,
        count=count,
        price_increment=price_increment,
        confirmation_delay_ms=delay_ms,
    )
    batch = recent_unswept_swing_candidates(
        swings,
        bars,
        count=count,
        price_increment=price_increment,
        confirmation_delay_ms=delay_ms,
    )
    pd.testing.assert_frame_equal(streamed, batch, check_exact=True)


@pytest.mark.parametrize("case", CASES)
def test_bos_streaming_equals_batch(case: str, case_bars: dict[str, pd.DataFrame]) -> None:
    bars = case_bars[case]
    swings = _batch_swings(bars)
    levels = structure_levels(bars, swing_period=3, atr_mult=0.5, swings=swings)
    levels = levels[["last_swing_high", "last_swing_low"]]
    streamed = detect_bos_streaming(bars, levels)
    pd.testing.assert_frame_equal(streamed, detect_bos(bars, levels), check_exact=True)


def test_synthetic_case_exercises_every_branch(case_bars: dict[str, pd.DataFrame]) -> None:
    # Equality on a series with no events or sweeps would be vacuous; these branches must fire.
    bars = case_bars["synthetic0"]
    swings = _batch_swings(bars)
    assert _has_events(swings)
    retained = retained_swing_levels(swings, bars)
    assert retained["swept_high"].notna().any() or retained["swept_low"].notna().any()
    candidates = recent_unswept_swing_candidates(swings, bars, count=3, price_increment=0.5)
    assert candidates["swing_high_candidate_1"].notna().any()
    structure = classify_structure(swings)
    assert structure["structure"].isin(["HH", "HL", "LH", "LL"]).any()


@pytest.mark.parametrize("case", ["synthetic0", "example", "nan_injected", "partial_h1"])
@pytest.mark.parametrize("cut_fraction", [0.01, 0.2, 0.55, 0.9])
def test_structure_kernels_are_prefix_invariant(
    case: str, cut_fraction: float, case_bars: dict[str, pd.DataFrame]
) -> None:
    # Every kernel's row t is identical whether or not bars after t are present.
    bars = case_bars[case]
    cut = max(1, int(len(bars) * cut_fraction))
    head = bars.iloc[:cut]
    full_swings = _streaming_swings(bars)
    head_swings = _streaming_swings(head)
    full_structure = classify_structure_streaming(full_swings)
    head_structure = classify_structure_streaming(head_swings)
    checks = [
        (
            classify_structure_streaming(head_swings),
            full_structure.iloc[:cut],
        ),
        (
            swing_features_streaming(head, head_swings, head_structure, obs_window=60),
            swing_features_streaming(bars, full_swings, full_structure, obs_window=60).iloc[:cut],
        ),
        (
            swing_history_streaming(head_swings, n=3),
            swing_history_streaming(full_swings, n=3).iloc[:cut],
        ),
        (
            retained_swing_levels_streaming(head_swings, head, max_levels=8),
            retained_swing_levels_streaming(full_swings, bars, max_levels=8).iloc[:cut],
        ),
        (
            recent_unswept_swing_candidates_streaming(
                head_swings, head, count=3, price_increment=0.5, confirmation_delay_ms=60_000
            ),
            recent_unswept_swing_candidates_streaming(
                full_swings, bars, count=3, price_increment=0.5, confirmation_delay_ms=60_000
            ).iloc[:cut],
        ),
    ]
    for head_frame, full_frame in checks:
        pd.testing.assert_frame_equal(head_frame, full_frame, check_exact=True, check_freq=False)


@pytest.mark.parametrize("case", ["synthetic1", "example", "nan_injected", "short5"])
def test_m1_structure_block_streaming_equals_batch(
    case: str, case_bars: dict[str, pd.DataFrame]
) -> None:
    bars = case_bars[case]
    params = m1_structure_params(None)
    batch = m1_structure_block(bars, {**params, "swing_engine": "batch"})
    streamed = m1_structure_block(bars, {**params, "swing_engine": "streaming"})
    pd.testing.assert_frame_equal(streamed, batch, check_exact=True)


@pytest.mark.parametrize("timeframe", ["M5", "H1", "H4"])
@pytest.mark.parametrize("candidates", [1, 3])
def test_htf_structure_block_streaming_equals_batch(
    example_bars: pd.DataFrame, timeframe: str, candidates: int
) -> None:
    bars = resample(example_bars, timeframe)  # type: ignore[arg-type]
    params = htf_structure_params(timeframe, None)
    params["swing_candidate_count"] = candidates
    params["price_increment"] = 0.5
    batch = htf_structure_block(bars, {**params, "swing_engine": "batch"})
    streamed = htf_structure_block(bars, {**params, "swing_engine": "streaming"})
    pd.testing.assert_frame_equal(streamed, batch, check_exact=True)


def test_htf_partial_final_bin_structure_streams_equal(case_bars: dict[str, pd.DataFrame]) -> None:
    bars = case_bars["partial_h1"]
    params = htf_structure_params("H1", None)
    params["swing_candidate_count"] = 3
    params["price_increment"] = 0.5
    batch = htf_structure_block(bars, {**params, "swing_engine": "batch"})
    streamed = htf_structure_block(bars, {**params, "swing_engine": "streaming"})
    pd.testing.assert_frame_equal(streamed, batch, check_exact=True)


def test_candidate_argument_validation_matches_batch() -> None:
    bars = _synthetic(0, n=50)
    swings = _batch_swings(bars)
    with pytest.raises(ValueError, match="count must be at least one"):
        recent_unswept_swing_candidates_streaming(swings, bars, count=0)
    with pytest.raises(ValueError, match="price_increment must be finite and positive"):
        recent_unswept_swing_candidates_streaming(swings, bars, price_increment=0.0)
    with pytest.raises(ValueError, match="confirmation_delay_ms must be nonnegative"):
        recent_unswept_swing_candidates_streaming(swings, bars, confirmation_delay_ms=-1)
