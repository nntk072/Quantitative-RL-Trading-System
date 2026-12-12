"""Pivot confirmation, ATR swings, and structure_levels wrapper contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from features.technical.structure import (
    detect_pivots,
    detect_swings,
    structure_levels,
    swing_features,
)
from features.technical.swings import (
    classify_structure,
    recent_unswept_swing_candidates,
    retained_swing_levels,
    swing_history,
)


def _pivot_bars() -> pd.DataFrame:
    idx = pd.date_range("2024-01-02 01:05", periods=10, freq="1min")
    highs = [101.0, 101.2, 101.4, 101.6, 102.0, 101.5, 101.0, 100.8, 100.6, 100.4]
    lows = [100.5, 100.3, 100.1, 99.9, 99.5, 100.0, 100.5, 100.8, 101.0, 101.2]
    closes = [100.8, 100.7, 100.6, 100.5, 101.0, 100.8, 100.6, 100.4, 100.2, 100.0]
    return pd.DataFrame({"open": closes, "high": highs, "low": lows, "close": closes}, index=idx)


def _accepted_swings() -> pd.DataFrame:
    """Return a compact accepted high/low event sequence for structure tests."""
    idx = pd.date_range("2025-01-06 16:30", periods=7, freq="1min", tz="Etc/GMT-3")
    return pd.DataFrame(
        {
            "swing_high_event": [False, True, False, True, False, True, False],
            "swing_low_event": [False, False, True, False, True, False, True],
            "swing_high_extreme": [np.nan, 10.0, np.nan, 12.0, np.nan, 11.0, np.nan],
            "swing_low_extreme": [np.nan, np.nan, 5.0, np.nan, 6.0, np.nan, 4.0],
            "swing_high_price": [np.nan, 10.0, np.nan, 12.0, np.nan, 11.0, np.nan],
            "swing_low_price": [np.nan, np.nan, 5.0, np.nan, 6.0, np.nan, 4.0],
        },
        index=idx,
    )


def test_classify_structure_labels_new_highs_and_lows_against_prior_events() -> None:
    result = classify_structure(_accepted_swings())

    assert result["structure"].tolist() == ["", "", "", "HH", "HL", "LH", "LL"]
    assert result["hh"].tolist() == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    assert result["hl"].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    assert result["lh"].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    assert result["ll"].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def test_swing_history_is_current_first_and_does_not_backfill() -> None:
    result = swing_history(_accepted_swings(), n=2)

    assert result.iloc[0].isna().all()
    assert result.loc[result.index[1], "swing_high_1"] == pytest.approx(10.0)
    assert np.isnan(result.loc[result.index[1], "swing_high_2"])
    assert result.loc[result.index[2], "swing_low_1"] == pytest.approx(5.0)
    assert result.loc[result.index[3], "swing_high_1"] == pytest.approx(12.0)
    assert result.loc[result.index[3], "swing_high_2"] == pytest.approx(10.0)
    assert result.loc[result.index[4], "swing_low_1"] == pytest.approx(6.0)
    assert result.loc[result.index[4], "swing_low_2"] == pytest.approx(5.0)
    assert result.loc[result.index[5], "swing_high_1"] == pytest.approx(11.0)
    assert result.loc[result.index[5], "swing_high_2"] == pytest.approx(12.0)


def test_pivot_confirmation_has_no_lookahead() -> None:
    bars = _pivot_bars()
    piv = detect_pivots(bars, left=2, right=2)
    assert bool(piv["pivot_high_event"].iloc[6])
    assert not bool(piv["pivot_high_event"].iloc[4])
    assert piv["pivot_high_location"].iloc[6] == pytest.approx(4)
    assert piv["pivot_high_price"].iloc[6] == pytest.approx(102.0)
    assert piv["pivot_high_extreme"].iloc[6] == pytest.approx(102.0)


def test_pivots_reject_equal_wick_ties() -> None:
    index = pd.date_range("2025-01-06 16:30", periods=5, freq="1min")
    bars = pd.DataFrame(
        {
            "high": [1.0, 3.0, 3.0, 2.0, 1.0],
            "low": [2.0, 0.0, 0.0, 1.0, 2.0],
        },
        index=index,
    )

    result = detect_pivots(bars, left=1, right=1)

    assert not result["pivot_high_event"].any()
    assert not result["pivot_low_event"].any()


def test_swings_only_visible_after_confirmation() -> None:
    bars = _pivot_bars()
    piv = detect_pivots(bars, left=2, right=2)
    swings = detect_swings(bars, piv, atr_mult=0.0)
    assert np.isnan(swings["swing_high_extreme"].iloc[4])
    assert swings["swing_high_extreme"].iloc[6] == pytest.approx(102.0)


def test_detect_swings_uses_supplied_atr_aligned_by_index() -> None:
    index = pd.date_range("2025-01-06 16:30", periods=3, freq="1min", tz="UTC")
    bars = pd.DataFrame(
        {
            "high": [101.0, 111.0, 105.0],
            "low": [99.0, 107.0, 103.0],
            "close": [100.0, 108.0, 104.0],
        },
        index=index,
    )
    pivots = pd.DataFrame(
        {
            "pivot_high_event": [False, True, False],
            "pivot_low_event": [False, False, False],
            "pivot_high_price": [np.nan, 110.0, np.nan],
            "pivot_low_price": [np.nan, np.nan, np.nan],
            "pivot_high_extreme": [np.nan, 111.0, np.nan],
            "pivot_low_extreme": [np.nan, np.nan, np.nan],
            "pivot_high_location": [np.nan, 0.0, np.nan],
            "pivot_low_location": [np.nan, np.nan, np.nan],
        },
        index=index,
    )
    supplied_atr = pd.Series([1.0, 10.0, 1.0], index=index[::-1])

    result = detect_swings(bars, pivots, atr=supplied_atr, atr_mult=0.5)

    assert result["swing_high_event"].tolist() == [False, False, True]
    assert result["swing_high_extreme"].iloc[2] == pytest.approx(111.0)


def test_detect_swings_alternates_accepted_high_and_low_events() -> None:
    bars = _pivot_bars().iloc[:4]
    pivots = pd.DataFrame(
        {
            "pivot_high_event": [False, True, False, True],
            "pivot_low_event": [False, False, True, False],
            "pivot_high_price": [np.nan, 10.0, np.nan, 12.0],
            "pivot_low_price": [np.nan, np.nan, 5.0, np.nan],
            "pivot_high_extreme": [np.nan, 10.0, np.nan, 12.0],
            "pivot_low_extreme": [np.nan, np.nan, 5.0, np.nan],
            "pivot_high_location": [np.nan, 0.0, np.nan, 2.0],
            "pivot_low_location": [np.nan, np.nan, 1.0, np.nan],
        },
        index=bars.index,
    )

    result = detect_swings(bars, pivots, atr=pd.Series(1.0, index=bars.index), atr_mult=0.0)

    assert result["swing_high_event"].tolist() == [False, True, False, True]
    assert result["swing_low_event"].tolist() == [False, False, True, False]
    assert result["swing_high_extreme"].iloc[3] == pytest.approx(12.0)


def test_detect_swings_freezes_atr_at_candidate_confirmation() -> None:
    index = pd.date_range("2025-01-06 16:30", periods=3, freq="1min")
    bars = pd.DataFrame(
        {"high": [10.0, 10.0, 10.0], "low": [8.0, 8.0, 8.0], "close": [10.0, 9.5, 9.0]},
        index=index,
    )
    pivots = pd.DataFrame(
        {
            "pivot_high_event": [True, False, False],
            "pivot_low_event": [False, False, False],
            "pivot_high_price": [10.0, np.nan, np.nan],
            "pivot_low_price": [np.nan, np.nan, np.nan],
            "pivot_high_extreme": [10.0, np.nan, np.nan],
            "pivot_low_extreme": [np.nan, np.nan, np.nan],
            "pivot_high_location": [0.0, np.nan, np.nan],
            "pivot_low_location": [np.nan, np.nan, np.nan],
        },
        index=index,
    )
    atr = pd.Series([2.0, 100.0, 100.0], index=index)

    result = detect_swings(bars, pivots, atr=atr, atr_mult=0.5)

    assert result["swing_high_event"].tolist() == [False, False, True]


def test_detect_swings_replaces_only_with_a_more_extreme_unaccepted_candidate() -> None:
    index = pd.date_range("2025-01-06 16:30", periods=3, freq="1min")
    bars = pd.DataFrame(
        {"high": [10.0, 9.0, 11.0], "low": [8.0, 8.0, 8.0], "close": [10.0, 9.6, 10.4]},
        index=index,
    )
    pivots = pd.DataFrame(
        {
            "pivot_high_event": [True, True, True],
            "pivot_low_event": [False, False, False],
            "pivot_high_price": [10.0, 9.0, 11.0],
            "pivot_low_price": [np.nan, np.nan, np.nan],
            "pivot_high_extreme": [10.0, 9.0, 11.0],
            "pivot_low_extreme": [np.nan, np.nan, np.nan],
            "pivot_high_location": [0.0, 1.0, 2.0],
            "pivot_low_location": [np.nan, np.nan, np.nan],
        },
        index=index,
    )

    result = detect_swings(bars, pivots, atr=pd.Series(1.0, index=index), atr_mult=0.5)

    assert result["swing_high_event"].tolist() == [False, False, True]
    assert result["swing_high_extreme"].iloc[2] == pytest.approx(11.0)


@pytest.mark.parametrize(
    ("count", "price_increment", "confirmation_delay_ms", "message"),
    (
        (0, None, 0, "count must be at least one"),
        (1, 0.0, 0, "price_increment must be finite and positive"),
        (1, float("inf"), 0, "price_increment must be finite and positive"),
        (1, None, -1, "confirmation_delay_ms must be nonnegative"),
    ),
)
def test_recent_swing_candidates_reject_invalid_limits(
    count: int,
    price_increment: float | None,
    confirmation_delay_ms: int,
    message: str,
) -> None:
    bars = _pivot_bars()
    swings = pd.DataFrame(index=bars.index)

    with pytest.raises(ValueError, match=message):
        recent_unswept_swing_candidates(
            swings,
            bars,
            count=count,
            price_increment=price_increment,
            confirmation_delay_ms=confirmation_delay_ms,
        )


def test_recent_swing_candidates_reject_different_bar_indexes() -> None:
    bars = _pivot_bars()
    swings = pd.DataFrame(index=bars.index[1:])

    with pytest.raises(ValueError, match="identical indexes"):
        recent_unswept_swing_candidates(swings, bars)


def test_structure_levels_wrapper_columns() -> None:
    bars = _pivot_bars()
    result = structure_levels(bars, swing_period=2)
    assert "last_swing_high" in result.columns
    assert "last_swing_low" in result.columns


def test_swing_features_are_causal() -> None:
    bars = _pivot_bars()
    piv = detect_pivots(bars, left=2, right=2)
    swings = detect_swings(bars, piv, atr_mult=0.0)
    feat = swing_features(bars, swings, classify_structure(swings))
    trunc = bars.iloc[:8]
    piv_t = detect_pivots(trunc, left=2, right=2)
    sw_t = detect_swings(trunc, piv_t, atr_mult=0.0)
    feat_t = swing_features(trunc, sw_t, classify_structure(sw_t))
    overlap = feat_t.index[:6]
    pd.testing.assert_series_equal(
        feat.loc[overlap, "last_swing_side"],
        feat_t.loc[overlap, "last_swing_side"],
        check_names=False,
    )


def test_features_invariant_to_future_data() -> None:
    bars = _pivot_bars()
    full = structure_levels(bars, swing_period=2)
    trunc = structure_levels(bars.iloc[:8], swing_period=2)
    pd.testing.assert_series_equal(
        full["last_swing_high"].iloc[:6],
        trunc["last_swing_high"].iloc[:6],
        check_names=False,
    )


def test_retained_levels_appear_only_after_confirmation() -> None:
    bars = _pivot_bars()
    piv = detect_pivots(bars, left=2, right=2)
    swings = detect_swings(bars, piv, atr_mult=0.0)
    retained = retained_swing_levels(swings, bars)
    # The high at bar 4 is confirmed at bar 6; it must be absent before then.
    assert retained["n_retained_highs"].iloc[4] == 0
    assert retained["n_retained_highs"].iloc[6] == 1
    assert retained["retained_high_1"].iloc[6] == pytest.approx(102.0)


def test_retained_levels_are_removed_on_body_close_through() -> None:
    n = 40
    idx = pd.date_range("2024-01-02 01:05", periods=n, freq="1min")
    close = np.full(n, 100.0)
    # V-shaped swing low confirmed at bar 9, then price breaks below it.
    close[6] = 99.0
    close[7] = 98.0
    close[8] = 99.0
    close[9] = 100.0
    close[20:] = 97.0
    bars = pd.DataFrame(
        {"open": close, "high": close + 0.5, "low": close - 0.5, "close": close},
        index=idx,
    )
    piv = detect_pivots(bars, left=2, right=2)
    swings = detect_swings(bars, piv, atr_mult=0.0)
    retained = retained_swing_levels(swings, bars)
    # Before the sweep the low is retained; after, it is gone.
    assert retained["n_retained_lows"].iloc[15] == 1
    assert retained["n_retained_lows"].iloc[25] == 0


def test_swept_event_preserved_independently_of_retained_set() -> None:
    """A swept level must be distinguishable from one that never existed."""
    n = 40
    idx = pd.date_range("2024-01-02 01:05", periods=n, freq="1min")
    close = np.full(n, 100.0)
    close[6] = 99.0
    close[7] = 98.0
    close[8] = 99.0
    close[9] = 100.0
    close[20:] = 97.0
    close[20] = 100.0  # wick sweep and close back above the retained level
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
        },
        index=idx,
    )
    bars.loc[idx[20], "low"] = 96.0
    piv = detect_pivots(bars, left=2, right=2)
    swings = detect_swings(bars, piv, atr_mult=0.0)
    retained = retained_swing_levels(swings, bars)
    # A level was retained and later swept: the swept event column records it.
    assert retained["n_retained_lows"].iloc[15] == 1
    assert retained["n_retained_lows"].iloc[25] == 0
    assert np.isfinite(retained["swept_low"].iloc[20])
    assert retained["swept_low_loc"].iloc[20] == pytest.approx(7.0)


def test_retained_levels_incremental_equals_full_run() -> None:
    """Running incrementally must reproduce the full-dataset retained state.

    Catches accidental vectorized lookahead: any future-bar dependence would
    make the two differ on the overlap.
    """
    bars = _pivot_bars()
    piv = detect_pivots(bars, left=2, right=2)
    swings = detect_swings(bars, piv, atr_mult=0.0)
    full = retained_swing_levels(swings, bars)

    trunc = bars.iloc[:8]
    piv_t = detect_pivots(trunc, left=2, right=2)
    sw_t = detect_swings(trunc, piv_t, atr_mult=0.0)
    part = retained_swing_levels(sw_t, trunc)

    overlap = part.index[:6]
    pd.testing.assert_series_equal(
        full["n_retained_highs"].loc[overlap],
        part["n_retained_highs"].loc[overlap],
        check_names=False,
    )
    pd.testing.assert_series_equal(
        full["n_retained_lows"].loc[overlap],
        part["n_retained_lows"].loc[overlap],
        check_names=False,
    )


def test_last_swing_columns_unchanged_by_retained_levels() -> None:
    """Backward compat: last_swing_* keeps its legacy meaning exactly."""
    bars = _pivot_bars()
    legacy = structure_levels(bars, swing_period=2)
    assert "last_swing_high" in legacy.columns
    assert "last_swing_low" in legacy.columns
    assert "retained_high_1" in legacy.columns
    assert "retained_low_1" in legacy.columns
    # last_swing_* must still equal the accepted zigzag extreme.
    piv = detect_pivots(bars, left=2, right=2)
    swings = detect_swings(bars, piv, atr_mult=0.0)
    pd.testing.assert_series_equal(
        legacy["last_swing_high"],
        swings["swing_high_extreme"],
        check_names=False,
    )
    pd.testing.assert_series_equal(
        legacy["last_swing_low"],
        swings["swing_low_extreme"],
        check_names=False,
    )


def test_recent_unswept_candidates_are_newest_first_and_keep_provenance() -> None:
    idx = pd.date_range("2026-01-05 09:00", periods=5, freq="5min", tz="UTC")
    bars = pd.DataFrame(
        {
            "high": [100.0, 100.0, 100.0, 111.0, 100.0],
            "low": [99.0, 99.0, 99.0, 99.0, 99.0],
            "close": [100.0, 100.0, 100.0, 100.0, 100.0],
        },
        index=idx,
    )
    swings = pd.DataFrame(
        {
            "swing_high_event": [False, True, True, False, True],
            "swing_low_event": [False] * len(idx),
            "swing_high_extreme": [np.nan, 110.0, 108.0, np.nan, 105.0],
            "swing_low_extreme": [np.nan] * len(idx),
            "swing_high_location": [np.nan, 0.0, 1.0, np.nan, 3.0],
            "swing_low_location": [np.nan] * len(idx),
        },
        index=idx,
    )

    result = recent_unswept_swing_candidates(swings, bars, count=3)

    assert result.loc[idx[2], "swing_high_candidate_1"] == pytest.approx(108.0)
    assert result.loc[idx[2], "swing_high_candidate_2"] == pytest.approx(110.0)
    assert result.loc[idx[2], "swing_high_candidate_1_age_bars"] == 0
    assert result.loc[idx[2], "swing_high_candidate_1_pivot_time_ms"] == idx[1].value // 1_000_000
    assert result.loc[idx[2], "swing_high_candidate_1_confirmed_at_ms"] == idx[2].value // 1_000_000
    # A wick sweep is context; the level stays usable until close-through.
    assert result.loc[idx[3], "swing_high_candidate_1"] == pytest.approx(108.0)
    assert result.loc[idx[4], "swing_high_candidate_1"] == pytest.approx(105.0)


def test_recent_unswept_candidate_is_not_visible_if_swept_on_confirmation_bar() -> None:
    idx = pd.date_range("2026-01-05 09:00", periods=3, freq="5min", tz="UTC")
    bars = pd.DataFrame(
        {
            "high": [100.0, 111.0, 100.0],
            "low": [99.0, 99.0, 99.0],
            "close": [100.0, 100.0, 100.0],
        },
        index=idx,
    )
    swings = pd.DataFrame(
        {
            "swing_high_event": [False, True, False],
            "swing_low_event": [False] * len(idx),
            "swing_high_extreme": [np.nan, 110.0, np.nan],
            "swing_low_extreme": [np.nan] * len(idx),
            "swing_high_location": [np.nan, 0.0, np.nan],
            "swing_low_location": [np.nan] * len(idx),
        },
        index=idx,
    )

    result = recent_unswept_swing_candidates(swings, bars, count=3)

    assert result.loc[idx[1], "swing_high_candidate_1"] == pytest.approx(110.0)


def test_recent_candidate_expires_only_after_close_through() -> None:
    idx = pd.date_range("2026-01-05 09:00", periods=3, freq="1min", tz="UTC")
    bars = pd.DataFrame(
        {
            "high": [100.0, 111.0, 112.0],
            "low": [99.0, 99.0, 99.0],
            "close": [100.0, 100.0, 111.0],
        },
        index=idx,
    )
    swings = pd.DataFrame(
        {
            "swing_high_event": [False, True, False],
            "swing_low_event": [False] * 3,
            "swing_high_extreme": [np.nan, 110.0, np.nan],
            "swing_low_extreme": [np.nan] * 3,
            "swing_high_location": [np.nan, 0.0, np.nan],
            "swing_low_location": [np.nan] * 3,
        },
        index=idx,
    )

    result = recent_unswept_swing_candidates(swings, bars, count=3)

    assert result.loc[idx[1], "swing_high_candidate_1"] == pytest.approx(110.0)
    assert pd.isna(result.loc[idx[2], "swing_high_candidate_1"])


def test_recent_candidates_keep_newest_level_at_configured_tick_precision() -> None:
    idx = pd.date_range("2026-01-05 09:00", periods=4, freq="5min", tz="UTC")
    bars = pd.DataFrame(
        {"high": [100.0] * 4, "low": [99.0] * 4, "close": [99.5] * 4},
        index=idx,
    )
    swings = pd.DataFrame(
        {
            "swing_high_event": [False, True, True, False],
            "swing_low_event": [False] * len(idx),
            "swing_high_extreme": [np.nan, 110.001, 110.004, np.nan],
            "swing_low_extreme": [np.nan] * len(idx),
            "swing_high_location": [np.nan, 0.0, 1.0, np.nan],
            "swing_low_location": [np.nan] * len(idx),
        },
        index=idx,
    )

    result = recent_unswept_swing_candidates(swings, bars, count=3, price_increment=0.01)

    assert result.loc[idx[2], "swing_high_candidate_1"] == pytest.approx(110.004)
    assert pd.isna(result.loc[idx[2], "swing_high_candidate_2"])


def test_bars_since_last_swing_scales_by_obs_window() -> None:
    n = 61
    idx = pd.date_range("2025-01-06 16:30", periods=n, freq="1min")
    close = np.full(n, 100.0)
    bars = pd.DataFrame(
        {"open": close, "high": close + 1, "low": close - 1, "close": close},
        index=idx,
    )
    high_event = np.zeros(n, dtype=bool)
    high_event[0] = True
    swings = pd.DataFrame(
        {
            "swing_high_event": high_event,
            "swing_low_event": np.zeros(n, dtype=bool),
            "swing_high_extreme": close,
            "swing_low_extreme": close,
            "swing_high_price": close,
            "swing_low_price": close,
        },
        index=idx,
    )
    feat = swing_features(
        bars,
        swings,
        classify_structure(swings),
        atr=pd.Series(1.0, index=idx),
        obs_window=60,
    )
    since = feat["bars_since_last_swing"]
    assert since.iloc[0] == pytest.approx(0.0)
    assert since.iloc[30] == pytest.approx(0.5)
    assert since.iloc[60] == pytest.approx(1.0)
    assert float(since.max()) <= 1.0


def test_stop_levels_keep_every_pivot_until_a_close_goes_through_it() -> None:
    from features.pipeline.structure_stage import _unswept_levels
    from features.technical.structure import detect_pivots

    low = [10.0, 9, 8, 7, 8, 9, 10, 9.5, 9, 8.5, 9, 9.5, 10, 6, 10]
    bars = pd.DataFrame(
        {"open": low, "high": [v + 1 for v in low], "low": low, "close": [v + 0.5 for v in low]},
        index=pd.date_range("2025-01-02 10:00", periods=len(low), freq="1min", tz="UTC"),
    )
    bars.loc[bars.index[13], "close"] = 7.5  # closes below 8.5, not below 7
    levels = _unswept_levels(detect_pivots(bars, left=3, right=3), bars)
    # Two pivot lows are known before bar 13: 8.5 (newest) and 7.
    assert levels.iloc[12][["swing_low_unswept_1", "swing_low_unswept_2"]].tolist() == [8.5, 7.0]
    assert levels.iloc[13]["swing_low_unswept_1"] == 7.0
