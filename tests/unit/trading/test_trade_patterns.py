from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from trading.orders.patterns import (
    pattern_allowed,
    pattern_context,
    pattern_possible_before_stop,
    session_of,
    validate_trade_patterns,
)


def _allowed(patterns: list[dict[str, Any]], **overrides: Any) -> bool:
    kwargs: dict[str, Any] = {
        "setup": "po3",
        "timeframe": "M3",
        "direction": 1,
        "time": pd.Timestamp("2026-01-05 11:00", tz="America/Chicago"),
        "h1_trend": 1.0,
        "stop_distance": 0.5,
        "atr_m15": 1.0,
    }
    kwargs.update(overrides)
    return pattern_allowed(patterns, **kwargs)


def _m1_series(
    days: int = 4, seed: int = 0
) -> tuple[pd.DatetimeIndex, npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]]:
    index = pd.date_range("2026-01-05 00:00", periods=days * 24 * 60, freq="1min", tz="UTC")
    rng = np.random.default_rng(seed)
    close = 20_000.0 + np.cumsum(rng.normal(0.0, 2.0, len(index)))
    high = close + rng.uniform(0.0, 3.0, len(index))
    low = close - rng.uniform(0.0, 3.0, len(index))
    return index, high, low, close


def test_session_boundaries_follow_the_chicago_clock() -> None:
    def at(text: str) -> pd.Timestamp:
        return pd.Timestamp(text, tz="America/Chicago")

    assert session_of(at("2026-01-05 10:29")) == "first"
    assert session_of(at("2026-01-05 10:30")) == "middle"
    assert session_of(at("2026-01-05 12:59")) == "middle"
    assert session_of(at("2026-01-05 13:00")) == "last"
    # The same instant expressed in UTC resolves to the same Chicago session.
    assert session_of(pd.Timestamp("2026-01-05 16:30", tz="UTC")) == "middle"
    with pytest.raises(ValueError, match="timezone-aware"):
        session_of(pd.Timestamp("2026-01-05 11:00"))


def test_empty_pattern_list_allows_nothing() -> None:
    assert _allowed([]) is False


def test_pattern_matches_only_when_every_listed_key_matches() -> None:
    assert _allowed([{"setup": "po3", "timeframe": "M3"}]) is True
    assert _allowed([{"setup": "po3", "timeframe": "M10"}]) is False
    assert _allowed([{"setup": "standard_deviation"}]) is False
    assert _allowed([{"setup": "po3", "direction": "short"}]) is False
    assert _allowed([{"direction": "short", "h1_trend": "with"}], direction=-1, h1_trend=-1.0)
    assert not _allowed([{"direction": "short", "h1_trend": "with"}], direction=-1, h1_trend=1.0)
    assert _allowed([{"h1_trend": "against"}], direction=1, h1_trend=-1.0)
    assert _allowed([{"session": "middle"}])
    assert not _allowed([{"session": "first"}])
    # A NaN H1 trend is not "with", so it counts as "against".
    assert _allowed([{"h1_trend": "against"}], h1_trend=float("nan"))


def test_stop_atr_band_is_half_open_with_null_upper_bound() -> None:
    assert _allowed([{"stop_atr": [0, 1]}], stop_distance=0.99, atr_m15=1.0)
    assert not _allowed([{"stop_atr": [0, 1]}], stop_distance=1.0, atr_m15=1.0)
    assert _allowed([{"stop_atr": [4, None]}], stop_distance=400.0, atr_m15=1.0)
    assert not _allowed([{"stop_atr": [4, None]}], stop_distance=3.9, atr_m15=1.0)


def test_nan_or_zero_atr_never_matches_a_stop_atr_pattern() -> None:
    assert not _allowed([{"stop_atr": [0, None]}], atr_m15=float("nan"))
    assert not _allowed([{"stop_atr": [0, None]}], atr_m15=0.0)
    # A pattern without stop_atr does not depend on ATR and still matches.
    assert _allowed([{"setup": "po3"}], atr_m15=float("nan"))


def test_unknown_keys_and_bad_values_raise() -> None:
    with pytest.raises(ValueError, match="unknown trade pattern keys"):
        _allowed([{"setup": "po3", "stop_points": [0, 1]}])
    with pytest.raises(ValueError):
        _allowed([{"session": "lunch"}])
    with pytest.raises(ValueError):
        _allowed([{"stop_atr": [2, 1]}])


def test_pattern_context_is_causal_under_future_truncation() -> None:
    index, high, low, close = _m1_series()
    cut = 3 * 24 * 60 - 37  # cut mid-hour and mid-M15 bar, on the last day
    full_trend, full_atr = pattern_context(index, high, low, close)
    short_trend, short_atr = pattern_context(index[:cut], high[:cut], low[:cut], close[:cut])

    np.testing.assert_array_equal(full_trend[:cut], short_trend)
    np.testing.assert_array_equal(full_atr[:cut], short_atr)


def test_pattern_context_ignores_a_higher_bar_until_its_close() -> None:
    index, high, low, close = _m1_series()
    trend, atr = pattern_context(index, high, low, close)
    # Perturb only the last hour of the series: every earlier bar must be unchanged.
    late = len(index) - 60
    bumped = close.copy()
    bumped[late:] += 500.0
    trend2, atr2 = pattern_context(index, high, low, bumped)
    np.testing.assert_array_equal(trend[:late], trend2[:late])
    np.testing.assert_array_equal(atr[:late], atr2[:late])
    assert not np.isnan(atr[-1])


@pytest.mark.parametrize(
    "bad",
    [["po3"], [{"direction": "up"}], [{"h1_trend": "sideways"}], [{"stop_atr": "ab"}]],
)
def test_malformed_pattern_definitions_are_rejected(bad: list[Any]) -> None:
    with pytest.raises(ValueError):
        validate_trade_patterns(bad)


def test_direction_must_be_long_or_short() -> None:
    with pytest.raises(ValueError, match="direction must be"):
        _allowed([{"setup": "po3"}], direction=0)
    with pytest.raises(ValueError, match="direction must be"):
        pattern_possible_before_stop(
            [{"setup": "po3"}],
            setup="po3",
            timeframe="M3",
            direction=0,
            time=pd.Timestamp("2026-01-05 11:00", tz="America/Chicago"),
            h1_trend=1.0,
        )


def test_missing_atr_never_matches_a_stop_atr_pattern() -> None:
    assert _allowed([{"stop_atr": [0, None]}], atr_m15=None) is False
