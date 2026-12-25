from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from simulation.environment.market_access import MarketAccessMixin
from simulation.environment.market_view import BarView, FeatureRow


class _Access(MarketAccessMixin):
    bars: pd.DataFrame
    _bundle_arrays: dict[str, NDArray[Any]] | None = None
    _source_clock_model = "native"


def test_bar_view_matches_series_lookup_and_optional_spread_contract() -> None:
    bar = BarView(open=1.0, high=3.0, low=0.5, close=2.0, spread=0.25)

    assert {name: bar[name] for name in bar.index} == {
        "open": 1.0,
        "high": 3.0,
        "low": 0.5,
        "close": 2.0,
        "spread": 0.25,
    }
    assert bar.get("unknown", -1.0) == -1.0
    with pytest.raises(KeyError, match="unknown"):
        _ = bar["unknown"]
    assert "spread" not in BarView(open=1.0, high=2.0, low=0.0, close=1.0).index


def test_feature_row_supports_lookup_membership_iteration_and_defaults() -> None:
    row = FeatureRow(np.asarray([0.25, 0.75]), {"signal": 0, "strength": 1}, decision_at_ms=12)

    assert row["signal"] == pytest.approx(0.25)
    assert row.get("strength") == pytest.approx(0.75)
    assert row.get("missing", -1.0) == -1.0
    assert "signal" in row
    assert "missing" not in row
    assert list(row) == ["signal", "strength"]
    assert row.index == {"signal": 0, "strength": 1}
    assert row.decision_at_ms == 12


def test_frame_market_view_preserves_source_ohlc_ticks() -> None:
    access = _Access()
    access.bars = pd.DataFrame(
        {
            "open": [20000.25],
            "high": [20000.5],
            "low": [20000.0],
            "close": [20000.25],
            "open_ticks": np.array([80001], dtype=np.int64),
            "high_ticks": np.array([80002], dtype=np.int64),
            "low_ticks": np.array([80000], dtype=np.int64),
            "close_ticks": np.array([80001], dtype=np.int64),
        }
    )
    access._sync_bar_arrays()

    bar = access._bar_at(0)
    assert (bar.open_ticks, bar.high_ticks, bar.low_ticks, bar.close_ticks) == (
        80001,
        80002,
        80000,
        80001,
    )
    assert bar.open == 20000.25


def test_frame_market_view_rejects_partial_or_noninteger_tick_metadata() -> None:
    access = _Access()
    access.bars = pd.DataFrame(
        {"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "open_ticks": [4]}
    )
    with pytest.raises(ValueError, match="all four"):
        access._sync_bar_arrays()


def test_bundle_market_view_preserves_exact_ohlc_ticks() -> None:
    access = _Access()
    access._bundle_arrays = {
        "bar_ohlc": np.asarray([[20000.25, 20000.5, 20000.0, 20000.25]], dtype=np.float64),
        "bar_spread": np.asarray([0.25], dtype=np.float64),
        "bar_ohlc_ticks": np.asarray([[80001, 80002, 80000, 80001]], dtype=np.int64),
    }
    access._sync_bar_arrays()

    bar = access._bar_at(0)
    assert (bar.open_ticks, bar.high_ticks, bar.low_ticks, bar.close_ticks) == (
        80001,
        80002,
        80000,
        80001,
    )


@pytest.mark.parametrize(
    "tick_values",
    [
        np.asarray([[80001, 80002, 80000]], dtype=np.int64),
        np.full((1, 4), 2**63, dtype=np.uint64),
        np.asarray([[80001, 80002, 80000, 80001]], dtype=np.float64),
    ],
)
def test_bundle_market_view_rejects_invalid_tick_arrays(tick_values: NDArray[Any]) -> None:
    access = _Access()
    access._bundle_arrays = {
        "bar_ohlc": np.asarray([[20000.25, 20000.5, 20000.0, 20000.25]], dtype=np.float64),
        "bar_spread": np.asarray([0.25], dtype=np.float64),
        "bar_ohlc_ticks": tick_values,
    }
    with pytest.raises(ValueError):
        access._sync_bar_arrays()


def test_frame_market_view_rejects_unsigned_tick_overflow() -> None:
    access = _Access()
    access.bars = pd.DataFrame(
        {
            "open_ticks": np.array([2**63], dtype=np.uint64),
            "high_ticks": np.array([2**63], dtype=np.uint64),
            "low_ticks": np.array([2**63], dtype=np.uint64),
            "close_ticks": np.array([2**63], dtype=np.uint64),
            "open": [1.0],
            "high": [1.0],
            "low": [1.0],
            "close": [1.0],
        }
    )
    with pytest.raises(ValueError, match="fit in int64"):
        access._sync_bar_arrays()
