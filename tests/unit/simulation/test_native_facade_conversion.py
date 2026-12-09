"""Converter round trip and fail-closed refusals (T1 of the facade plan)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

from simulation.environment.native_facade import bars_to_native, features_to_native
from tests.unit.native_environment import env_differential_cases as cases

TICK = 0.25


def _frame_from_case(case: dict[Any, Any]) -> pd.DataFrame:
    rows = []
    for bar in case["bars"]:
        rows.append(
            {
                "time_ns": bar["time_ns"],
                "close_time_ns": bar["close_time_ns"],
                "open": bar["open"] * TICK,
                "high": bar["high"] * TICK,
                "low": bar["low"] * TICK,
                "close": bar["close"] * TICK,
                "spread_ticks": bar["spread_ticks"],
            }
        )
    return pd.DataFrame(rows)


def test_round_trip_reproduces_the_reference_bars_exactly() -> None:
    case = cases._walk_case("facade_roundtrip", cases._spec(), 11, 600, None, 1)
    converted = bars_to_native(_frame_from_case(case), TICK)
    for got, want in zip(converted, case["bars"], strict=True):
        for key in ("time_ns", "close_time_ns", "open", "high", "low", "close", "spread_ticks"):
            assert got[key] == want[key], key


def test_off_grid_price_is_refused() -> None:
    frame = pd.DataFrame(
        [
            {
                "time_ns": 1,
                "close_time_ns": 2,
                "open": 1.1,
                "high": 1.1,
                "low": 1.1,
                "close": 1.1,
                "spread_ticks": 2,
            }
        ]
    )
    with pytest.raises(ValueError, match="not on the tick grid"):
        bars_to_native(frame, TICK)


def test_missing_spread_is_refused() -> None:
    frame = pd.DataFrame(
        [
            {
                "time_ns": 1,
                "close_time_ns": 2,
                "open": 1.0,
                "high": 1.0,
                "low": 1.0,
                "close": 1.0,
                "spread_ticks": np.nan,
            }
        ]
    )
    with pytest.raises(ValueError, match="missing spread_ticks"):
        bars_to_native(frame, TICK)


def test_non_monotone_time_is_refused() -> None:
    frame = pd.DataFrame(
        [
            {
                "time_ns": 2,
                "close_time_ns": 3,
                "open": 1.0,
                "high": 1.0,
                "low": 1.0,
                "close": 1.0,
                "spread_ticks": 2,
            },
            {
                "time_ns": 1,
                "close_time_ns": 2,
                "open": 1.0,
                "high": 1.0,
                "low": 1.0,
                "close": 1.0,
                "spread_ticks": 2,
            },
        ]
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        bars_to_native(frame, TICK)


def test_feature_width_mismatch_and_non_finite_values_are_refused() -> None:
    with pytest.raises(ValueError, match="columns"):
        features_to_native(pd.DataFrame([[0.0, 1.0, 2.0]]), width=2)
    with pytest.raises(ValueError, match="non-finite"):
        features_to_native(pd.DataFrame([[0.0, math.nan]]), width=2)


def test_features_round_trip_exactly() -> None:
    case = cases._walk_case("facade_features", cases._spec(), 11, 50, None, 1)
    frame = pd.DataFrame(case["features"])
    assert features_to_native(frame, width=len(case["features"][0])) == [
        list(map(float, row)) for row in case["features"]
    ]
