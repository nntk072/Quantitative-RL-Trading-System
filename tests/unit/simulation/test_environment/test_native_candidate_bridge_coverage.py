"""Coverage of simulation.environment.native_candidate_bridge with a stub qrl_native module.

The stub records what the bridge passes to the native binding and returns canned results. The
geometry helpers that read the session calendar, the ATR and candidate ages are replaced with fixed
values, so only the bridge's own logic is exercised.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from decisioning.trade_setup import TRADE_SETUP_CANDIDATES, TRADE_SETUP_CATEGORY_COUNT
from simulation.environment import candidate_geometry_observation as geometry
from simulation.environment import native_candidate_bridge as bridge


def _mask_with(index: int) -> list[float]:
    """Return a trade-setup mask with only ``index`` set."""
    mask = [0.0] * TRADE_SETUP_CATEGORY_COUNT
    mask[index] = 1.0
    return mask


def _fail(*args: Any) -> Any:
    """Stand in for an env read that must not happen."""
    raise AssertionError("this read must not happen")


class _Native:
    """Stands in for the qrl_native module and records what the bridge passes it."""

    def __init__(self, mask: list[float]) -> None:
        self.mask = mask
        self.books: list[tuple[list[int], list[float], list[float]]] = []
        self.mask_calls: list[tuple[list[float], list[int]]] = []
        self.distance_calls: list[tuple[Any, ...]] = []
        self.step_calls: list[tuple[Any, ...]] = []
        self.distance_result: list[float] | None = [1.0, 2.0]
        self.bound_results: list[list[float] | None] = []
        self.step_result: dict[str, Any] = {
            "candidate_ids": [1],
            "features": [[0.5, 1.5]],
            "mask": [True],
        }

    def NativeTickBook(self, ts: Any, bid: Any, ask: Any) -> tuple[str, int]:  # noqa: N802
        """Record a tick book and return a handle for it."""
        self.books.append((list(ts), list(bid), list(ask)))
        return ("book", len(self.books))

    def native_trade_setup_mask(self, raw: Any, ids: Any) -> list[float]:
        """Record the mask request and return the canned mask."""
        self.mask_calls.append((list(raw), list(ids)))
        return self.mask

    def native_geometry_distances(self, *args: Any) -> list[float] | None:
        """Record the distance request and return the canned bounds."""
        self.distance_calls.append(args)
        return self.distance_result

    def native_candidate_step(
        self, book: Any, names: Any, values: Any, ages: Any, inputs: Any, bounds: Any
    ) -> dict[str, Any]:
        """Record the step request, call the bounds callback twice and return the canned result."""
        self.step_calls.append((book, list(names), list(values), dict(ages), dict(inputs)))
        has_atr = inputs.get("atr") is not None
        self.bound_results = [bounds(1, 100.0), bounds(1, 101.0)] if has_atr else []
        return self.step_result


@pytest.fixture
def native(monkeypatch: pytest.MonkeyPatch) -> _Native:
    """Install a stub qrl_native whose mask flags candidate 1."""
    stub = _Native(_mask_with(1))
    monkeypatch.setitem(sys.modules, "qrl_native", stub)
    return stub


@pytest.fixture
def geometry_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the geometry helpers with fixed values."""
    monkeypatch.setattr(geometry, "_resolve_atr", lambda row: 2.0)
    monkeypatch.setattr(geometry, "_session_remaining", lambda env, index: (5, 60.0))
    monkeypatch.setattr(geometry, "_candidate_age_fraction", lambda env, row, cid, index: 0.25)


def _env(**overrides: Any) -> SimpleNamespace:
    """Build a fake trading environment with a decision row at step 2 of four bars."""
    feature_row = SimpleNamespace(index={"a": 0, "b": 1}, _values=[1.5, 2.5], decision_at_ms=1234)
    bar = SimpleNamespace(close=100.5, spread=2.0)
    strategy = SimpleNamespace(
        sl_candidates=lambda direction, row: [("swing", 99.0)],
        manipulation_filter="wick",
    )
    values: dict[str, Any] = {
        "step_idx": 2,
        "_n_bars": 4,
        "candidate_geometry_actions": True,
        "trade_setup_actions": True,
        "_trade_setup_candidate_ids": [1, 2],
        "cost_model": SimpleNamespace(
            point_size=0.01, spread_points=2.0, commission_per_lot=3.0, point_value=1.0
        ),
        "contract_size": 100.0,
        "tick_fill_slippage_points": 0.5,
        "limit_order_max_ttl_bars": 5,
        "limit_order_max_offset_atr": 1.5,
        "_minutes_per_step": 1.4,
        "tick_execution_required": True,
        "min_sl_points": 10.0,
        "min_sl_atr_mult": 0.5,
        "sl_buffer_pts": 2.0,
        "rr_ratio_range": (1.0, 3.0),
        "_target_timeframes": ["M15"],
        "_features_arr": np.arange(24, dtype=float).reshape(4, 6),
        "_trade_setup_feature_indices": [0, 2, 4],
        "_tickbook": None,
        "strategy": strategy,
        "_feature_row_at": lambda index: feature_row,
        "_bar_at": lambda index: bar,
        "_bar_time": lambda index: pd.Timestamp("2025-01-06 00:00"),
        "_max_tp_here": lambda: 50.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_tick_book_is_none_without_an_env_tickbook(native: _Native) -> None:
    """An environment without a tick book yields no native tick book."""
    assert bridge._tick_book(_env(_tickbook=None), native) is None


def test_tick_book_is_built_once_and_cached_on_the_env(native: _Native) -> None:
    """The first call converts the tick book and later calls reuse the cached handle."""
    env = _env(_tickbook=SimpleNamespace(_ts=[1, 2], _bid=[10.0, 11.0], _ask=[10.5, 11.5]))

    first = bridge._tick_book(env, native)
    second = bridge._tick_book(env, native)

    assert first is second
    assert native.books == [([1, 2], [10.0, 11.0], [10.5, 11.5])]
    assert env._native_tick_book is first


def test_existing_cached_tick_book_is_returned_without_rebuilding(native: _Native) -> None:
    """A tick book already cached on the env is returned as is."""
    sentinel = object()
    env = _env(_tickbook=SimpleNamespace(_ts=[1], _bid=[1.0], _ask=[1.0]))
    env._native_tick_book = sentinel

    assert bridge._tick_book(env, native) is sentinel
    assert native.books == []


def test_no_trade_mask_allows_only_the_first_category() -> None:
    """The fallback mask permits only the no-trade entry."""
    assert bridge._no_trade_mask() == _mask_with(0)


def test_trade_setup_mask_is_no_trade_when_setups_are_off_or_step_is_out_of_range(
    native: _Native,
) -> None:
    """Setups off, or a step outside the bars, gives the no-trade mask without calling native."""
    expected = np.zeros(TRADE_SETUP_CATEGORY_COUNT, dtype=np.float32)
    expected[0] = 1.0

    off = _env(trade_setup_actions=False)
    assert np.array_equal(bridge.native_trade_setup_mask(off, 1), expected)
    assert np.array_equal(bridge.native_trade_setup_mask(_env(), 4), expected)
    assert np.array_equal(bridge.native_trade_setup_mask(_env(), -1), expected)
    assert bridge.native_trade_setup_mask(off, 1).dtype == np.float32
    assert native.mask_calls == []


def test_trade_setup_mask_is_computed_natively_from_the_feature_row(native: _Native) -> None:
    """In range with setups on, the mask request carries the selected feature values and ids."""
    env = _env()

    mask = bridge.native_trade_setup_mask(env, 2)

    assert native.mask_calls == [([12.0, 14.0, 16.0], [1, 2])]
    assert mask.dtype == np.float32
    assert mask.tolist() == _mask_with(1)


def test_missing_wheel_raises_a_clear_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the wheel absent the flagged path raises ImportError naming the wheel."""
    monkeypatch.setitem(sys.modules, "qrl_native", None)

    with pytest.raises(ImportError, match="requires the qrl_native wheel"):
        bridge.native_trade_setup_mask(_env(), 2)


def test_strategy_reads_prefer_named_candidates_over_the_reference() -> None:
    """Named stop candidates are returned, and the fallback reference is not consulted."""
    feature_row = object()
    strategy = SimpleNamespace(
        sl_candidates=lambda direction, row: [("swing", 99)],
        sl_reference=lambda direction, row: 1.0,
        manipulation_filter="wick",
    )

    result = bridge._strategy_reads(_env(strategy=strategy), 1, feature_row)

    assert result == ([("swing", 99.0)], None, "wick")


def test_strategy_reads_fall_back_to_the_reference_when_no_candidates() -> None:
    """With no named candidates, a numeric reference is returned as a float and None stays None."""
    feature_row = object()
    numeric = SimpleNamespace(
        sl_candidates=lambda direction, row: [], sl_reference=lambda direction, row: 2
    )
    absent = SimpleNamespace(
        sl_candidates=lambda direction, row: [],
        sl_reference=lambda direction, row: None,
        manipulation_filter="wick",
    )

    assert bridge._strategy_reads(_env(strategy=numeric), -1, feature_row) == ([], 2.0, None)
    assert bridge._strategy_reads(_env(strategy=absent), -1, feature_row) == ([], None, "wick")


def test_strategy_without_a_reference_method_gives_no_reference() -> None:
    """A strategy with no sl_reference method yields a None reference and no filter."""
    strategy = SimpleNamespace(sl_candidates=lambda direction, row: [])

    assert bridge._strategy_reads(_env(strategy=strategy), 1, object()) == ([], None, None)


def test_geometry_off_skips_the_decision_row_and_the_tick_book(
    native: _Native, geometry_stubs: None
) -> None:
    """With candidate geometry off the bridge reads no row and passes the no-trade mask."""
    env = _env(candidate_geometry_actions=False, _feature_row_at=_fail, _bar_at=_fail)

    out = bridge.native_candidate_observation(env)

    book, names, values, ages, inputs = native.step_calls[0]
    assert book is None
    assert (names, values, ages) == ([], [], {})
    assert inputs["enabled"] is False
    assert inputs["in_range"] is True
    assert inputs["bar_close"] == 0.0
    assert inputs["session"] is None
    assert inputs["trade_setup_mask"] == _mask_with(0)
    assert native.mask_calls == []
    assert out["candidate_ids"].dtype == np.int64
    assert out["candidate_features"].dtype == np.float32
    assert out["candidate_features"].shape == (1, 2)
    assert out["candidate_mask"].dtype == np.bool_


def test_enabled_observation_passes_the_decision_row_and_native_inputs(
    native: _Native, geometry_stubs: None
) -> None:
    """With geometry on, the bridge passes the row, the clocks, the mask and the candidate ages."""
    env = _env(_tickbook=SimpleNamespace(_ts=[1], _bid=[10.0], _ask=[10.5]))

    out = bridge.native_candidate_observation(env)

    book, names, values, ages, inputs = native.step_calls[0]
    assert book == ("book", 1)
    assert names == ["a", "b"]
    assert values == [1.5, 2.5]
    assert ages == {1: 0.25}
    assert inputs["enabled"] is True
    assert inputs["in_range"] is True
    assert inputs["atr"] == 2.0
    assert inputs["session"] == (5, 60.0)
    assert inputs["bar_close"] == 100.5
    assert inputs["bar_spread_points"] == 2.0
    assert inputs["bar_time_ns"] == pd.Timestamp("2025-01-06 00:00").value
    assert inputs["setup_ids"] == [1, 2]
    assert inputs["tick_bar_minutes"] == 1
    assert inputs["trade_setup_mask"] == _mask_with(1)
    assert env._native_tick_book == ("book", 1)
    assert out["candidate_ids"].tolist() == [1]


def test_bounds_callback_builds_distances_once_per_direction(
    native: _Native, geometry_stubs: None
) -> None:
    """Repeated bounds for the same direction reuse one strategy read and carry the env limits."""
    strategy_calls: list[int] = []

    def candidates(direction: int, row: Any) -> list[tuple[str, float]]:
        strategy_calls.append(direction)
        return [("swing", 99.0)]

    strategy = SimpleNamespace(sl_candidates=candidates, manipulation_filter="wick")
    bridge.native_candidate_observation(_env(strategy=strategy))

    candidate = TRADE_SETUP_CANDIDATES[1]
    direction = int(candidate.direction)
    assert native.bound_results == [[1.0, 2.0], [1.0, 2.0]]
    assert strategy_calls == [direction]
    assert len(native.distance_calls) == 2
    (
        raw,
        reference,
        manipulation,
        names,
        values,
        decision_ms,
        idea,
        timeframe,
        call_dir,
        entry,
        atr,
        env_values,
    ) = native.distance_calls[0]
    assert raw == [("swing", 99.0)]
    assert reference is None
    assert manipulation == "wick"
    assert names == ["a", "b"]
    assert values == [1.5, 2.5]
    assert decision_ms == 1234
    assert idea == str(candidate.idea)
    assert timeframe == str(candidate.setup_timeframe)
    assert call_dir == direction
    assert entry == 100.0
    assert atr == 2.0
    assert env_values["max_tp_distance"] == 50.0
    assert env_values["buffer_pts"] == 2.0
    assert env_values["rr_bounds"] == (1.0, 3.0)
    assert env_values["htf"] == ["M15"]
    assert env_values["point_size"] == 0.01


def test_absent_bounds_are_reported_as_none(native: _Native, geometry_stubs: None) -> None:
    """A candidate with no recorded bounds yields None to the native step."""
    native.distance_result = None

    bridge.native_candidate_observation(_env(_tickbook=None))

    assert native.bound_results == [None, None]


def test_absent_session_clock_is_passed_as_none(
    native: _Native, geometry_stubs: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session clock that cannot be measured is passed to native as None."""
    monkeypatch.setattr(geometry, "_session_remaining", lambda env, index: None)

    bridge.native_candidate_observation(_env())

    assert native.step_calls[0][4]["session"] is None


def test_out_of_range_step_reads_no_row_and_no_tick_book(
    native: _Native, geometry_stubs: None
) -> None:
    """A step outside the bars passes no row, no tick book and the no-trade mask."""
    env = _env(
        step_idx=4,
        _feature_row_at=_fail,
        _bar_at=_fail,
        _tickbook=SimpleNamespace(_ts=[1], _bid=[1.0], _ask=[1.0]),
    )

    bridge.native_candidate_observation(env)

    book, names, _values, ages, inputs = native.step_calls[0]
    assert book is None
    assert names == []
    assert ages == {}
    assert inputs["in_range"] is False
    assert inputs["atr"] is None
    assert inputs["trade_setup_mask"] == _mask_with(0)
