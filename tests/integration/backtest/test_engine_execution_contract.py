"""End-to-end bounded checks for structural exits in the backtest engine."""

from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from market_data.loading.ticks import TickBook
from simulation.backtest import run_backtest
from simulation.backtest.quotes import _fill_quote_event, _sl_tp_fill_quote
from trading.execution.costs import CostModel
from trading.execution.quotes import (
    bar_stop_fill_quote,
    protective_level_fill_quote,
    quote_from_bar_price,
    raw_spread_to_price,
)


def _bars(index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": [100.0, 100.0, 101.0, 98.0, 98.0],
            "high": [101.0, 101.0, 102.0, 99.0, 99.0],
            "low": [99.0, 99.0, 97.0, 97.5, 97.5],
            "close": [100.0, 100.0, 100.0, 98.0, 98.0],
        },
        index=index,
    )


def test_protective_fill_quote_uses_price_unit_spread_and_adverse_slippage() -> None:
    model = CostModel(
        spread_points=0.6,
        point_size=0.01,
        slippage_points=5.0,
    )

    long_bid, long_ask = _sl_tp_fill_quote(1, 100.0, model)
    short_bid, short_ask = _sl_tp_fill_quote(-1, 100.0, model)

    assert (long_bid, long_ask) == (95.0, 95.6)
    assert (short_bid, short_ask) == (104.4, 105.0)


def test_backtest_rejects_schema_vector_policy_without_adapter() -> None:
    index = pd.date_range("2026-01-05 14:00", periods=5, freq="1min", tz="UTC")
    bars = _bars(index)
    features = pd.DataFrame(index=index)

    with pytest.raises(
        TypeError, match="schema-versioned action vectors require an explicit adapter"
    ):
        run_backtest(
            bars,
            features,
            lambda _obs: cast(int, np.asarray([0.0])),
            obs_window=1,
            cost_model=CostModel(spread_points=0.0, point_size=0.01),
            block_overnight=False,
        )


def test_trading_quote_contract_owns_protective_and_bar_stop_fills() -> None:
    model = CostModel(spread_points=0.6, point_size=0.01, slippage_points=5.0)

    assert protective_level_fill_quote(1, 100.0, model) == (95.0, 95.6)
    assert protective_level_fill_quote(-1, 100.0, model) == (104.4, 105.0)
    assert bar_stop_fill_quote(1, 100.0, 98.0, 80.0, model) == (93.0, 93.6)
    assert bar_stop_fill_quote(-1, 100.0, 102.0, 80.0, model) == (107.2, 107.8)


def test_bar_quote_contract_converts_raw_spread_and_uses_default_when_missing() -> None:
    model = CostModel(spread_points=0.6, point_size=0.01)

    assert raw_spread_to_price(80.0, model.point_size) == 0.8
    assert raw_spread_to_price(float("nan"), model.point_size) is None
    assert quote_from_bar_price(model, 100.0, 80.0) == (100.0, 100.8)
    assert quote_from_bar_price(model, 100.0, None) == (100.0, 100.6)


def test_bar_fallback_executes_at_next_bar_open_with_open_timestamp() -> None:
    fill_time = pd.Timestamp("2026-01-05T14:02:00Z")
    row = pd.Series({"open": 99.0, "high": 112.0, "low": 98.0, "close": 110.0, "spread": 80.0})
    model = CostModel(spread_points=0.6, point_size=0.01)

    quote, execution_time, source, metadata = _fill_quote_event(
        fill_time,
        row,
        model,
        tickbook=None,
    )

    assert quote == (99.0, 99.8)
    assert execution_time == fill_time
    assert source == "bar_open"
    assert metadata == {}


def test_structural_stop_executes_without_optional_max_loss_cap() -> None:
    index = pd.date_range("2026-01-05 14:00", periods=5, freq="1min", tz="UTC")
    bars = _bars(index)
    features = pd.DataFrame({"last_swing_low": [99.0] * len(index)}, index=index)
    actions = iter([1, 0, 0, 0])

    result = run_backtest(
        bars,
        features,
        lambda _obs: next(actions),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, point_size=0.01, commission_per_lot=2.0),
        use_structure_sl_tp=True,
        swing_buffer_pts=1.0,
        risk_frac=0.01,
        min_lot=0.01,
        max_lot=1.0,
        hold_on_zero=True,
        block_overnight=False,
    )

    stops = result["trades"].loc[result["trades"]["type"] == "stop_close"]
    assert len(stops) == 1
    assert stops.iloc[0]["reason"] == "structure_sl"
    opened = result["trades"].loc[result["trades"]["type"] == "open"].iloc[0]
    stop = stops.iloc[0]
    assert opened["decision_bar_time"] == index[1]
    assert opened["decision_time"] == index[2]
    assert opened["order_submission_time"] == index[2]
    assert opened["fill_time"] == index[2]
    assert opened["fill_quote_source"] == "bar_open"
    assert stop["position_id"] == opened["position_id"]
    assert stop["fill_id"] == f"{opened['position_id']}:f1"
    assert stop["position_complete"] is True
    assert stop["time_precision"] == "bar_interval"
    assert stop["event_time_start"] >= opened["fill_time"]
    assert stop["event_time_start"] <= stop["time"] < stop["event_time_end"]
    assert stop["position_net_pnl"] == result["account"].balance - 100_000.0


def test_backtest_resets_daily_loss_on_date_session_change_outside_ny() -> None:
    index = pd.date_range("2026-01-05 23:56", periods=5, freq="1min", tz="UTC")
    bars = _bars(index)
    bars["session_id"] = [0, 0, 0, 0, 1]
    bars["session"] = ["ny", "ny", "ny", "ny", "asia"]
    features = pd.DataFrame({"last_swing_low": [99.0] * len(index)}, index=index)
    actions = iter([1, 0, 0, 0])

    result = run_backtest(
        bars,
        features,
        lambda _obs: next(actions),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, point_size=0.01),
        use_structure_sl_tp=True,
        swing_buffer_pts=1.0,
        risk_frac=0.01,
        min_lot=0.01,
        max_lot=1.0,
        hold_on_zero=True,
        block_overnight=False,
    )

    assert result["account"].balance < result["account"].initial_balance
    assert result["account"].daily_loss == pytest.approx(0.0)


def test_delayed_tick_exit_records_the_actual_fill_timestamp() -> None:
    index = pd.date_range("2026-01-05 12:00", periods=5, freq="1min", tz="UTC")
    fill_time = index[2]
    actual_fill_time = fill_time + pd.Timedelta(seconds=20)
    ticks = [fill_time, fill_time + pd.Timedelta(seconds=10), actual_fill_time]
    tickbook = TickBook(
        np.asarray([ts.value for ts in ticks], dtype=np.int64),
        np.asarray([100.0, 98.5, 98.0]),
        np.asarray([100.5, 99.0, 98.5]),
    )
    features = pd.DataFrame({"last_swing_low": [99.0] * len(index)}, index=index)
    actions = iter([1, 0, 0, 0])

    result = run_backtest(
        _bars(index),
        features,
        lambda _obs: next(actions),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, point_size=0.01),
        tickbook=tickbook,
        fill_delay_ms=5_000,
        use_structure_sl_tp=True,
        swing_buffer_pts=0.0,
        risk_frac=0.01,
        min_lot=0.01,
        max_lot=1.0,
        hold_on_zero=True,
        block_overnight=False,
    )

    stop = result["trades"].loc[result["trades"]["type"] == "stop_close"].iloc[0]
    assert stop["time"] == actual_fill_time


def test_backtest_does_not_submit_entry_without_a_following_bar() -> None:
    index = pd.date_range("2026-01-05 14:00", periods=5, freq="1min", tz="UTC")
    actions = iter([0, 0, 0, 1])
    result = run_backtest(
        _bars(index),
        pd.DataFrame(index=index),
        lambda _obs: next(actions),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, point_size=0.01),
        hold_on_zero=True,
        block_overnight=False,
    )

    assert not result["trades"]["type"].isin({"open", "order_fill"}).any()


def test_backtest_gap_stop_fills_at_the_open_or_worse() -> None:
    index = pd.date_range("2026-01-05 14:00", periods=5, freq="1min", tz="UTC")
    bars = _bars(index)
    bars.loc[index[3], ["open", "high", "low", "close"]] = [97.0, 98.0, 96.0, 97.0]
    bars.loc[index[2], ["high", "low", "close"]] = [100.5, 99.5, 100.0]
    features = pd.DataFrame({"last_swing_low": [99.0] * len(index)}, index=index)
    actions = iter([1, 0, 0, 0])

    result = run_backtest(
        bars,
        features,
        lambda _obs: next(actions),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, point_size=0.01),
        use_structure_sl_tp=True,
        swing_buffer_pts=0.0,
        min_lot=0.01,
        max_lot=1.0,
        hold_on_zero=True,
        block_overnight=False,
    )

    stop = result["trades"].loc[result["trades"]["type"] == "stop_close"].iloc[0]
    assert stop["price"] <= 97.0


def test_session_close_uses_last_ny_bar_close_not_after_hours_quote() -> None:
    index = pd.date_range("2026-01-05 14:00", periods=5, freq="1min", tz="UTC")
    bars = _bars(index)
    bars.loc[index[2], ["open", "high", "low", "close"]] = [100.0, 102.0, 99.0, 101.0]
    bars.loc[index[3], ["open", "high", "low", "close"]] = [102.0, 103.0, 101.0, 102.0]
    bars.loc[index[4], ["open", "high", "low", "close"]] = [120.0, 121.0, 119.0, 120.0]
    bars["session"] = ["ny", "ny", "ny", "ny", "asian"]
    actions = iter([1, 0, 0, 0])

    result = run_backtest(
        bars,
        pd.DataFrame(index=index),
        lambda _obs: next(actions),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, point_size=0.01),
        hold_on_zero=True,
        block_overnight=True,
    )

    close = result["trades"].loc[result["trades"]["type"] == "eod_close"].iloc[0]
    assert close["price"] == 102.0
    assert close["fill_quote_source"] == "permitted_session_bar_close"
    assert close["time"] == index[3] + pd.Timedelta(minutes=1)
    assert result["equity"].loc[close["time"]] == result["account"].equity


def test_backtest_rejects_entry_filling_on_final_ny_bar() -> None:
    index = pd.date_range("2026-01-05 14:00", periods=5, freq="1min", tz="UTC")
    bars = _bars(index)
    bars["session"] = ["ny", "ny", "ny", "asian", "asian"]
    actions = iter([1, 0, 0])

    result = run_backtest(
        bars,
        pd.DataFrame(index=index),
        lambda _obs: next(actions),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, point_size=0.01),
        hold_on_zero=True,
        block_overnight=True,
    )

    assert result["trades"].empty


def test_terminal_liquidation_updates_equity_at_bar_close_time() -> None:
    index = pd.date_range("2026-01-05 14:00", periods=5, freq="1min", tz="UTC")
    actions = iter([1, 1, 1])

    result = run_backtest(
        _bars(index),
        pd.DataFrame(index=index),
        lambda _obs: next(actions),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, point_size=0.01),
        hold_on_zero=True,
        block_overnight=False,
    )

    terminal = result["trades"].loc[result["trades"]["type"] == "eod_close"].iloc[-1]
    expected_close = index[-1] + pd.Timedelta(minutes=1)
    assert terminal["fill_time"] == expected_close
    assert result["equity"].index[-1] == expected_close
    assert result["equity"].iloc[-1] == result["account"].equity
    assert result["equity_valuation_times"].is_monotonic_increasing


def test_session_close_trace_uses_the_close_bar_state() -> None:
    index = pd.date_range("2026-01-05 14:30", periods=6, freq="1min", tz="UTC")
    prices = [100.0, 100.0, 101.0, 100.0, 100.0, 100.0]
    bars = pd.DataFrame(
        {
            "open": prices,
            "high": [price + 0.2 for price in prices],
            "low": [price - 0.2 for price in prices],
            "close": prices,
            "session": ["london", "ny", "ny", "ny", "closed", "closed"],
            "session_id": [1, 2, 2, 2, 3, 3],
        },
        index=index,
    )
    actions = iter([1, 0])

    result = run_backtest(
        bars,
        pd.DataFrame(index=index),
        lambda _obs: next(actions),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, point_size=0.01),
        hold_on_zero=True,
        block_overnight=True,
    )

    close = result["trades"].loc[result["trades"]["type"] == "eod_close"].iloc[-1]
    trace = result["account_state_trace"].set_index("backtest_bar_index").loc[int(close["bar"])]
    assert close["fill_time"] == index[3] + pd.Timedelta(minutes=1)
    assert pd.Timestamp(trace["valuation_time"]) == close["fill_time"]
    assert trace["state_phase"] == "post_action_valuation"


def test_terminal_market_close_uses_configured_slippage_by_default() -> None:
    index = pd.date_range("2026-01-05 14:00", periods=5, freq="1min", tz="UTC")
    actions = iter([1, 1, 1])

    result = run_backtest(
        _bars(index),
        pd.DataFrame(index=index),
        lambda _obs: next(actions),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, point_size=0.01, slippage_points=5.0),
        hold_on_zero=True,
        block_overnight=False,
    )

    terminal = result["trades"].loc[result["trades"]["type"] == "eod_close"].iloc[-1]
    assert terminal["fill_quote_source"] == "terminal_bar_close"
    assert terminal["price"] == pytest.approx(93.0)

    replay_actions = iter([1, 1, 1])
    replay = run_backtest(
        _bars(index),
        pd.DataFrame(index=index),
        lambda _obs: next(replay_actions),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, point_size=0.01, slippage_points=5.0),
        tick_fill_slippage_points=0.0,
        hold_on_zero=True,
        block_overnight=False,
    )
    replay_terminal = replay["trades"].loc[replay["trades"]["type"] == "eod_close"].iloc[-1]
    assert replay_terminal["price"] == pytest.approx(98.0)


def test_randomized_tick_fills_are_seeded_and_record_order_and_fill_times() -> None:
    index = pd.date_range("2026-01-05 14:00", periods=5, freq="1min", tz="UTC")
    tick_times = pd.DatetimeIndex(
        [
            index[2] + pd.Timedelta(milliseconds=50),
            index[4] + pd.Timedelta(minutes=1, milliseconds=50),
        ]
    )
    tickbook = TickBook(
        tick_times.to_numpy(dtype="datetime64[ns]").astype(np.int64),
        np.asarray([100.0, 100.1, 100.2, 100.3]),
        np.asarray([100.5, 100.6, 100.7, 100.8]),
    )

    def run(seed: int) -> dict[str, Any]:
        actions = iter([1, 0, 0, 0])
        result = run_backtest(
            _bars(index),
            pd.DataFrame(index=index),
            lambda _obs: next(actions),
            obs_window=1,
            cost_model=CostModel(spread_points=0.0, point_size=0.01),
            tickbook=tickbook,
            randomized_fill_latency_ms=30.0,
            execution_seed=seed,
            hold_on_zero=True,
            block_overnight=False,
        )
        return result

    first_result = run(19)
    repeated_result = run(19)
    first = cast(pd.DataFrame, first_result["trades"])
    repeated = cast(pd.DataFrame, repeated_result["trades"])
    assert first.loc[first["type"] != "order_submit", "type"].tolist() == [
        "order_fill",
        "open",
        "eod_close",
    ]
    pd.testing.assert_frame_equal(first, repeated)
    pd.testing.assert_series_equal(first_result["equity"], repeated_result["equity"])
    pd.testing.assert_series_equal(
        first_result["total_economic_value_curve"],
        repeated_result["total_economic_value_curve"],
    )
    assert first_result["breaches"] == repeated_result["breaches"]
    assert first_result["breach_events"] == repeated_result["breach_events"]
    for field in ("balance", "equity", "daily_loss", "max_drawdown", "open_pnl"):
        assert getattr(first_result["account"], field) == getattr(repeated_result["account"], field)
    fills = first.loc[first["type"] != "order_submit"]
    # The final terminal close uses the last tick of the final minute, else the bar close.
    assert fills.iloc[:-1]["fill_quote_source"].eq("tick").all()
    assert fills.iloc[-1]["fill_quote_source"] in {"tick", "terminal_bar_close"}
    # The per-fill latency checks below cover the tick fills, not the terminal bar close.
    fills = fills.iloc[:-1]
    assert fills["execution_latency_ns"].between(0, 29_999_999).all()
    assert fills["order_submission_time"].equals(fills["execution_order_time"])
    assert (fills["execution_arrival_time"] >= fills["execution_order_time"]).all()
    assert (fills["actual_tick_time"] >= fills["execution_arrival_time"]).all()
    assert fills["actual_tick_time"].equals(fills["fill_time"])


# The cap must cover the entry spread (0.3 to 0.5 here), or the entry is refused.
@pytest.mark.parametrize("tick_slippage", [0.0, 1.0])
def test_zero_latency_required_tick_fills_use_observed_ask_and_bid(
    tick_slippage: float,
) -> None:
    index = pd.date_range("2026-01-05 14:00", periods=5, freq="1min", tz="UTC")
    tick_times = pd.DatetimeIndex([*index[2:], index[-1] + pd.Timedelta(minutes=1)])
    tickbook = TickBook(
        tick_times.to_numpy(dtype="datetime64[ns]").astype(np.int64),
        np.full(len(tick_times), 99.9),
        np.full(len(tick_times), 100.2),
    )
    actions = iter([1, 0, 0, 0])

    result = run_backtest(
        _bars(index),
        pd.DataFrame(index=index),
        lambda _obs: next(actions),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, point_size=0.01),
        tickbook=tickbook,
        tick_execution_required=True,
        randomized_fill_latency_ms=0.0,
        tick_fill_slippage_points=tick_slippage,
        hold_on_zero=True,
        block_overnight=False,
    )

    trades = cast(pd.DataFrame, result["trades"])
    opened = trades.loc[trades["type"] == "open"].iloc[0]
    closed = trades.loc[trades["type"] == "eod_close"].iloc[-1]
    assert opened["fill_quote_source"] == "tick"
    # Tick-based: the entry bid (99.9) is below the bar open, and the closing bid is above the
    # last bar close (98.0), so neither fill has an adverse move and neither pays slippage.
    assert opened["price"] == pytest.approx(100.2)  # Long buys at ask.
    assert closed["fill_quote_source"] == "tick"
    assert closed["price"] == pytest.approx(99.9)  # Long sells at bid.
    assert trades.loc[trades["type"] != "order_submit", "actual_tick_time"].notna().all()


# The cap must cover the entry spread (0.3 to 0.5 here), or the entry is refused.
@pytest.mark.parametrize("tick_slippage", [0.0, 1.0])
def test_zero_latency_required_protective_exit_uses_crossing_tick_bid(
    tick_slippage: float,
) -> None:
    index = pd.date_range("2026-01-05 14:00", periods=5, freq="1min", tz="UTC")
    tick_times = pd.DatetimeIndex(
        [index[2], index[2] + pd.Timedelta(seconds=5), index[-1] + pd.Timedelta(minutes=1)]
    )
    tickbook = TickBook(
        tick_times.to_numpy(dtype="datetime64[ns]").astype(np.int64),
        np.asarray([100.0, 98.8, 98.7]),
        np.asarray([100.5, 99.2, 99.1]),
    )
    features = pd.DataFrame({"last_swing_low": [99.0] * len(index)}, index=index)
    actions = iter([1, 0, 0, 0])

    result = run_backtest(
        _bars(index),
        features,
        lambda _obs: next(actions),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, point_size=0.01),
        tickbook=tickbook,
        tick_execution_required=True,
        randomized_fill_latency_ms=0.0,
        tick_fill_slippage_points=tick_slippage,
        use_structure_sl_tp=True,
        swing_buffer_pts=0.0,
        min_lot=0.01,
        max_lot=1.0,
        hold_on_zero=True,
        block_overnight=False,
    )

    trades = cast(pd.DataFrame, result["trades"])
    opened = trades.loc[trades["type"] == "open"].iloc[0]
    stopped = trades.loc[trades["type"] == "stop_close"].iloc[0]
    assert opened["price"] == pytest.approx(
        100.5
    )  # Long buys at ask; bid 100.0 is not below the open.
    # Stop 99.0, first crossing bid 98.8: the 0.2-point move past the level, capped.
    assert stopped["price"] == pytest.approx(
        98.8 - min(tick_slippage, 0.2)
    )  # Long stop sells at bid.
    assert stopped["fill_time"] == tick_times[1]
    assert stopped["fill_quote_source"] == "tick"
    assert stopped["actual_tick_time"] == tick_times[1]


def test_randomized_backtest_needs_no_tick_quote_when_no_order_is_placed() -> None:
    index = pd.date_range("2026-01-05 14:00", periods=5, freq="1min", tz="UTC")
    tickbook = TickBook(
        np.asarray([], dtype=np.int64),
        np.asarray([], dtype=np.float64),
        np.asarray([], dtype=np.float64),
    )
    actions = iter([0, 0, 0, 0])

    result = run_backtest(
        _bars(index),
        pd.DataFrame(index=index),
        lambda _obs: next(actions),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, point_size=0.01),
        tickbook=tickbook,
        randomized_fill_latency_ms=30.0,
        hold_on_zero=True,
        block_overnight=False,
    )

    assert result["trades"].empty


@pytest.mark.parametrize("latency_ms", [0.0, 30.0])
def test_tick_only_backtest_fills_ohlc_stop_at_level_without_crossing_tick(
    latency_ms: float,
) -> None:
    index = pd.date_range("2026-01-05 14:00", periods=5, freq="1min", tz="UTC")
    tick_times = [
        index[2] + pd.Timedelta(milliseconds=50),
        index[-1] + pd.Timedelta(seconds=1),
        index[-1] + pd.Timedelta(minutes=1, seconds=1),
    ]
    tickbook = TickBook(
        np.asarray([tick.value for tick in tick_times], dtype=np.int64),
        np.asarray([100.0, 100.0, 100.0]),
        np.asarray([100.5, 100.5, 100.5]),
    )
    actions = iter([1, 0, 0, 0])
    features = pd.DataFrame({"last_swing_low": [99.0] * len(index)}, index=index)

    result = run_backtest(
        _bars(index),
        features,
        lambda _obs: next(actions),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, point_size=0.01),
        tickbook=tickbook,
        tick_execution_required=True,
        randomized_fill_latency_ms=latency_ms,
        use_structure_sl_tp=True,
        swing_buffer_pts=0.0,
        min_lot=0.01,
        max_lot=1.0,
        hold_on_zero=True,
        block_overnight=False,
    )

    stops = result["trades"][result["trades"]["type"].eq("stop_close")]
    # OHLC confirms the 99.0 stop, so the nearest executable tick is the fill,
    # even when its bid is better than the stop level.
    assert len(stops) == 1
    assert stops["price"].iloc[0] == pytest.approx(100.0)
    assert stops["actual_tick_time"].iloc[0] == tick_times[1]


def test_randomized_backtest_rejects_order_without_tick_after_arrival() -> None:
    index = pd.date_range("2026-01-05 14:00", periods=5, freq="1min", tz="UTC")
    tickbook = TickBook(
        np.asarray([index[2].value - 1], dtype=np.int64),
        np.asarray([100.0]),
        np.asarray([100.5]),
    )
    actions = iter([1, 0, 0, 0])

    result = run_backtest(
        _bars(index),
        pd.DataFrame(index=index),
        lambda _obs: next(actions),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, point_size=0.01),
        tickbook=tickbook,
        randomized_fill_latency_ms=30.0,
        max_tick_quote_wait_ms=1,
        hold_on_zero=True,
        block_overnight=False,
    )

    rejects = result["trades"][result["trades"]["type"].eq("reject")]
    assert rejects["reason"].eq("no_executable_tick_within_wait").any()
    assert not result["trades"]["type"].eq("open").any()


@pytest.mark.parametrize("tick_slippage", [-0.1, float("nan"), float("inf")])
def test_backtest_rejects_invalid_tick_fill_slippage(tick_slippage: float) -> None:
    index = pd.date_range("2026-01-05 14:00", periods=5, freq="1min", tz="UTC")
    with pytest.raises(ValueError, match="tick_fill_slippage_points"):
        run_backtest(
            _bars(index),
            pd.DataFrame(index=index),
            lambda _obs: 0,
            obs_window=1,
            tick_fill_slippage_points=tick_slippage,
        )


def test_tick_only_backtest_fills_ohlc_target_at_nearest_tick_without_crossing_tick() -> None:
    index = pd.date_range("2026-01-05 14:00", periods=5, freq="1min", tz="UTC")
    bars = _bars(index)
    # Keep the stop untouched, then touch the 102.0 target on bar 3 with no crossing tick.
    bars.loc[index[2:], "low"] = 99.5
    bars.loc[index[3], "high"] = 102.5
    tick_times = [
        index[2] + pd.Timedelta(milliseconds=50),
        index[-1] + pd.Timedelta(seconds=1),
        index[-1] + pd.Timedelta(minutes=1, seconds=1),
    ]
    tickbook = TickBook(
        np.asarray([tick.value for tick in tick_times], dtype=np.int64),
        np.asarray([100.0, 100.0, 100.0]),
        np.asarray([100.5, 100.5, 100.5]),
    )
    actions = iter([1, 0, 0, 0])
    features = pd.DataFrame({"last_swing_low": [99.0] * len(index)}, index=index)

    result = run_backtest(
        bars,
        features,
        lambda _obs: next(actions),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, point_size=0.01),
        tickbook=tickbook,
        tick_execution_required=True,
        randomized_fill_latency_ms=0.0,
        use_structure_sl_tp=True,
        swing_buffer_pts=0.0,
        min_lot=0.01,
        max_lot=1.0,
        hold_on_zero=True,
        block_overnight=False,
        rr_ratio=1.0,
    )

    targets = result["trades"][result["trades"]["type"].eq("tp_close")]
    assert len(targets) == 1
    # The target was touched by the bar, and the nearest tick (bid 100.0) is worse
    # than the 102.0 target, so the fill is that tick.
    assert targets["price"].iloc[0] == pytest.approx(100.0)


def _terminal_close_run(last_tick_offset: pd.Timedelta | None) -> pd.DataFrame:
    index = pd.date_range("2026-01-05 14:00", periods=5, freq="1min", tz="UTC")
    tick_times = [index[2] + pd.Timedelta(milliseconds=50)]
    bids = [100.0]
    if last_tick_offset is not None:
        tick_times.append(index[-1] + last_tick_offset)
        bids.append(100.3)
    tickbook = TickBook(
        np.asarray([tick.value for tick in tick_times], dtype=np.int64),
        np.asarray(bids),
        np.asarray([b + 0.5 for b in bids]),
    )
    actions = iter([1, 0, 0, 0])
    result = run_backtest(
        _bars(index),
        pd.DataFrame(index=index),
        lambda _obs: next(actions),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, point_size=0.01),
        tickbook=tickbook,
        tick_execution_required=True,
        hold_on_zero=True,
        block_overnight=False,
    )
    return cast(pd.DataFrame, result["trades"])


def test_terminal_close_uses_last_tick_within_final_minute() -> None:
    trades = _terminal_close_run(pd.Timedelta(seconds=30))

    closes = trades[trades["type"].eq("eod_close")]
    assert len(closes) == 1
    assert closes["price"].iloc[0] == pytest.approx(100.3)


def test_terminal_close_falls_back_to_bar_close_without_tick_in_final_minute() -> None:
    trades = _terminal_close_run(None)

    closes = trades[trades["type"].eq("eod_close")]
    assert len(closes) == 1
