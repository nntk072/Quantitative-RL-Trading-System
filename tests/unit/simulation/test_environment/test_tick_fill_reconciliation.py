"""Bounded deterministic real TickBook/Broker/TradingEnv fill reconciliation."""

from types import MethodType, SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from market_data.loading.ticks import TickBook, TickExecutionUnavailable
from simulation.environment.env import TradingEnv
from simulation.environment.market_view import BarView
from trading.account.account_state import AccountState
from trading.execution import undo_adverse_quote_level_slippage
from trading.execution.broker import Broker
from trading.execution.costs import CostModel


@pytest.mark.parametrize(
    ("slippage", "direction", "opening", "expected"),
    [
        (5.0, 1, True, (99.0, 106.0)),
        (5.0, -1, True, (94.0, 101.0)),
        (5.0, 1, False, (94.0, 101.0)),
        (5.0, -1, False, (99.0, 106.0)),
        (10.0, 1, True, (99.0, 111.0)),
        (10.0, -1, True, (89.0, 101.0)),
        (10.0, 1, False, (89.0, 101.0)),
        (10.0, -1, False, (99.0, 111.0)),
    ],
)
def test_adverse_tick_slippage_changes_only_executed_side(
    slippage: float, direction: int, opening: bool, expected: tuple[float, float]
) -> None:
    env = TradingEnv.__new__(TradingEnv)
    env.tick_fill_slippage_points = slippage
    assert env._adverse_tick_fill_quote((99.0, 101.0), direction, opening=opening) == expected


@pytest.mark.parametrize(("direction", "opening"), [(1, False), (-1, False), (1, True), (-1, True)])
def test_quote_level_slippage_provenance_can_recover_reference_quote(
    direction: int, opening: bool
) -> None:
    quote = (99.0, 101.0)
    slippage = 2.5
    shift = slippage if (direction == -1 if opening else direction == 1) else -slippage
    adjusted = (quote[0] - shift, quote[1] - shift)
    assert undo_adverse_quote_level_slippage(
        adjusted, direction, slippage, opening=opening
    ) == pytest.approx(quote)


@pytest.mark.parametrize("slippage", [-0.1, float("nan"), float("inf")])
def test_environment_rejects_invalid_tick_fill_slippage(slippage: float) -> None:
    env = TradingEnv.__new__(TradingEnv)
    with pytest.raises(ValueError, match="tick_fill_slippage_points"):
        env._initialize_execution_controls(None, False, 0, 0.0, 60_000, slippage)


@pytest.mark.parametrize(("direction", "slippage"), [(1, 5.0), (-1, 5.0), (1, 10.0), (-1, 10.0)])
def test_tick_fill_slippage_worsens_entry_and_exit_exactly_once(
    direction: int, slippage: float
) -> None:
    env = TradingEnv.__new__(TradingEnv)
    env.asset_class = "cfd"
    env.tick_fill_slippage_points = slippage
    env.account = AccountState(initial_balance=100_000.0)
    env.broker = Broker(cost_model=CostModel(spread_points=0.0, commission_per_lot=0.0))
    position = env._open_at_quote((100.0, 100.0), 1.0, direction, tick_fill=True)
    assert position is not None
    assert position.entry_price == pytest.approx(100.0 + slippage * direction)
    _, exit_price = env._close_at_quote(position, (100.0, 100.0), tick_fill=True)
    assert exit_price == pytest.approx(100.0 - slippage * direction)
    provenance = env._pending_fill_cost_provenance
    assert provenance is not None
    assert provenance["fill_cost_provenance_schema_version"] == "fill_cost_provenance.v1"
    assert provenance["pre_execution_quote_bid"] == pytest.approx(100.0)
    assert provenance["pre_execution_quote_ask"] == pytest.approx(100.0)
    assert provenance["slippage_points_applied_here"] == pytest.approx(slippage)
    assert provenance["slippage_applied_here"] is True


def test_tick_quote_sides_match_buy_ask_and_sell_bid_for_entries_and_exits() -> None:
    quote = (99.0, 101.0)
    broker = Broker(cost_model=CostModel(spread_points=0.0, commission_per_lot=0.0))

    long_account = AccountState(initial_balance=100_000.0)
    long_position = broker.open_position(long_account, quote, 1.0, 1)
    assert long_position is not None
    assert long_position.entry_price == pytest.approx(101.0)  # Buy at ask.
    _, long_exit = broker.close_position(long_account, long_position, quote)
    assert long_exit == pytest.approx(99.0)  # Sell at bid.

    short_account = AccountState(initial_balance=100_000.0)
    short_position = broker.open_position(short_account, quote, 1.0, -1)
    assert short_position is not None
    assert short_position.entry_price == pytest.approx(99.0)  # Sell at bid.
    _, short_exit = broker.close_position(short_account, short_position, quote)
    assert short_exit == pytest.approx(101.0)  # Buy at ask.


def test_tick_exit_ignores_crossings_before_position_entry_time() -> None:
    start = pd.Timestamp("2026-01-12T12:00:00Z")
    trigger = start + pd.Timedelta(seconds=10)
    entry_time = start + pd.Timedelta(seconds=30)
    book = TickBook(
        np.array([trigger.value], dtype=np.int64),
        np.array([94.0]),
        np.array([94.5]),
    )

    event = book.delayed_exit_event(
        start,
        direction=1,
        sl=95.0,
        tp=None,
        delay=pd.Timedelta(0),
        earliest_time=entry_time,
    )

    assert event is None


@pytest.mark.parametrize("direction", [1, -1])
def test_tick_tp_partial_then_stop_reconciles_commissions_and_reward(direction: int) -> None:
    start = pd.Timestamp("2026-01-12T12:00:00Z")
    ticks = [start + pd.Timedelta(seconds=i) for i in (5, 20)]
    bids = (106.0, 94.0) if direction == 1 else (93.5, 105.5)
    asks = (106.5, 94.5) if direction == 1 else (94.0, 106.0)
    book = TickBook(
        np.array([t.value for t in ticks], dtype=np.int64),
        np.asarray(bids),
        np.asarray(asks),
    )
    account = AccountState(initial_balance=100_000.0)
    broker = Broker(cost_model=CostModel(commission_per_lot=2.0))
    position = broker.open_position(account, (100.0, 100.0), 1.0, direction)
    assert position is not None
    position.position_id = f"trace:{direction}"
    position.entry_timestamp = start
    position.sl_price = 95.0 if direction == 1 else 105.0
    position.tp1_price = 105.0 if direction == 1 else 95.0
    position.tp2_price = 110.0 if direction == 1 else 90.0
    position.tp_initial_size = 1.0
    position.tp_lot_fractions = (0.3, 0.7)
    position.planned_risk_usd = 5.0
    env: Any = SimpleNamespace(
        asset_class="cfd",
        _tickbook=book,
        position=position,
        account=account,
        broker=broker,
        fill_delay_ms=0,
        _breakeven_trigger_r=0.0,
        _last_realized_close_pnl=None,
        _last_realized_close_r=None,
        _pending_realized_r=None,
        strategy_actions=False,
        entry_rules_active=False,
        trade_log=[{"type": "open", "position_id": position.position_id}],
        sessions_with_trades=set(),
        _current_session_id=lambda: 1,
    )
    env._stamp_exit = MethodType(TradingEnv._stamp_exit, env)
    env._note_close = MethodType(TradingEnv._note_close, env)
    env._target_close_quantity = MethodType(TradingEnv._target_close_quantity, env)
    env._adverse_tick_fill_quote = MethodType(TradingEnv._adverse_tick_fill_quote, env)
    env._close_at_quote = MethodType(TradingEnv._close_at_quote, env)

    assert TradingEnv._check_multi_tp_ticks(env, start, 0)
    assert env.position is None
    fills = env.trade_log[1:]
    assert [f["type"] for f in fills] == ["tp_partial_close", "stop_close"]
    assert [f["size"] for f in fills] == pytest.approx([0.3, 0.7])
    assert [f["position_complete"] for f in fills] == [False, True]
    assert len({f["fill_id"] for f in fills}) == 2
    assert sum(f["entry_commission_allocated"] for f in fills) == pytest.approx(2.0)
    assert sum(f["net_pnl"] for f in fills) == pytest.approx(account.balance - 100_000.0)
    assert position.position_net_pnl == pytest.approx(account.balance - 100_000.0)
    assert env._last_realized_close_pnl == pytest.approx(position.position_net_pnl)
    assert env._last_realized_close_r == pytest.approx(position.position_net_pnl / 5.0)
    assert {row["fill_quote_source"] for row in fills} == {"tick"}


def test_multi_target_short_stop_matches_adjacent_float_quote() -> None:
    start = pd.Timestamp("2026-01-12T12:00:00Z")
    stop = 20670.15 + 1.2
    ask = float(np.nextafter(stop, -np.inf))
    tick = start + pd.Timedelta(seconds=5)
    book = TickBook(np.array([tick.value]), np.array([ask - 0.2]), np.array([ask]))
    account = AccountState(initial_balance=100_000.0)
    broker = Broker(cost_model=CostModel(commission_per_lot=0.0))
    position = broker.open_position(account, (ask - 0.2, ask), 0.1, -1)
    assert position is not None
    position.position_id = "trace:adjacent-float-stop"
    position.entry_timestamp = start
    position.sl_price = stop
    position.tp3_price = 20_000.0
    position.tp_initial_size = 0.1
    position.tp_lot_fractions = (1.0,)
    position.planned_risk_usd = 5.0
    env: Any = SimpleNamespace(
        asset_class="cfd",
        _tickbook=book,
        position=position,
        account=account,
        broker=broker,
        fill_delay_ms=0,
        tick_execution_required=True,
        server_side_protective_orders=True,
        tick_fill_slippage_points=0.0,
        _breakeven_trigger_r=0.0,
        _last_realized_close_pnl=None,
        _last_realized_close_r=None,
        _pending_realized_r=None,
        strategy_actions=False,
        entry_rules_active=False,
        trade_log=[{"type": "open", "position_id": position.position_id}],
        sessions_with_trades=set(),
        _current_session_id=lambda: 1,
    )
    for method in (
        "_stamp_exit",
        "_note_close",
        "_target_close_quantity",
        "_adverse_tick_fill_quote",
        "_close_at_quote",
    ):
        setattr(env, method, MethodType(getattr(TradingEnv, method), env))

    assert TradingEnv._check_multi_tp_ticks(env, start, 0)
    assert env.position is None
    assert env.trade_log[-1]["type"] == "stop_close"
    assert env.trade_log[-1]["actual_tick_time"] == tick


def test_tick_crosses_three_tp_slots_once_with_exact_remaining_quantity() -> None:
    start = pd.Timestamp("2026-01-12T12:00:00Z")
    tick = start + pd.Timedelta(seconds=5)
    book = TickBook(np.array([tick.value], dtype=np.int64), np.array([107.0]), np.array([107.5]))
    account = AccountState(initial_balance=100_000.0)
    broker = Broker(cost_model=CostModel(commission_per_lot=0.0))
    pos = broker.open_position(account, (100.0, 100.0), 1.0, 1)
    assert pos is not None
    pos.position_id = "trace:three"
    pos.entry_timestamp = start
    pos.sl_price = 95.0
    pos.tp1_price, pos.tp2_price, pos.tp3_price = (102.0, 104.0, 106.0)
    pos.tp_initial_size = 1.0
    pos.tp_lot_fractions = (0.3, 0.3, 0.4)
    pos.planned_risk_usd = 5.0
    env: Any = SimpleNamespace(
        asset_class="cfd",
        _tickbook=book,
        position=pos,
        account=account,
        broker=broker,
        fill_delay_ms=0,
        _breakeven_trigger_r=0.0,
        _last_realized_close_pnl=None,
        _last_realized_close_r=None,
        _pending_realized_r=None,
        strategy_actions=False,
        entry_rules_active=False,
        trade_log=[{"type": "open", "position_id": pos.position_id}],
        sessions_with_trades=set(),
        _current_session_id=lambda: 1,
    )
    env._stamp_exit = MethodType(TradingEnv._stamp_exit, env)
    env._note_close = MethodType(TradingEnv._note_close, env)
    env._target_close_quantity = MethodType(TradingEnv._target_close_quantity, env)
    env._adverse_tick_fill_quote = MethodType(TradingEnv._adverse_tick_fill_quote, env)
    env._close_at_quote = MethodType(TradingEnv._close_at_quote, env)

    assert TradingEnv._check_multi_tp_ticks(env, start, 0)
    assert env.position is None
    fills = env.trade_log[1:]
    assert [f["tp_slot"] for f in fills] == [1, 2, 3]
    assert [f["size"] for f in fills] == pytest.approx([0.3, 0.3, 0.4])
    assert len({f["fill_id"] for f in fills}) == 3
    assert sum(f["pnl"] for f in fills) == pytest.approx(account.balance - 100_000)
    assert env._last_realized_close_pnl == pytest.approx(account.balance - 100_000)
    assert {row["fill_quote_source"] for row in fills} == {"tick"}


def test_tick_and_bar_match_for_identical_unambiguous_target_crossings() -> None:
    start = pd.Timestamp("2026-01-12T12:00:00Z")
    tick_times = [start + pd.Timedelta(seconds=s) for s in (5, 20)]
    book = TickBook(
        np.array([t.value for t in tick_times], dtype=np.int64),
        np.array([105.0, 110.0]),
        np.array([105.5, 110.5]),
    )

    def make_env(with_ticks: bool) -> Any:
        account = AccountState(initial_balance=100_000.0)
        broker = Broker(cost_model=CostModel(commission_per_lot=1.0))
        pos = broker.open_position(account, (100.0, 100.0), 1.0, 1)
        assert pos is not None
        pos.position_id = "trace:parity"
        pos.entry_timestamp = start
        pos.sl_initial_price = 95.0
        pos.sl_price = 100.5
        pos.tp1_price, pos.tp2_price = 105.0, 110.0
        pos.tp_initial_size = 1.0
        pos.tp_lot_fractions = (0.4, 0.6)
        pos.planned_risk_usd = 5.0
        env: Any = SimpleNamespace(
            asset_class="cfd",
            position=pos,
            _tickbook=book if with_ticks else None,
            fill_delay_ms=0,
            _breakeven_trigger_r=1.0,
            _breakeven_buffer_pts=0.2,
            _last_realized_close_pnl=None,
            _last_realized_close_r=None,
            _pending_realized_r=None,
            strategy_actions=False,
            entry_rules_active=False,
            account=account,
            broker=broker,
            cost_model=broker.cost_model,
            trade_log=[{"type": "open", "position_id": pos.position_id}],
            sessions_with_trades=set(),
            _current_session_id=lambda: 1,
            _bar_times=[start],
            _bar_time=lambda index: start,
            _tick_exit_quote=lambda at: None,
            _maybe_ema_exit=lambda bar, idx, log_time: None,
        )
        for method in (
            "_stamp_exit",
            "_note_close",
            "_target_close_quantity",
            "_sl_tp_fill_quote",
            "_check_multi_tp_ticks",
            "_adverse_tick_fill_quote",
            "_close_at_quote",
            "_exit_side_bar_range",
            "_tick_fill_mode",
            "_untriggered_level_quote",
            "_untriggered_level_execution",
        ):
            setattr(env, method, MethodType(getattr(TradingEnv, method), env))
        return env

    tick_env = make_env(True)
    bar_env = make_env(False)
    bar: Any = SimpleNamespace(low=101.0, high=110.0, close=110.0, spread=0.0)
    TradingEnv._check_sl_tp(tick_env, bar, 110.0, 110.5, bar_idx=0)
    TradingEnv._check_sl_tp(bar_env, bar, 110.0, 110.5, bar_idx=0)
    assert tick_env.position is None and bar_env.position is None
    assert not any(row.get("type") == "sl_update" for row in tick_env.trade_log)
    assert not any(row.get("type") == "sl_update" for row in bar_env.trade_log)
    assert {row["fill_quote_source"] for row in tick_env.trade_log[1:]} == {"tick"}
    assert {row["fill_quote_source"] for row in bar_env.trade_log[1:]} == {"bar_range_level"}
    for key in ("tp_slot", "size", "net_pnl", "position_complete"):
        assert [row[key] for row in tick_env.trade_log[1:]] == pytest.approx(
            [row[key] for row in bar_env.trade_log[1:]]
        )
    assert tick_env.account.balance == pytest.approx(bar_env.account.balance)
    assert tick_env._last_realized_close_r == pytest.approx(bar_env._last_realized_close_r)


def test_trading_env_step_reconciles_partial_target_then_stop_reward() -> None:
    index = pd.date_range("2026-01-05T14:00:00Z", periods=8, freq="min")
    close = np.full(len(index), 100.0)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.full(len(index), 1000.0),
            "spread": np.zeros(len(index)),
            "session_id": np.zeros(len(index), dtype=np.int64),
        },
        index=index,
    )
    features = pd.DataFrame(
        {
            "last_swing_high": np.full(len(index), 105.0),
            "last_swing_low": np.full(len(index), 95.0),
            "london_high": np.full(len(index), 110.0),
            "london_low": np.full(len(index), 90.0),
            "asian_high": np.full(len(index), 110.0),
            "asian_low": np.full(len(index), 90.0),
            "volume_spike": np.ones(len(index)),
        },
        index=index,
    )
    initial_balance = 100_000.0
    env = TradingEnv(
        bars,
        features,
        obs_window=1,
        initial_balance=initial_balance,
        episodic=False,
        use_sweep_reward=False,
        reward_mode="pnl",
        block_overnight=False,
        cost_model=CostModel(spread_points=0.0, commission_per_lot=1.0),
    )
    env.reset(seed=1)

    position = env.broker.open_position(env.account, (100.0, 100.0), 1.0, 1)
    assert position is not None
    position.position_id = "step:partial-stop"
    position.initial_size = 1.0
    position.entry_timestamp = env._bar_time(env.step_idx)
    position.sl_price = 99.5
    position.sl_initial_price = 99.5
    position.planned_risk_usd = 0.5
    position.tp1_price = 101.0
    position.tp2_price = 102.0
    position.tp_initial_size = 1.0
    position.tp_lot_fractions = (0.4, 0.6)
    position.n_tp = 2
    env.position = position

    # The first stepped bar touches TP1 without touching the stop.
    first_idx = env.step_idx
    bars.loc[bars.index[first_idx], "high"] = 101.1
    bars.loc[bars.index[first_idx], "low"] = 99.8
    env._sync_bar_arrays()
    _, partial_reward, _, _, partial_info = env.step(0)

    partial_fill = next(row for row in env.trade_log if row.get("fill_id"))
    assert env.position is position
    assert position.size == pytest.approx(0.6)
    assert partial_fill["size"] == pytest.approx(0.4)
    assert partial_fill["fill_quote_source"] == "bar_range_level"
    assert partial_fill["position_complete"] is False
    assert partial_reward == pytest.approx(partial_fill["net_pnl"] / initial_balance)
    assert partial_info["reward_parts"]["pnl"] == pytest.approx(partial_reward)

    # The next stepped bar stops only the remaining quantity.
    stop_idx = env.step_idx
    bars.loc[bars.index[stop_idx], "low"] = 99.0
    env._sync_bar_arrays()
    _, stop_reward, _, _, stop_info = env.step(0)

    fills = [row for row in env.trade_log if row.get("fill_id")]
    assert [row["size"] for row in fills] == pytest.approx([0.4, 0.6])
    assert [row["position_complete"] for row in fills] == [False, True]
    assert {row["fill_quote_source"] for row in fills} == {"bar_range_level"}
    assert len({row["fill_id"] for row in fills}) == 2
    assert env.position is None
    assert position.position_net_pnl == pytest.approx(env.account.balance - initial_balance)
    assert sum(row["net_pnl"] for row in fills) == pytest.approx(
        env.account.balance - initial_balance
    )
    assert stop_reward == pytest.approx(fills[-1]["net_pnl"] / initial_balance)
    assert stop_info["reward_parts"]["pnl"] == pytest.approx(stop_reward)


@pytest.mark.parametrize("latency_ms", [0.0, 30.0])
def test_tick_mode_uses_correct_ask_and_records_actual_entry_quote(latency_ms: float) -> None:
    index = pd.date_range("2026-01-05T14:30:00Z", periods=8, freq="min")
    close = np.full(len(index), 100.0)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.full(len(index), 1000.0),
            "spread": np.zeros(len(index)),
            "session_id": np.ones(len(index), dtype=np.int64),
        },
        index=index,
    )
    features = pd.DataFrame(
        {
            "last_swing_high": np.full(len(index), 105.0),
            "last_swing_low": np.full(len(index), 95.0),
            "london_high": np.full(len(index), 99.0),
            "london_low": np.full(len(index), 90.0),
            "asian_high": np.full(len(index), 99.0),
            "asian_low": np.full(len(index), 90.0),
            "volume_spike": np.full(len(index), 2.0),
        },
        index=index,
    )
    tick_times = index + pd.Timedelta(milliseconds=100)
    book = TickBook(
        tick_times.to_numpy(dtype="datetime64[ns]").astype(np.int64),
        np.full(len(index), 100.0),
        np.full(len(index), 100.2),
    )
    env = TradingEnv(
        bars,
        features,
        obs_window=1,
        episodic=False,
        reward_mode="pnl",
        block_overnight=False,
        tickbook=book,
        tick_execution_required=True,
        randomized_fill_latency_ms=latency_ms,
        # Production cap. The 0.2-point spread must not be refused by a zero cap.
        tick_fill_slippage_points=5.0,
    )
    env.reset(seed=73)

    env.step(1)

    opened = next(row for row in env.trade_log if row.get("type") == "open")
    assert opened["fill_quote_source"] == "tick"
    assert opened["price"] == pytest.approx(100.2)  # Long buys execute at ask.
    if latency_ms:
        assert 0 <= opened["execution_latency_ns"] < int(latency_ms * 1_000_000)
    else:
        assert opened["execution_latency_ns"] == 0
    assert opened["actual_tick_time"] == opened["fill_time"]
    assert opened["execution_arrival_time"] <= opened["actual_tick_time"]
    assert opened["execution_order_time"] == opened["order_submission_time"]
    # TickBook timestamps are UTC, while the bar spine uses the broker zone.
    # The equity index must stay homogeneous when a tick falls after the bar
    # valuation boundary.
    assert env.equity_times[-1].tzinfo is not None
    assert env.equity_times[-1].utcoffset() == pd.Timedelta(hours=3)


@pytest.mark.parametrize("latency_ms", [0.0, 30.0])
@pytest.mark.parametrize("tick_in_bar", [False, True])
def test_tick_only_mode_fills_ohlc_stop_without_crossing_tick(
    latency_ms: float, tick_in_bar: bool
) -> None:
    index = pd.date_range("2026-01-05T14:30:00Z", periods=4, freq="min")
    close = np.full(len(index), 100.0)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.full(len(index), 1000.0),
            "spread": np.zeros(len(index)),
            "session_id": np.ones(len(index), dtype=np.int64),
        },
        index=index,
    )
    features = pd.DataFrame(index=index)
    tick_time = index[-1] + pd.Timedelta(seconds=10)
    tick_times = [index[1] + pd.Timedelta(seconds=10), tick_time] if tick_in_bar else [tick_time]
    book = TickBook(
        np.array([value.value for value in tick_times]),
        np.array([100.0] * len(tick_times)),
        np.array([100.2] * len(tick_times)),
    )
    env = TradingEnv(
        bars,
        features,
        obs_window=1,
        block_overnight=False,
        tickbook=book,
        tick_execution_required=True,
        randomized_fill_latency_ms=latency_ms,
    )
    env.reset(seed=73)
    pos = env.broker.open_position(env.account, (100.0, 100.0), 1.0, 1)
    assert pos is not None
    pos.entry_timestamp = env._bar_time(env.step_idx) - pd.Timedelta(minutes=1)
    pos.sl_price = 99.5
    env.position = pos
    bar = BarView(open=100.0, low=99.0, high=100.5, close=100.0)

    # OHLC confirms the stop. An in-bar non-crossing quote is not known to be
    # after the trigger, so use the first later executable quote without a wait cap.
    env._check_sl_tp(bar, 100.0, 100.2, env.step_idx)
    assert env.position is None
    closes = [row for row in env.trade_log if row.get("type") == "stop_close"]
    assert len(closes) == 1
    assert closes[0]["price"] == pytest.approx(100.0)
    assert closes[0]["actual_tick_time"] == tick_time
    assert closes[0]["time_precision"] == "tick"


if __name__ == "__main__":
    for side in (1, -1):
        test_tick_tp_partial_then_stop_reconciles_commissions_and_reward(side)
    test_tick_crosses_three_tp_slots_once_with_exact_remaining_quantity()
    test_tick_and_bar_match_for_identical_unambiguous_target_crossings()
    print("4 bounded tick/broker/env trace cases PASSED")


def test_tick_only_stop_beyond_entry_quote_wait_cap_uses_late_tick() -> None:
    index = pd.date_range("2026-01-05T14:30:00Z", periods=4, freq="min")
    close = np.full(len(index), 100.0)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.full(len(index), 1000.0),
            "spread": np.zeros(len(index)),
            "session_id": np.ones(len(index), dtype=np.int64),
        },
        index=index,
    )
    features = pd.DataFrame(index=index)
    # The only tick is 5 minutes after the window: beyond the 60 s wait cap.
    tick_time = index[-1] + pd.Timedelta(minutes=5)
    book = TickBook(np.array([tick_time.value]), np.array([100.0]), np.array([100.2]))
    env = TradingEnv(
        bars,
        features,
        obs_window=1,
        block_overnight=False,
        tickbook=book,
        tick_execution_required=True,
    )
    env.reset(seed=73)
    pos = env.broker.open_position(env.account, (100.0, 100.0), 1.0, 1)
    assert pos is not None
    pos.entry_timestamp = env._bar_time(env.step_idx) - pd.Timedelta(minutes=1)
    pos.sl_price = 99.5
    env.position = pos
    bar = BarView(open=100.0, low=99.0, high=100.5, close=100.0)

    env._check_sl_tp(bar, 100.0, 100.2, env.step_idx)

    assert env.position is None
    closes = [row for row in env.trade_log if row.get("type") == "stop_close"]
    assert len(closes) == 1
    assert closes[0]["price"] == pytest.approx(100.0)
    assert closes[0]["actual_tick_time"] == tick_time
    assert closes[0]["time_precision"] == "tick"


def test_market_entry_without_tick_in_wait_cap_is_rejected_not_raised(monkeypatch: Any) -> None:
    index = pd.date_range("2026-01-05T14:30:00Z", periods=4, freq="min")
    close = np.full(len(index), 100.0)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.full(len(index), 1000.0),
            "spread": np.zeros(len(index)),
            "session_id": np.ones(len(index), dtype=np.int64),
        },
        index=index,
    )
    features = pd.DataFrame(index=index)
    # The only tick is 5 minutes after the order: beyond the 60 s wait cap.
    book = TickBook(
        np.array([(index[1] + pd.Timedelta(minutes=5)).value]),
        np.array([100.0]),
        np.array([100.2]),
    )
    env = TradingEnv(
        bars,
        features,
        obs_window=1,
        block_overnight=False,
        tickbook=book,
        tick_execution_required=True,
    )
    env.reset(seed=73)

    def no_quote(*_args: Any, **_kwargs: Any) -> None:
        raise TickExecutionUnavailable("no executable quote within 60000ms")

    monkeypatch.setattr(env, "_resolve_entry_execution_quote", no_quote)
    env._try_enter_position(
        discrete_action=1,
        risk_frac=0.01,
        rr_ratio=2.0,
        bar=cast(Any, None),
        feat_row=cast(Any, None),
        bar_time=index[1],
        session_id=1,
        fill_bid=100.0,
        fill_ask=100.2,
        fill_time=index[1],
        entry_candidate=None,
        fill_bar_idx=1,
        order_submission_time=index[1],
        decision_bar_idx=1,
        signal_bar_idx=1,
        order_id=None,
    )

    assert env.position is None
    assert env._entry_diag["rejected_entry_execution"] == 1


def test_ohlc_stop_nearest_tick_applies_slippage_once_and_matches_backtest() -> None:
    from simulation.backtest import run_backtest

    times = pd.date_range("2025-03-03T14:30:00Z", periods=7, freq="1min")
    closes = np.array([100.0, 100.0, 96.8, 96.8, 96.8, 96.8, 96.8], dtype=np.float64)
    bars = pd.DataFrame(
        {
            "open": np.full(7, 100.0),
            "high": np.array([100.2, 100.2, 100.2, 97.0, 97.0, 97.0, 97.0]),
            "low": np.array([99.8, 99.8, 96.5, 96.5, 96.5, 96.5, 96.5]),
            "close": closes,
            "spread": np.zeros(7),
            "session_id": np.ones(7, dtype=np.int64),
            "session": ["ny"] * 7,
        },
        index=times,
    )
    features = pd.DataFrame(
        {"last_swing_low": np.full(7, 97.0), "last_swing_high": np.full(7, 103.0)},
        index=times,
    )
    book = TickBook(
        np.asarray(
            [
                (times[2] + pd.Timedelta(milliseconds=100)).value,
                (times[3] + pd.Timedelta(milliseconds=100)).value,
            ],
            dtype=np.int64,
        ),
        np.asarray([100.0, 96.8], dtype=np.float64),
        np.asarray([100.0, 96.8], dtype=np.float64),
    )
    cost = CostModel(
        spread_points=0.0, point_size=0.01, slippage_points=1.0, commission_per_lot=0.0
    )
    env = TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        tickbook=book,
        tick_execution_required=True,
        max_tick_quote_wait_ms=5_000,
        tick_fill_slippage_points=1.0,
        cost_model=cost,
        risk_frac_range=(0.005, 0.005),
        rr_ratio_range=(1.0, 1.0),
        min_lot=0.01,
        max_lot=10.0,
        contract_size=1.0,
        swing_buffer_pts=0.0,
        max_loss_per_trade_usd=1_000.0,
        block_overnight=False,
        episodic=True,
    )
    env.reset(seed=42)
    for act in (1, 0, 0, 0):
        _, _, done, truncated, _ = env.step(act)
        if done or truncated:
            break

    bt_actions = iter([1, 0, 0, 0, 0, 0])
    bt = run_backtest(
        bars,
        features,
        lambda _obs: next(bt_actions, 0),
        obs_window=1,
        tickbook=book,
        tick_execution_required=True,
        max_tick_quote_wait_ms=5_000,
        tick_fill_slippage_points=1.0,
        cost_model=cost,
        risk_frac=0.005,
        rr_ratio=1.0,
        min_lot=0.01,
        max_lot=10.0,
        contract_size=1.0,
        swing_buffer_pts=0.0,
        max_loss_per_trade_usd=1_000.0,
        hold_on_zero=True,
        block_overnight=False,
        use_structure_sl_tp=True,
    )
    stop_closes = [row for row in env.trade_log if row.get("type") == "stop_close"]
    assert len(stop_closes) == 1
    # Tick-based: the stop is 97.0 and the first tick bid is 96.8, so the move past the level is 0.2.
    assert stop_closes[0]["slippage_points_applied_here"] == pytest.approx(0.2)
    assert stop_closes[0]["slippage_application_mode"] == "transacted_side"
    assert env.account.balance == pytest.approx(bt["account"].balance, abs=1e-6)
    assert env.account.equity == pytest.approx(bt["account"].equity, abs=1e-6)

    bar_env = TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        tickbook=None,
        tick_execution_required=False,
        tick_fill_slippage_points=1.0,
        cost_model=cost,
        risk_frac_range=(0.005, 0.005),
        rr_ratio_range=(1.0, 1.0),
        min_lot=0.01,
        max_lot=10.0,
        contract_size=1.0,
        swing_buffer_pts=0.0,
        max_loss_per_trade_usd=1_000.0,
        block_overnight=False,
        episodic=True,
    )
    bar_env.reset(seed=42)
    for act in (1, 0, 0, 0):
        _, _, done, truncated, _ = bar_env.step(act)
        if done or truncated:
            break
    bar_stops = [row for row in bar_env.trade_log if row.get("type") == "stop_close"]
    assert len(bar_stops) == 1
    assert bar_stops[0]["slippage_points_applied_here"] == pytest.approx(1.0)
    assert bar_stops[0]["slippage_application_mode"] == "quote_level_shift"
