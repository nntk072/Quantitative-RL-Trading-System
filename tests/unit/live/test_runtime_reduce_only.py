"""Runtime and provider-bound reduce-only order admission."""

from __future__ import annotations

from pathlib import Path

from live.contract.mock_broker import MockBroker
from live.contract.risk_gate import RiskGate, RiskLimits
from live.contract.runtime import LiveExecutionRuntime
from live.contract.value_objects import (
    DispatchAction,
    MarketQuote,
    OrderIntent,
    OrderKind,
    Side,
)
from trading.account import CfdAccountView

NOW = 1_000_000_000


def _runtime(tmp_path: Path) -> tuple[LiveExecutionRuntime, MockBroker]:
    broker = MockBroker(now_ns=NOW)
    quote = MarketQuote("MES", 100, 101, NOW, NOW, 1)
    broker.feed_quote(quote)
    runtime = LiveExecutionRuntime.open(
        broker=broker,
        gate=RiskGate(
            RiskLimits(
                max_lots=10,
                min_lots=1,
                max_quote_age_ns=1_000_000,
                max_clock_skew_ns=1_000,
                tick_size_ticks=1,
                max_orders_per_minute=10,
            )
        ),
        log_path=tmp_path / "runtime.jsonl",
        session_start_equity_cents=10_000,
        daily_loss_limit_cents=500,
        max_heartbeat_gap_ns=1_000_000,
    )
    runtime.state.latest_quote[quote.symbol] = quote
    return runtime, broker


def test_runtime_marks_verified_reduction_as_reduce_only_before_dispatch(tmp_path: Path) -> None:
    runtime, broker = _runtime(tmp_path)
    runtime.state.positions_reconciled = True
    runtime.state.local_net_lots["MES"] = 2
    intent = OrderIntent("reduce", "MES", Side.SELL, OrderKind.MARKET, 1, None, NOW)

    result = runtime.submit(intent, NOW, dispatch_action=DispatchAction.REDUCE_ONLY)

    assert result.outcome == "sent"
    assert result.broker_order_id is not None
    assert runtime.state.orders["reduce"].intent.reduce_only is True
    assert broker._orders[result.broker_order_id].intent.reduce_only is True
    runtime.close()


def test_runtime_rejects_reduce_only_flag_on_new_entry(tmp_path: Path) -> None:
    runtime, _ = _runtime(tmp_path)
    intent = OrderIntent(
        "entry",
        "MES",
        Side.BUY,
        OrderKind.MARKET,
        1,
        None,
        NOW,
        reduce_only=True,
    )

    result = runtime.submit(intent, NOW, dispatch_action=DispatchAction.ENTRY)

    assert result.outcome == "refused"
    assert result.reason == "entry_reduce_only_mismatch"
    runtime.close()


def test_runtime_requires_durable_oms_for_cfd_account_state(tmp_path: Path) -> None:
    runtime, broker = _runtime(tmp_path)
    runtime.state.positions_reconciled = True
    runtime.state.local_net_lots["MES"] = 2
    account = CfdAccountView(
        account_id="account-1",
        policy_id="policy-1",
        observed_at_ns=NOW,
        state_cursor=1,
        balance_cents=10_000,
        equity_cents=10_000,
        daily_reset_session_id="1970-01-01",
        daily_balance_anchor_cents=10_000,
        daily_equity_anchor_cents=10_000,
        maximum_balance_anchor_cents=10_000,
        maximum_equity_anchor_cents=10_000,
    )
    intent = OrderIntent("cfd-reduce", "MES", Side.SELL, OrderKind.MARKET, 1, None, NOW)

    result = runtime.submit(
        intent,
        NOW,
        dispatch_action=DispatchAction.REDUCE_ONLY,
        cfd_account=account,
    )

    assert result.outcome == "refused"
    assert result.reason == "cfd_durable_oms_required"
    assert broker._orders == {}
    runtime.close()
