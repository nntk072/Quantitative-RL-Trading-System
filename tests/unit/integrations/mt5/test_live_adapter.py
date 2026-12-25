"""Synthetic tests for the injected MT5 broker adapter."""

import time
from decimal import Decimal
from types import SimpleNamespace
from typing import cast

import pytest

from integrations.mt5.live_adapter import InstrumentMapping, Mt5BrokerAdapter, TerminalApi
from live.contract.broker import BrokerError
from live.contract.provider import BrokerProfile
from live.contract.reconcile import SnapshotPart
from live.contract.value_objects import BrokerScope, OrderIntent, OrderKind, Side


class FakeApi:
    def __init__(self) -> None:
        self.sent: list[dict[str, object]] = []
        self.closed = False
        self.orders: object = ()
        self.active_orders: object = ()
        self.deals: object = ()
        self.order_result: object = SimpleNamespace(retcode=10009, order=44)
        self.account: object = SimpleNamespace(
            login=123, server="Demo", balance=1000.0, equity=999.0
        )

    def account_info(self):
        return self.account

    def symbol_info(self, symbol):
        return SimpleNamespace(filling_mode=1, trade_tick_size=0.5, volume_step=0.1, volume_min=0.1)

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(bid=100.0, ask=100.5, time=10)

    def order_check(self, request):
        return SimpleNamespace(retcode=0)

    def order_send(self, request):
        self.sent.append(request)
        return self.order_result

    def positions_get(self, **kwargs):
        return ()

    def orders_get(self, **kwargs):
        return self.active_orders

    def history_orders_get(self, start, end):
        return self.orders

    def history_deals_get(self, start, end):
        return self.deals

    def shutdown(self):
        self.closed = True


def _adapter(api: FakeApi | None = None) -> Mt5BrokerAdapter:
    return Mt5BrokerAdapter(
        cast(TerminalApi, api if api is not None else FakeApi()),
        account_id="123",
        server="Demo",
        mappings={
            "US100": InstrumentMapping(
                "USTEC",
                Decimal("0.5"),
                Decimal("0.1"),
                Decimal("0.1"),
                Decimal("0.1"),
            )
        },
    )


def test_market_order_mapping_is_idempotent_and_preserves_client_comment():
    api = FakeApi()
    adapter = _adapter(api)
    intent = OrderIntent(
        "client-1",
        "US100",
        Side.BUY,
        OrderKind.MARKET,
        2,
        None,
        1,
        scope=BrokerScope("mt5_terminal", "123"),
    )
    assert adapter.submit(intent) == "44"
    assert adapter.submit(intent) == "44"
    assert len(api.sent) == 1
    assert api.sent[0]["comment"] == "client-1"
    assert api.sent[0]["volume"] == pytest.approx(0.2)


def test_mismatched_account_and_unsupported_reduce_only_fail_closed():
    api = FakeApi()
    api.account = SimpleNamespace(login=123, server="Other")
    adapter = _adapter(api)
    intent = OrderIntent(
        "client-1",
        "US100",
        Side.BUY,
        OrderKind.MARKET,
        1,
        None,
        1,
        scope=BrokerScope("mt5_terminal", "123"),
    )
    with pytest.raises(BrokerError, match="account or server"):
        adapter.submit(intent)
    with pytest.raises(BrokerError, match="unsupported"):
        _adapter().submit(
            OrderIntent(
                "client-2",
                "US100",
                Side.BUY,
                OrderKind.MARKET,
                1,
                None,
                1,
                scope=BrokerScope("mt5_terminal", "123"),
                reduce_only=True,
            )
        )


def test_cancel_rejects_non_success_terminal_result():
    api = FakeApi()
    api.order_result = SimpleNamespace(retcode=10021, order=44)

    with pytest.raises(BrokerError, match="cancellation rejected"):
        _adapter(api).cancel("44")


def test_history_api_failure_and_disconnect_are_fail_closed():
    api = FakeApi()
    api.deals = None
    adapter = _adapter(api)
    with pytest.raises(BrokerError):
        adapter.snapshot(request_id="r1", history_from_ns=0, as_of_ns=20_000_000_000)
    adapter.close()
    assert api.closed
    with pytest.raises(BrokerError, match="disconnected"):
        adapter.account()


def test_limit_order_quote_and_account_units_are_explicit():
    api = FakeApi()
    adapter = _adapter(api)
    intent = OrderIntent(
        "client-limit",
        "US100",
        Side.SELL,
        OrderKind.LIMIT,
        1,
        202,
        1,
        scope=BrokerScope("mt5_terminal", "123"),
    )
    adapter.submit(intent)
    assert api.sent[0]["type"] == 3
    assert api.sent[0]["price"] == pytest.approx(101.0)
    quote = adapter.poll_quotes()[0]
    assert (quote.bid_ticks, quote.ask_ticks) == (200, 201)
    account = adapter.account()
    assert (account.balance_cents, account.equity_cents) == (100_000, 99_900)


def test_account_rejects_fractional_cent_values():
    api = FakeApi()
    api.account = SimpleNamespace(login=123, server="Demo", balance=1000.001, equity=999.0)

    with pytest.raises(BrokerError, match="integer cents"):
        _adapter(api).account()


def test_profile_loader_accepts_provider_volume_constraints():
    profile_values = {
        "profile_id": "demo-us100",
        "provider_id": "mt5_terminal",
        "account_id": "123",
        "account_class": "cfd",
        "environment": "simulated",
        "firm_id": "ftmo",
        "program_id": "synthetic-program",
        "jurisdiction": "synthetic-region",
        "platform": "mt5",
        "policy_profile_id": "ftmo-synthetic-v1",
        "api_version": "terminal-injected-v1",
        "adapter_version": "1.0.0",
        "routing_realm": "Demo",
        "instrument_map_revision": "us100-demo-v1",
        "credential_refs": [{"field": "password", "env_var": "QRL_MT5_PASSWORD"}],
        "instruments": [
            {
                "symbol": "US100",
                "provider_symbol": "USTEC",
                "price_tick": "0.5",
                "provider_quantity_per_lot": "0.2",
                "provider_quantity_step": "0.1",
                "provider_min_quantity": "0.1",
            }
        ],
        "capabilities": {
            "order_kinds": ["market", "limit"],
            "market_data_channels": ["l1"],
            "sequence_scope": "terminal-symbol-channel",
            "sequence_reset_semantics": "process-epoch",
            "request_limit_per_second": 10,
            "session_policy_id": "synthetic-session-v1",
            "quotes": True,
            "reconciliation": False,
            "client_order_lookup": False,
            "execution_finality": False,
            "reduce_only": False,
            "protective_orders": False,
            "partial_fill_protection": False,
        },
        "enabled": False,
    }

    profile = BrokerProfile.from_mapping(profile_values)
    route = profile.instruments[0]
    assert route.provider_quantity_step == Decimal("0.1")
    assert route.provider_min_quantity == Decimal("0.1")

    api = FakeApi()
    adapter = Mt5BrokerAdapter.from_profile(api, profile)
    intent = OrderIntent(
        "client-quantity",
        "US100",
        Side.BUY,
        OrderKind.MARKET,
        2,
        None,
        1,
        scope=profile.scope,
    )
    adapter.submit(intent)
    assert api.sent[0]["volume"] == pytest.approx(0.4)


def test_snapshot_separates_active_orders_from_terminal_order_history():
    api = FakeApi()
    api.active_orders = (SimpleNamespace(ticket=44, comment="open-client", state=1, time_setup=10),)
    api.orders = (SimpleNamespace(ticket=43, comment="closed-client", state=4, time_setup=9),)
    adapter = _adapter(api)
    as_of_ns = time.time_ns() + 1_000_000_000

    snapshot = adapter.snapshot(
        request_id="snapshot-1",
        history_from_ns=0,
        as_of_ns=as_of_ns,
    )

    assert snapshot.complete == frozenset(SnapshotPart)
    assert [row.client_order_id for row in snapshot.open_orders] == ["open-client"]
    assert [row.client_order_id for row in snapshot.completed_orders] == ["closed-client"]


def test_repeated_history_snapshot_does_not_duplicate_fills():
    api = FakeApi()
    api.active_orders = (SimpleNamespace(ticket=44, comment="open-client", state=3, time_setup=10),)
    api.deals = (
        SimpleNamespace(
            ticket=99, symbol="USTEC", order=44, type=0, volume=0.1, price=100.0, time=10
        ),
    )
    adapter = _adapter(api)
    as_of_ns = time.time_ns() + 1_000_000_000

    first = adapter.snapshot(request_id="snapshot-1", history_from_ns=0, as_of_ns=as_of_ns)
    first_executions = adapter.poll_executions()
    second = adapter.snapshot(request_id="snapshot-2", history_from_ns=0, as_of_ns=as_of_ns)

    assert first.open_orders[0].filled_lots == 1
    assert len(first_executions) == 1
    assert second.open_orders[0].filled_lots == 1
    assert adapter.poll_executions() == []
