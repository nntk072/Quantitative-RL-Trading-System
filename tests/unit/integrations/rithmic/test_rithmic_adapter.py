"""Deterministic tests for the Rithmic broker adapter boundary."""

import asyncio
import threading
from collections.abc import Iterator
from dataclasses import replace
from decimal import Decimal

import pytest

from integrations.rithmic.live_adapter import RithmicAdapter, RithmicInstrument
from live.contract.broker import BrokerError
from live.contract.reconcile import BrokerSnapshot, SnapshotPart
from live.contract.value_objects import (
    AccountSnapshot,
    BrokerOrderReport,
    BrokerScope,
    Execution,
    MarketQuote,
    OrderIntent,
    OrderKind,
    PositionSnapshot,
    Side,
)


class FakeRithmicClient:
    supports_reconciliation = True
    supports_execution_finality = True
    supports_quotes = True
    supported_order_kinds = frozenset({OrderKind.MARKET, OrderKind.LIMIT})

    def __init__(self) -> None:
        self.submissions: list[tuple[object, ...]] = []
        self.cancelled: list[str] = []
        self.position_rows: list[PositionSnapshot] = []
        self.account_row: AccountSnapshot | None = None
        self.snapshot: BrokerSnapshot | None = None
        self.closed = False

    async def submit_order(
        self,
        account_id: str,
        client_order_id: str,
        symbol: str,
        exchange: str,
        side: Side,
        quantity: int,
        order_type: OrderKind,
        limit_price: Decimal | None,
    ) -> str:
        self.submissions.append(
            (account_id, client_order_id, symbol, exchange, side, quantity, order_type, limit_price)
        )
        return "basket-1"

    async def cancel_order(self, account_id: str, broker_order_id: str) -> None:
        self.cancelled.append(f"{account_id}:{broker_order_id}")

    async def positions_snapshot(self, account_id: str) -> list[PositionSnapshot]:
        assert account_id == "R-17"
        return self.position_rows

    async def account_snapshot(self, account_id: str) -> AccountSnapshot:
        assert account_id == "R-17"
        assert self.account_row is not None
        return self.account_row

    async def reconciliation_snapshot(
        self, account_id: str, history_from_ns: int, as_of_ns: int
    ) -> BrokerSnapshot:
        assert account_id == "R-17"
        assert self.snapshot is not None
        return self.snapshot

    async def close(self) -> None:
        self.closed = True


@pytest.fixture
def running_loop() -> Iterator[asyncio.AbstractEventLoop]:
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        yield loop
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)
        loop.close()


def _adapter(
    loop: asyncio.AbstractEventLoop,
) -> tuple[RithmicAdapter, FakeRithmicClient, BrokerScope]:
    scope = BrokerScope("rithmic", "R-17")
    client = FakeRithmicClient()
    adapter = RithmicAdapter(
        client,
        loop,
        scope,
        (RithmicInstrument("NQM6", "CME", Decimal("0.25"), 2),),
        clock_ns=lambda: 99,
    )
    return adapter, client, scope


def test_submit_maps_account_symbol_quantity_and_tick_price(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    adapter, client, scope = _adapter(running_loop)
    client.snapshot = _complete_snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.LIMIT, 3, 20001, 10, scope=scope)

    assert adapter.submit(intent) == "basket-1"
    assert client.submissions == [
        ("R-17", "client-1", "NQM6", "CME", Side.BUY, 6, OrderKind.LIMIT, Decimal("5000.25"))
    ]


def test_adapter_does_not_overclaim_native_reconciliation_capabilities(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    client = FakeRithmicClient()
    client.supports_reconciliation = False
    client.supports_execution_finality = False
    client.supports_quotes = False
    adapter = RithmicAdapter(
        client,
        running_loop,
        BrokerScope("rithmic", "R-17"),
        (RithmicInstrument("NQM6", "CME", Decimal("0.25"), 2),),
    )
    assert adapter.supports_reconciliation is False
    assert adapter.supports_execution_finality is False
    assert adapter.supports_quotes is False


def test_adapter_fails_closed_when_client_capabilities_are_undeclared(
    running_loop: asyncio.AbstractEventLoop, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (
        "supports_quotes",
        "supports_reconciliation",
        "supports_execution_finality",
        "supported_order_kinds",
    ):
        monkeypatch.delattr(FakeRithmicClient, name)

    adapter, _, _ = _adapter(running_loop)

    assert adapter.supports_quotes is False
    assert adapter.supports_reconciliation is False
    assert adapter.supports_execution_finality is False
    assert adapter.supported_order_kinds == frozenset()


def test_submit_rejects_wrong_scope_symbol_and_unsupported_semantics_before_send(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    adapter, client, scope = _adapter(running_loop)
    wrong_scope = replace(scope, account_id="R-18")
    wrong_intent = OrderIntent(
        "client-1", "ESM6", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope
    )
    wrong_account = replace(wrong_intent, symbol="NQM6", scope=wrong_scope)
    protected = replace(wrong_intent, protective=True)

    for intent in (wrong_intent, wrong_account, protected):
        with pytest.raises(BrokerError):
            adapter.submit(intent)
    assert client.submissions == []


def test_submission_stays_disabled_until_exact_complete_snapshot(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    adapter, client, scope = _adapter(running_loop)
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)

    with pytest.raises(BrokerError, match="must be reconciled"):
        adapter.submit(intent)
    client.snapshot = replace(_complete_snapshot(scope), execution_final_through_ns=199)
    with pytest.raises(BrokerError, match="incomplete"):
        adapter.reconciliation_snapshot(100, 200)
    client.snapshot = _complete_snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    assert adapter.submit(intent) == "basket-1"


def test_callbacks_validate_account_and_instrument_and_dedupe_executions(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    adapter, _, scope = _adapter(running_loop)
    execution = Execution(
        "exec-1", "basket-1", "client-1", Side.BUY, 1, 20000, 20, 21, 1, scope, "NQM6"
    )
    report = BrokerOrderReport("basket-1", "client-1", "Open", "", 20, 21, 1, scope)
    quote = MarketQuote("NQM6", 20000, 20001, 20, 21, 1)

    adapter.on_execution(execution)
    adapter.on_execution(execution)
    adapter.on_report(report)
    adapter.on_quote(quote)
    assert adapter.poll_executions() == [execution]
    assert adapter.poll_reports() == [report]
    assert adapter.poll_quotes() == [quote]

    with pytest.raises(BrokerError):
        adapter.on_execution(replace(execution, scope=replace(scope, account_id="R-18")))
    adapter.on_reconnect()
    with pytest.raises(BrokerError):
        adapter.on_quote(replace(quote, symbol="ESM6"))


def _complete_snapshot(scope: BrokerScope) -> BrokerSnapshot:
    account = AccountSnapshot(100_000, 99_500, 200, 201, scope)
    position = PositionSnapshot("NQM6", 2, 200, 201, scope)
    return BrokerSnapshot(
        "snapshot-1",
        scope,
        100,
        200,
        frozenset(SnapshotPart),
        account=account,
        positions=(position,),
        execution_final_through_ns=200,
    )


def test_reconciliation_requires_complete_exact_account_and_window(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    adapter, client, scope = _adapter(running_loop)
    client.snapshot = _complete_snapshot(scope)
    assert adapter.reconciliation_snapshot(100, 200) == client.snapshot

    client.snapshot = replace(client.snapshot, scope=replace(scope, account_id="R-18"))
    adapter.on_reconnect()
    with pytest.raises(BrokerError):
        adapter.reconciliation_snapshot(100, 200)


def test_disconnect_and_close_fail_closed(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    adapter, client, scope = _adapter(running_loop)
    adapter.on_disconnect()
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    with pytest.raises(BrokerError):
        adapter.submit(intent)
    adapter.on_reconnect()
    adapter.cancel("basket-1")
    adapter.close()
    assert client.cancelled == ["R-17:basket-1"]
    assert client.closed
