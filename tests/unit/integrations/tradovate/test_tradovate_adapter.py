"""Deterministic tests for the Tradovate broker adapter boundary."""

import asyncio
import threading
from collections.abc import Iterator
from dataclasses import replace
from decimal import Decimal

import pytest

from integrations.tradovate.adapter import TradovateAdapter, TradovateInstrument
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


class FakeTradovateClient:
    supports_reconciliation = True
    supports_execution_finality = True
    supports_quotes = True
    supported_order_kinds = frozenset({OrderKind.MARKET, OrderKind.LIMIT})

    def __init__(self) -> None:
        self.requests: list[dict[str, object]] = []
        self.cancelled: list[tuple[int, int]] = []
        self.snapshot: BrokerSnapshot | None = None
        self.positions_rows: list[PositionSnapshot] = []
        self.account_row: AccountSnapshot | None = None
        self.quote_rows: list[MarketQuote] = []

    async def place_order(self, payload: dict[str, object]) -> dict[str, object]:
        self.requests.append(payload)
        return {"orderId": 812}

    async def cancel_order(self, account_id: int, order_id: int) -> None:
        self.cancelled.append((account_id, order_id))

    async def poll_quotes(self) -> list[MarketQuote]:
        return self.quote_rows

    async def poll_reports(self) -> list[BrokerOrderReport]:
        return []

    async def poll_executions(self) -> list[Execution]:
        return []

    async def positions_snapshot(self, account_id: int) -> list[PositionSnapshot]:
        assert account_id == 42
        return self.positions_rows

    async def account_snapshot(self, account_id: int) -> AccountSnapshot:
        assert account_id == 42
        assert self.account_row is not None
        return self.account_row

    async def reconciliation_snapshot(
        self, account_id: int, history_from_ns: int, as_of_ns: int
    ) -> BrokerSnapshot:
        assert account_id == 42
        assert self.snapshot is not None
        return self.snapshot

    async def close(self) -> None:
        return None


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


def _snapshot(scope: BrokerScope) -> BrokerSnapshot:
    account = AccountSnapshot(100_000, 99_500, 200, 201, scope)
    position = PositionSnapshot("NQM6", 0, 200, 201, scope)
    return BrokerSnapshot(
        "sync-1",
        scope,
        100,
        200,
        frozenset(SnapshotPart),
        account=account,
        positions=(position,),
        execution_final_through_ns=200,
    )


def test_order_payload_uses_exact_account_provider_units_and_automated_flag(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("tradovate", "42")
    client = FakeTradovateClient()
    adapter = TradovateAdapter(
        client,
        running_loop,
        scope,
        "trader-x",
        (TradovateInstrument("NQM6", Decimal("0.25"), Decimal("2")),),
    )
    client.snapshot = _snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.LIMIT, 3, 20001, 10, scope=scope)

    assert adapter.submit(intent) == "812"
    assert client.requests == [
        {
            "accountSpec": "trader-x",
            "accountId": 42,
            "action": "Buy",
            "symbol": "NQM6",
            "orderQty": 6,
            "orderType": "Limit",
            "price": 5000.25,
            "isAutomated": True,
            "text": "client-1",
        }
    ]


def test_adapter_respects_native_client_reconciliation_capabilities(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    client = FakeTradovateClient()
    client.supports_reconciliation = False
    client.supports_execution_finality = False
    client.supports_quotes = False
    adapter = TradovateAdapter(
        client,
        running_loop,
        BrokerScope("tradovate", "42"),
        "trader-x",
        (TradovateInstrument("NQM6", Decimal("0.25"), Decimal("2")),),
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
        monkeypatch.delattr(FakeTradovateClient, name)
    scope = BrokerScope("tradovate", "42")

    adapter = TradovateAdapter(
        FakeTradovateClient(),
        running_loop,
        scope,
        "trader-x",
        (TradovateInstrument("NQM6", Decimal("0.25"), Decimal("2")),),
    )

    assert adapter.supports_quotes is False
    assert adapter.supports_reconciliation is False
    assert adapter.supports_execution_finality is False
    assert adapter.supported_order_kinds == frozenset()


def test_tradovate_adapter_rejects_mismatched_and_unsupported_intents(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("tradovate", "42")
    client = FakeTradovateClient()
    adapter = TradovateAdapter(
        client,
        running_loop,
        scope,
        "trader-x",
        (TradovateInstrument("NQM6", Decimal("0.25"), Decimal("1")),),
    )
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    wrong_scope = replace(intent, scope=replace(scope, account_id="43"))
    protected = replace(intent, protective=True)

    for candidate in (wrong_scope, protected):
        with pytest.raises(BrokerError):
            adapter.submit(candidate)
    assert client.requests == []


def test_reconnect_requires_a_complete_snapshot_before_submission(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("tradovate", "42")
    client = FakeTradovateClient()
    adapter = TradovateAdapter(
        client,
        running_loop,
        scope,
        "trader-x",
        (TradovateInstrument("NQM6", Decimal("0.25"), Decimal("1")),),
    )
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    with pytest.raises(BrokerError, match="reconciled"):
        adapter.submit(intent)
    client.snapshot = _snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    adapter.on_disconnect()
    adapter.on_reconnect()
    with pytest.raises(BrokerError, match="reconciled"):
        adapter.submit(intent)


def test_cancel_rejects_noncanonical_order_id(running_loop: asyncio.AbstractEventLoop) -> None:
    scope = BrokerScope("tradovate", "42")
    adapter = TradovateAdapter(
        FakeTradovateClient(),
        running_loop,
        scope,
        "trader-x",
        (TradovateInstrument("NQM6", Decimal("0.25"), Decimal("1")),),
    )
    with pytest.raises(BrokerError):
        adapter.cancel("08x")


def test_quote_stream_rows_have_no_account_scope_but_require_exact_symbol(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("tradovate", "42")
    client = FakeTradovateClient()
    client.quote_rows = [MarketQuote("NQM6", 20000, 20001, 20, 21, 1)]
    adapter = TradovateAdapter(
        client,
        running_loop,
        scope,
        "trader-x",
        (TradovateInstrument("NQM6", Decimal("0.25"), Decimal("1")),),
    )

    assert adapter.poll_quotes() == client.quote_rows
    client.quote_rows = [MarketQuote("ESM6", 20000, 20001, 20, 21, 2)]
    adapter.on_reconnect()
    with pytest.raises(BrokerError, match="symbol"):
        adapter.poll_quotes()
