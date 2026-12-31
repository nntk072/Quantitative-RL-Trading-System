"""Deterministic tests for the CQG WebAPI broker adapter boundary."""

import asyncio
import threading
from collections.abc import Iterator
from dataclasses import replace
from decimal import Decimal

import pytest

from integrations.cqg_webapi.adapter import CQGInstrument, CQGWebAPIAdapter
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


class FakeCQGClient:
    supports_reconciliation = True
    supports_execution_finality = True
    supports_quotes = True
    supported_order_kinds = frozenset({OrderKind.MARKET, OrderKind.LIMIT})

    def __init__(self) -> None:
        self.requests: list[tuple[object, ...]] = []
        self.cancelled: list[tuple[int, str]] = []
        self.snapshot: BrokerSnapshot | None = None
        self.quote_rows: list[MarketQuote] = []

    async def submit_order(
        self,
        account_id: int,
        contract_id: int,
        client_order_id: str,
        side: Side,
        quantity: int,
        order_type: OrderKind,
        limit_price: Decimal | None,
    ) -> str:
        self.requests.append(
            (account_id, contract_id, client_order_id, side, quantity, order_type, limit_price)
        )
        return "cqg-order-1"

    async def cancel_order(self, account_id: int, broker_order_id: str) -> None:
        self.cancelled.append((account_id, broker_order_id))

    async def poll_quotes(self) -> list[MarketQuote]:
        return self.quote_rows

    async def poll_reports(self) -> list[BrokerOrderReport]:
        return []

    async def poll_executions(self) -> list[Execution]:
        return []

    async def positions_snapshot(self, account_id: int) -> list[PositionSnapshot]:
        assert account_id == 42
        return [PositionSnapshot("NQM6", 0, 200, 201, BrokerScope("cqg_webapi", "42"))]

    async def account_snapshot(self, account_id: int) -> AccountSnapshot:
        assert account_id == 42
        scope = BrokerScope("cqg_webapi", "42")
        return AccountSnapshot(100_000, 99_500, 200, 201, scope)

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
    return BrokerSnapshot(
        "cqg-sync-1",
        scope,
        100,
        200,
        frozenset(SnapshotPart),
        account=AccountSnapshot(100_000, 99_500, 200, 201, scope),
        positions=(PositionSnapshot("NQM6", 0, 200, 201, scope),),
        execution_final_through_ns=200,
    )


def test_submission_uses_exact_account_contract_units_and_price_scale(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("cqg_webapi", "42")
    client = FakeCQGClient()
    adapter = CQGWebAPIAdapter(
        client,
        running_loop,
        scope,
        (CQGInstrument("NQM6", 7912, Decimal("0.25"), 2),),
    )
    client.snapshot = _snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    intent = OrderIntent("client-1", "NQM6", Side.SELL, OrderKind.LIMIT, 3, 19999, 10, scope=scope)

    assert adapter.submit(intent) == "cqg-order-1"
    assert client.requests == [
        (42, 7912, "client-1", Side.SELL, 6, OrderKind.LIMIT, Decimal("4999.75"))
    ]


def test_submission_requires_cqg_reconciliation_and_exact_account(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("cqg_webapi", "42")
    client = FakeCQGClient()
    adapter = CQGWebAPIAdapter(
        client,
        running_loop,
        scope,
        (CQGInstrument("NQM6", 7912, Decimal("0.25"), 1),),
    )
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    with pytest.raises(BrokerError, match="reconciled"):
        adapter.submit(intent)
    with pytest.raises(BrokerError):
        adapter.submit(replace(intent, scope=replace(scope, account_id="43")))
    assert client.requests == []


def test_adapter_respects_native_client_reconciliation_capabilities(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    client = FakeCQGClient()
    client.supports_reconciliation = False
    client.supports_execution_finality = False
    client.supports_quotes = False
    client.supported_order_kinds = frozenset({OrderKind.MARKET})
    adapter = CQGWebAPIAdapter(
        client,
        running_loop,
        BrokerScope("cqg_webapi", "42"),
        (CQGInstrument("NQM6", 7912, Decimal("0.25"), 1),),
    )
    assert adapter.supports_reconciliation is False
    assert adapter.supports_execution_finality is False
    assert adapter.supports_quotes is False
    assert adapter.supported_order_kinds == frozenset({OrderKind.MARKET})


def test_adapter_fails_closed_when_client_capabilities_are_undeclared(
    running_loop: asyncio.AbstractEventLoop, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (
        "supports_quotes",
        "supports_reconciliation",
        "supports_execution_finality",
        "supported_order_kinds",
    ):
        monkeypatch.delattr(FakeCQGClient, name)
    scope = BrokerScope("cqg_webapi", "42")

    adapter = CQGWebAPIAdapter(
        FakeCQGClient(),
        running_loop,
        scope,
        (CQGInstrument("NQM6", 7912, Decimal("0.25"), 1),),
    )

    assert adapter.supports_quotes is False
    assert adapter.supports_reconciliation is False
    assert adapter.supports_execution_finality is False
    assert adapter.supported_order_kinds == frozenset()


def test_cqg_account_id_must_be_canonical_positive_integer_text(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    with pytest.raises(ValueError, match="canonical"):
        CQGWebAPIAdapter(
            FakeCQGClient(),
            running_loop,
            BrokerScope("cqg_webapi", "042"),
            (CQGInstrument("NQM6", 7912, Decimal("0.25"), 1),),
        )


def test_quote_stream_rows_are_symbol_checked_without_account_field(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("cqg_webapi", "42")
    client = FakeCQGClient()
    client.quote_rows = [MarketQuote("NQM6", 20000, 20001, 20, 21, 1)]
    adapter = CQGWebAPIAdapter(
        client,
        running_loop,
        scope,
        (CQGInstrument("NQM6", 7912, Decimal("0.25"), 1),),
    )

    assert adapter.poll_quotes() == client.quote_rows
