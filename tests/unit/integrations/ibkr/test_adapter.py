"""Deterministic tests for the normalized IBKR adapter boundary."""

import asyncio
import threading
from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import cast

import pytest

from integrations.ibkr.adapter import IbkrAdapter, IbkrMapping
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


class FakeClient:
    sent: list[OrderIntent]
    cancelled: list[str]
    positions: list[PositionSnapshot]
    account: AccountSnapshot | None
    closed: bool
    position_calls: int
    close_block: asyncio.Event
    snapshot: BrokerSnapshot | None
    fail_submit: bool

    def __init__(self) -> None:
        self.sent = []
        self.cancelled = []
        self.closed = False
        self.positions = []
        self.account = None
        self.position_calls = 0
        self.close_block = asyncio.Event()
        self.snapshot = None
        self.fail_submit = False

    async def submit_intent(self, intent: OrderIntent) -> str:
        if self.fail_submit:
            raise RuntimeError("synthetic ambiguous submit")
        self.sent.append(intent)
        return "order-1"

    async def cancel_order(self, order_id: str) -> None:
        self.cancelled.append(order_id)

    async def positions_snapshot(self) -> list[PositionSnapshot]:
        self.position_calls += 1
        return self.positions

    async def account_snapshot(self) -> AccountSnapshot:
        assert self.account is not None
        return self.account

    async def reconciliation_snapshot(
        self, scope: BrokerScope, history_from_ns: int, as_of_ns: int
    ) -> BrokerSnapshot:
        assert self.snapshot is not None
        return self.snapshot

    async def close(self) -> None:
        await self.close_block.wait()
        self.closed = True


@pytest.fixture
def running() -> Iterator[asyncio.AbstractEventLoop]:
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        yield loop
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)
        loop.close()


def test_submit_ack_is_not_fill_and_duplicate_execution_is_deduplicated(
    running: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("ibkr", "DU123")
    client = FakeClient()
    adapter = IbkrAdapter(
        client, running, IbkrMapping(scope, 0.25, symbol="ES"), clock_ns=lambda: 99
    )
    intent = OrderIntent("c1", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    client.snapshot = _complete_snapshot(scope, 1, 2)
    assert adapter.reconciliation_snapshot(1, 2) == client.snapshot
    assert adapter.submit(intent) == "order-1"
    assert adapter.poll_executions() == []
    execution = Execution("exec-1", "order-1", "c1", Side.BUY, 1, 20000, 11, 12, 1, scope, "ES")
    adapter.on_execution(execution)
    adapter.on_execution(execution)
    assert adapter.poll_executions() == [execution]


def test_adapter_fails_closed_when_client_capabilities_are_undeclared(
    running: asyncio.AbstractEventLoop,
) -> None:
    adapter = IbkrAdapter(
        FakeClient(), running, IbkrMapping(BrokerScope("ibkr", "DU123"), 0.25, "ES")
    )

    assert adapter.supports_quotes is False
    assert adapter.supports_reconciliation is False
    assert adapter.supports_execution_finality is False


def test_submission_requires_reconciliation_and_reconnect_resets_readiness(
    running: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("ibkr", "DU123")
    client = FakeClient()
    client.snapshot = _complete_snapshot(scope, 1, 2)
    adapter = IbkrAdapter(client, running, IbkrMapping(scope, 0.25, "ES"))
    intent = OrderIntent("c1", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)

    with pytest.raises(BrokerError, match="must be reconciled"):
        adapter.submit(intent)
    assert client.sent == []

    adapter.reconciliation_snapshot(1, 2)
    assert adapter.submit(intent) == "order-1"
    adapter.on_disconnect()
    adapter.on_reconnect()

    with pytest.raises(BrokerError, match="must be reconciled"):
        adapter.submit(intent)
    assert len(client.sent) == 1


def test_ambiguous_submission_requires_reconciliation_before_retry(
    running: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("ibkr", "DU123")
    client = FakeClient()
    client.snapshot = _complete_snapshot(scope, 1, 2)
    adapter = IbkrAdapter(client, running, IbkrMapping(scope, 0.25, "ES"))
    intent = OrderIntent("c1", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    adapter.reconciliation_snapshot(1, 2)
    client.fail_submit = True

    with pytest.raises(BrokerError, match="synthetic ambiguous submit"):
        adapter.submit(intent)
    client.fail_submit = False
    with pytest.raises(BrokerError, match="must be reconciled"):
        adapter.submit(intent)
    assert client.sent == []


def test_submit_rejects_symbol_mismatch_before_client_call(
    running: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("ibkr", "DU123")
    client = FakeClient()
    adapter = IbkrAdapter(client, running, IbkrMapping(scope, 0.25, "ES"))
    wrong = OrderIntent("c1", "NQ", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    with pytest.raises(BrokerError):
        adapter.submit(wrong)
    assert client.sent == []


def test_adapter_routes_multiple_profile_instruments_for_one_account(
    running: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("ibkr", "DU123")
    client = FakeClient()
    adapter = IbkrAdapter(
        client,
        running,
        (
            IbkrMapping(scope, 0.25, "ESM7"),
            IbkrMapping(scope, 0.25, "NQM7"),
        ),
    )
    intent = OrderIntent("c1", "NQM7", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    client.snapshot = _complete_snapshot(scope, 1, 2)
    adapter.reconciliation_snapshot(1, 2)

    assert adapter.submit(intent) == "order-1"
    assert client.sent == [intent]
    quote = MarketQuote("NQM7", 100, 101, 1, 2, 1)
    adapter.on_quote(quote)
    assert adapter.poll_quotes() == [quote]


def test_adapter_rejects_mapping_sets_that_mix_account_scopes(
    running: asyncio.AbstractEventLoop,
) -> None:
    mappings = (
        IbkrMapping(BrokerScope("ibkr", "DU123"), 0.25, "ESM7"),
        IbkrMapping(BrokerScope("ibkr", "DU456"), 0.25, "NQM7"),
    )

    with pytest.raises(ValueError, match="one account scope"):
        IbkrAdapter(FakeClient(), running, mappings)


def test_execution_symbol_mismatch_and_unattributed_missing_symbol_rejected(
    running: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("ibkr", "DU123")
    adapter = IbkrAdapter(FakeClient(), running, IbkrMapping(scope, 0.25, "ES"))
    wrong = Execution("wrong", "order", None, Side.BUY, 1, 20000, 1, 2, 1, scope, "NQ")
    with pytest.raises(BrokerError):
        adapter.on_execution(wrong)
    adapter.on_reconnect()
    # Neither broker nor client order ID is known to this adapter; do not infer ES.
    unattributed = Execution(
        "missing",
        "unknown-broker-order",
        "unknown-client-order",
        Side.BUY,
        1,
        20000,
        1,
        2,
        2,
        scope,
    )
    with pytest.raises(BrokerError):
        adapter.on_execution(unattributed)
    assert adapter.poll_executions() == []


def _complete_snapshot(scope: BrokerScope, start: int = 100, end: int = 200) -> BrokerSnapshot:
    account = AccountSnapshot(10_000, 10_000, end, end, scope)
    return BrokerSnapshot(
        request_id="snapshot-1",
        scope=scope,
        history_from_ns=start,
        as_of_ns=end,
        complete=frozenset(SnapshotPart),
        account=account,
        execution_final_through_ns=end,
    )


def test_reconciliation_snapshot_returns_complete_exact_requested_window(
    running: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("ibkr", "DU123")
    client = FakeClient()
    client.snapshot = _complete_snapshot(scope, 1, 2)
    adapter = IbkrAdapter(client, running, IbkrMapping(scope, 0.25, "ES"))

    assert adapter.reconciliation_snapshot(1, 2) == client.snapshot


@pytest.mark.parametrize(
    "snapshot",
    [
        replace(_complete_snapshot(BrokerScope("ibkr", "other"))),
        replace(_complete_snapshot(BrokerScope("ibkr", "DU123")), history_from_ns=99),
        replace(_complete_snapshot(BrokerScope("ibkr", "DU123")), as_of_ns=201),
        replace(
            _complete_snapshot(BrokerScope("ibkr", "DU123")),
            complete=frozenset({SnapshotPart.ACCOUNT}),
        ),
        replace(
            _complete_snapshot(BrokerScope("ibkr", "DU123")),
            execution_final_through_ns=None,
        ),
        replace(
            _complete_snapshot(BrokerScope("ibkr", "DU123")),
            positions=(cast(PositionSnapshot, object()),),
        ),
    ],
)
def test_reconciliation_snapshot_rejects_mismatched_or_incomplete_evidence(
    running: asyncio.AbstractEventLoop, snapshot: BrokerSnapshot
) -> None:
    scope = BrokerScope("ibkr", "DU123")
    client = FakeClient()
    client.snapshot = snapshot
    adapter = IbkrAdapter(client, running, IbkrMapping(scope, 0.25, "ES"))

    with pytest.raises(BrokerError):
        adapter.reconciliation_snapshot(100, 200)


def test_reconciliation_snapshot_fails_closed_without_client_capability(
    running: asyncio.AbstractEventLoop,
) -> None:
    adapter = IbkrAdapter(object(), running, IbkrMapping(BrokerScope("ibkr", "DU"), 0.25, "ES"))  # type: ignore[arg-type]
    with pytest.raises(BrokerError, match="does not support"):
        adapter.reconciliation_snapshot(100, 200)


@pytest.mark.parametrize(
    "snapshot",
    [
        replace(_complete_snapshot(BrokerScope("ibkr", "DU123"), 1, 2), history_from_ns=True),
        replace(_complete_snapshot(BrokerScope("ibkr", "DU123"), 0, 1), as_of_ns=True),
        replace(_complete_snapshot(BrokerScope("ibkr", "DU123"), 1, 2), request_id="  "),
        replace(
            _complete_snapshot(BrokerScope("ibkr", "DU123"), 0, 1),
            execution_final_through_ns=True,
        ),
        replace(
            _complete_snapshot(BrokerScope("ibkr", "DU123"), 0, 1),
            account=AccountSnapshot(10_000, 10_000, True, 1, BrokerScope("ibkr", "DU123")),
        ),
    ],
)
def test_reconciliation_snapshot_rejects_bool_window_and_empty_request_id(
    running: asyncio.AbstractEventLoop, snapshot: BrokerSnapshot
) -> None:
    scope = BrokerScope("ibkr", "DU123")
    client = FakeClient()
    client.snapshot = snapshot
    adapter = IbkrAdapter(client, running, IbkrMapping(scope, 0.25, "ES"))
    requested_window = (0, 1) if snapshot.history_from_ns == 0 else (1, 2)

    with pytest.raises(BrokerError):
        adapter.reconciliation_snapshot(*requested_window)


@pytest.mark.parametrize("history_from_ns,as_of_ns", [(True, 2), (1, True)])
def test_reconciliation_snapshot_rejects_bool_requested_window(
    running: asyncio.AbstractEventLoop, history_from_ns: int, as_of_ns: int
) -> None:
    adapter = IbkrAdapter(
        FakeClient(), running, IbkrMapping(BrokerScope("ibkr", "DU123"), 0.25, "ES")
    )
    with pytest.raises(BrokerError, match="window is invalid"):
        adapter.reconciliation_snapshot(history_from_ns, as_of_ns)


def test_scope_integer_mapping_cancel_disconnect_and_shutdown(
    running: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("ibkr", "DU123")
    mapping = IbkrMapping(scope, 0.25, "ES", 2)
    assert mapping.price_to_ticks(5000.25) == 20001
    assert mapping.quantity_to_lots(4) == 2
    with pytest.raises(BrokerError):
        mapping.price_to_ticks(5000.1)
    client = FakeClient()
    adapter = IbkrAdapter(client, running, mapping)
    wrong = OrderIntent("c1", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10)
    with pytest.raises(BrokerError):
        adapter.submit(wrong)
    adapter.cancel("order-1")
    assert client.cancelled == ["order-1"]
    adapter.on_disconnect()
    with pytest.raises(BrokerError):
        adapter.cancel("order-1")
    adapter.on_reconnect()
    client.close_block.set()
    adapter.close()
    assert client.closed


def test_synchronous_adapter_refuses_loop_thread_use(
    running: asyncio.AbstractEventLoop,
) -> None:
    client = FakeClient()
    adapter = IbkrAdapter(client, running, IbkrMapping(BrokerScope("ibkr", "DU"), 0.25, "ES"))
    result = asyncio.run_coroutine_threadsafe(_invoke_on_loop(adapter, client), running).result(2)
    assert result == "blocked"


def test_full_scope_and_symbol_are_enforced(running: asyncio.AbstractEventLoop) -> None:
    scope = BrokerScope("ibkr", "DU")
    client = FakeClient()
    adapter = IbkrAdapter(client, running, IbkrMapping(scope, 0.25, symbol="ES"))
    bad_scope = BrokerScope("other", "DU")
    report = BrokerOrderReport("o", "c", "Submitted", "", 1, 2, 1, bad_scope)
    execution = Execution("x", "o", "c", Side.BUY, 1, 1, 1, 2, 1, bad_scope, "ES")
    with pytest.raises(BrokerError):
        adapter.on_report(report)
    adapter.on_reconnect()
    with pytest.raises(BrokerError):
        adapter.on_execution(execution)
    adapter.on_reconnect()
    with pytest.raises(BrokerError):
        adapter.on_quote(MarketQuote("NQ", 1, 2, 1, 2, 1))
    client.positions = [PositionSnapshot("ES", 1, 1, 2, bad_scope)]
    adapter.on_reconnect()
    with pytest.raises(BrokerError):
        adapter.positions()
    client.account = AccountSnapshot(100, 100, 1, 2, bad_scope)
    adapter.on_reconnect()
    with pytest.raises(BrokerError):
        adapter.account()


def test_callback_overflow_fails_closed_and_dedupe_uses_full_scope(
    running: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("ibkr", "DU")
    adapter = IbkrAdapter(FakeClient(), running, IbkrMapping(scope, 0.25, "ES"), max_pending=1)
    first = Execution("same", "o1", None, Side.BUY, 1, 10, 1, 2, 1, scope, "ES")
    other_venue = Execution(
        "same", "o2", None, Side.BUY, 1, 10, 1, 2, 1, BrokerScope("other", "DU"), "ES"
    )
    adapter.on_execution(first)
    with pytest.raises(BrokerError):
        adapter.on_execution(other_venue)
    adapter.on_reconnect()
    with pytest.raises(BrokerError):
        adapter.on_execution(
            Execution("different", "o", None, Side.BUY, 1, 10, 1, 2, 1, scope, "ES")
        )
    with pytest.raises(BrokerError):
        adapter.cancel("o")


def test_dedupe_cache_is_a_bounded_recent_window(running: asyncio.AbstractEventLoop) -> None:
    scope = BrokerScope("ibkr", "DU")
    adapter = IbkrAdapter(FakeClient(), running, IbkrMapping(scope, 0.25, "ES"), max_pending=1)
    first = Execution("first", "o1", None, Side.BUY, 1, 10, 1, 2, 1, scope, "ES")
    second = Execution("second", "o2", None, Side.BUY, 1, 10, 1, 2, 2, scope, "ES")
    adapter.on_execution(first)
    drained_first = adapter.poll_executions()
    assert len(drained_first) == 1 and drained_first[0].execution_id == first.execution_id
    assert drained_first[0].symbol == "ES"
    adapter.on_execution(second)
    drained_second = adapter.poll_executions()
    assert len(drained_second) == 1 and drained_second[0].execution_id == second.execution_id
    assert drained_second[0].symbol == "ES"
    # The first key aged out of the bounded cache; durable OMS dedupe is authoritative.
    adapter.on_execution(first)
    drained_again = adapter.poll_executions()
    assert len(drained_again) == 1 and drained_again[0].execution_id == first.execution_id


def test_mapping_validation_and_close_latches_before_waiting(
    running: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("ibkr", "DU")
    mapping_constructor = cast(Callable[..., IbkrMapping], IbkrMapping)
    with pytest.raises(TypeError):
        mapping_constructor(scope, 0.25)
    with pytest.raises(ValueError):
        IbkrMapping(scope, 0.25, " ")
    for tick in (0, -1, float("nan"), float("inf")):
        with pytest.raises(BrokerError):
            IbkrMapping(scope, tick, "ES").price_to_ticks(1)
    with pytest.raises(BrokerError):
        IbkrMapping(scope, 0.25, "ES", 0).quantity_to_lots(1)
    for quantity in (0, -1, float("nan"), float("inf")):
        with pytest.raises(BrokerError):
            IbkrMapping(scope, 0.25, "ES").quantity_to_lots(quantity)
    with pytest.raises(BrokerError):
        IbkrMapping(scope, 1e-300, "ES").price_to_ticks(1e300)
    with pytest.raises(BrokerError):
        IbkrMapping(scope, 0.25, "ES").quantity_to_lots(1e300)
    client = FakeClient()
    adapter = IbkrAdapter(client, running, IbkrMapping(scope, 0.25, "ES"), timeout=0.02)
    with pytest.raises(BrokerError):
        adapter.close()
    client.close_block.set()
    with pytest.raises(BrokerError):
        adapter.cancel("o")


async def _invoke_on_loop(adapter: IbkrAdapter, client: FakeClient) -> str:
    try:
        adapter.positions()
    except (ValueError, BrokerError):
        return "blocked" if client.position_calls == 0 else "called"
    return "unexpected"
