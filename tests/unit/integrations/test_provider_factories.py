"""Synthetic tests for provider factory registration and loop bridging."""

import asyncio
import threading
from typing import Any

import pytest

from integrations.cqg_webapi.adapter import CQGWebAPIAdapter
from integrations.ibkr.adapter import IbkrAdapter
from integrations.mt5.live_adapter import Mt5BrokerAdapter
from integrations.provider_factories import _submit, register_native_provider_factories
from integrations.rithmic.live_adapter import RithmicAdapter
from integrations.tradovate.adapter import TradovateAdapter
from live.contract.value_objects import OrderKind


class CapturingRegistry:
    def __init__(self) -> None:
        self.factories: dict[str, Any] = {}

    def register(self, key: str, factory: Any) -> None:
        self.factories[str(key)] = factory


def _running_loop() -> tuple[asyncio.AbstractEventLoop, threading.Thread]:
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    return loop, thread


def test_registration_uses_only_exact_provider_keys() -> None:
    registry = CapturingRegistry()
    loop, thread = _running_loop()
    try:
        register_native_provider_factories(registry, loop)
        assert set(registry.factories) == {
            "ibkr",
            "rithmic",
            "tradovate",
            "cqg_webapi",
            "mt5_terminal",
        }
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)
        loop.close()


def test_adapter_open_and_unsupported_capabilities_are_explicit() -> None:
    for adapter_type in (
        IbkrAdapter,
        RithmicAdapter,
        TradovateAdapter,
        CQGWebAPIAdapter,
        Mt5BrokerAdapter,
    ):
        assert adapter_type.supports_reduce_only is False
        assert adapter_type.supports_protection is False
    assert IbkrAdapter.supported_order_kinds == frozenset({OrderKind.MARKET, OrderKind.LIMIT})
    assert RithmicAdapter.supported_order_kinds == frozenset({OrderKind.MARKET, OrderKind.LIMIT})
    assert TradovateAdapter.supported_order_kinds == frozenset({OrderKind.MARKET, OrderKind.LIMIT})
    assert CQGWebAPIAdapter.supported_order_kinds == frozenset({OrderKind.MARKET, OrderKind.LIMIT})
    assert Mt5BrokerAdapter.supported_order_kinds == frozenset({OrderKind.MARKET, OrderKind.LIMIT})


def test_async_connector_runs_on_provider_loop_thread() -> None:
    loop, thread = _running_loop()
    try:

        async def connector() -> tuple[int, str]:
            return threading.get_ident(), "connected"

        thread_id, result = _submit(loop, connector, 2.0)
        assert thread_id == thread.ident
        assert result == "connected"
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)
        loop.close()


def test_stopped_and_same_thread_loops_fail_closed() -> None:
    stopped = asyncio.new_event_loop()
    with pytest.raises(RuntimeError, match="running"):
        _submit(stopped, lambda: None, 1.0)
    stopped.close()

    loop, thread = _running_loop()
    try:

        async def same_thread() -> str:
            try:
                _submit(loop, lambda: None, 1.0)
            except RuntimeError as exc:
                return str(exc)
            raise AssertionError("same-loop submit unexpectedly succeeded")

        result = asyncio.run_coroutine_threadsafe(same_thread(), loop).result(2.0)
        assert "own event-loop thread" in result
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)
        loop.close()
