from __future__ import annotations

import asyncio
import sys
from types import ModuleType
from typing import Any

import pytest

from integrations.tradovate.transport import TradovateTransport


class _Response:
    def __init__(self) -> None:
        self.raised = False

    async def __aenter__(self) -> _Response:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    def raise_for_status(self) -> None:
        self.raised = True

    async def json(self) -> dict[str, str]:
        return {"ok": "yes"}


class _Session:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.closed = 0

    def request(self, *args: Any, **kwargs: Any) -> _Response:
        self.calls.append((*args, kwargs))
        return _Response()

    async def close(self) -> None:
        self.closed += 1


def test_transport_http_uses_json_and_bearer_after_websocket_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _Session()
    aiohttp = ModuleType("aiohttp")
    aiohttp.ClientSession = lambda: session  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "aiohttp", aiohttp)
    ws_module = ModuleType("websockets")
    ws_module.connect = lambda url: _connected(url)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "websockets", ws_module)

    async def scenario() -> None:
        transport = TradovateTransport(profile=object())
        ws = await transport.websocket("wss://example.test/v1/websocket", "secret")
        assert ws == "wss://example.test/v1/websocket"
        result = await transport.request("post", "https://example.test/path", json={"a": 1})

        assert result == {"ok": "yes"}
        assert session.calls == [
            (
                "POST",
                "https://example.test/path",
                {
                    "json": {"a": 1},
                    "headers": {"Authorization": "Bearer secret"},
                    "allow_redirects": False,
                },
            )
        ]
        await transport.close()

    asyncio.run(scenario())


async def _connected(url: str) -> str:
    return url


def test_transport_close_is_idempotent_and_blocks_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _Session()
    aiohttp = ModuleType("aiohttp")
    aiohttp.ClientSession = lambda: session  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "aiohttp", aiohttp)

    async def scenario() -> None:
        transport = TradovateTransport()

        await transport.close()
        await transport.close()

        assert session.closed == 1
        with pytest.raises(RuntimeError, match="closed"):
            await transport.request("GET", "https://example.test")

    asyncio.run(scenario())
