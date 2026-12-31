"""Concrete asynchronous HTTP and WebSocket I/O for Tradovate."""

from __future__ import annotations

from typing import Any


class TradovateTransport:
    """Own one aiohttp session and expose the native client's transport contract."""

    def __init__(self, *, profile: Any | None = None) -> None:
        """Create a lazily imported HTTP session for one profile connection.

        Args:
            profile: Accepted for factory compatibility; endpoint routing belongs to the client.

        Raises:
            RuntimeError: If the optional ``aiohttp`` dependency is not installed.
        """
        del profile  # accepted for transport_factory compatibility
        try:
            import aiohttp  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Tradovate transport requires aiohttp") from exc
        self._session = aiohttp.ClientSession()
        self._closed = False
        self._token: str | None = None

    async def request(
        self,
        method: str,
        url: str,
        *,
        json: Any = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        """Send one non-redirecting HTTP request and decode its JSON response.

        Args:
            method: HTTP method, normalized to uppercase before dispatch.
            url: HTTPS endpoint selected and validated by the native client.
            json: Optional JSON request body.
            headers: Explicit request headers; an acquired access token is added when present.

        Returns:
            The decoded JSON response body.

        Raises:
            RuntimeError: If the transport has already been closed.
        """
        if self._closed:
            raise RuntimeError("Tradovate transport is closed")
        request_headers = dict(headers or {})
        if self._token is not None:
            request_headers.setdefault("Authorization", f"Bearer {self._token}")
        async with self._session.request(
            method.upper(), url, json=json, headers=request_headers, allow_redirects=False
        ) as response:
            response.raise_for_status()
            return await response.json()

    async def websocket(self, url: str, token: str) -> Any:
        """Open the configured WSS endpoint after checking the access-token shape.

        The native client sends Tradovate's protocol authorization frame after the
        WebSocket opens; the token is retained for later HTTP calls.

        Args:
            url: Provider endpoint URL.
            token: Bearer or session authentication token.

        Returns:
            Result value (Any).
        """
        if self._closed:
            raise RuntimeError("Tradovate transport is closed")
        if not isinstance(token, str) or not token.strip():
            raise ValueError("Tradovate access token is malformed")
        try:
            import websockets
        except ImportError as exc:
            raise RuntimeError("Tradovate transport requires websockets") from exc
        self._token = token
        # Tradovate's SockJS-derived protocol authorizes with a WS endpoint
        # request after the open frame; the native client sends that request.
        return await websockets.connect(url)

    async def close(self) -> None:
        """Close the owned HTTP session once; repeated calls are harmless."""
        if self._closed:
            return
        self._closed = True
        await self._session.close()
