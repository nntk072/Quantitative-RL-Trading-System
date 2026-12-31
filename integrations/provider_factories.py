"""Exact-key composition root for injected native broker clients and adapters."""

from __future__ import annotations

import asyncio
import inspect
import math
from collections.abc import Callable, Mapping
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import suppress
from typing import Any, Protocol

from live.contract.provider import BrokerProfile, ProviderKind


class ProviderFactoryRegistry(Protocol):
    """Registry interface for one factory per exact provider key."""

    def register(
        self,
        provider_id: ProviderKind,
        factory: Callable[[BrokerProfile, Mapping[str, str]], Any],
    ) -> None:
        """Register a builder that accepts a validated profile and resolved secrets.

        Args:
            provider_id: Exact provider identifier used for profile dispatch.
            factory: Builder that returns the matching broker adapter.
        """
        ...


def _validate_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Require a running provider loop on a different thread from this caller.

    Args:
        loop: Event loop that owns asynchronous native-client operations.

    Raises:
        RuntimeError: If the loop is stopped, closed, or owned by this thread.
    """
    if not loop.is_running() or loop.is_closed():
        raise RuntimeError("provider event loop must be running")
    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        running_loop = None
    if running_loop is loop:
        raise RuntimeError("provider factory cannot block its own event-loop thread")


def _submit(loop: asyncio.AbstractEventLoop, factory: Callable[[], Any], timeout: float) -> Any:
    """Run one coroutine factory on a distinct, already-running provider loop.

    Args:
        loop: Asyncio event loop driving provider I/O.
        factory: Value for ``factory`` (Callable[[], Any]).
        timeout: Operation timeout in seconds.

    Returns:
        Result value (Any).
    """
    _validate_loop(loop)

    async def invoke() -> Any:
        """Call the factory on the provider loop and await asynchronous results.

        Returns:
            Result value (Any).
        """
        value = factory()
        return await value if inspect.isawaitable(value) else value

    future = asyncio.run_coroutine_threadsafe(invoke(), loop)
    try:
        return future.result(timeout)
    except FutureTimeout as exc:
        future.cancel()
        raise RuntimeError("provider connection timed out") from exc


def _close_on_loop(loop: asyncio.AbstractEventLoop, client: Any, timeout: float) -> None:
    """Attempt best-effort client cleanup on its owning loop after composition fails.

    Args:
        loop: Asyncio event loop driving provider I/O.
        client: Underlying provider transport or SDK client.
        timeout: Operation timeout in seconds.
    """
    close = getattr(client, "close", None)
    if not callable(close):
        return
    with suppress(Exception):
        _submit(loop, close, timeout)


def register_native_provider_factories(
    registry: ProviderFactoryRegistry,
    provider_loop: asyncio.AbstractEventLoop,
    *,
    ibkr_sdk_module: Any = None,
    ibkr_factory: Callable[[BrokerProfile, Mapping[str, str]], Any] | None = None,
    rithmic_factory: Callable[[BrokerProfile, Mapping[str, str]], Any] | None = None,
    tradovate_transport_factory: Callable[..., Any] | None = None,
    tradovate_factory: Callable[[BrokerProfile, Mapping[str, str]], Any] | None = None,
    cqg_factory: Callable[[BrokerProfile, Mapping[str, str]], Any] | None = None,
    mt5_api_factory: Callable[[BrokerProfile, Mapping[str, str]], Any] | None = None,
    cqg_sdk_module: str | None = None,
    cqg_socket_factory: Callable[[BrokerProfile, Mapping[str, str]], Any] | None = None,
    timeout: float = 20.0,
) -> None:
    """Register fail-closed provider factories around exact native client bindings.

    Async connection and close operations run on ``provider_loop``. Provider-specific
    SDK and transport seams can be injected for synthetic tests; the default keys have
    no fallback across providers.

    Args:
        registry: Registry receiving one factory for each supported provider key.
        provider_loop: Running loop on which asynchronous native clients are owned.
        ibkr_sdk_module: Optional imported IBKR SDK module for offline composition tests.
        ibkr_factory: Optional IBKR native-client seam.
        rithmic_factory: Optional Rithmic native-client seam.
        tradovate_transport_factory: Optional HTTP/WebSocket transport seam.
        tradovate_factory: Optional Tradovate native-client seam.
        cqg_factory: Optional CQG native-client seam.
        mt5_api_factory: Optional MT5 API module seam.
        cqg_sdk_module: Deployment module containing the generated CQG protobuf API.
        cqg_socket_factory: Optional CQG WSS socket seam, sync or async.
        timeout: Positive seconds allowed for connect and close operations.

    Raises:
        ValueError: If ``timeout`` is not positive and finite.
    """
    if (
        not isinstance(timeout, (int, float))
        or isinstance(timeout, bool)
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("provider factory timeout must be positive")

    def factory(provider: str) -> Callable[[BrokerProfile, Mapping[str, str]], Any]:
        """Create the exact provider-key closure used by the shared registry.

        Args:
            provider: Value for ``provider`` (str).

        Returns:
            Result value (Callable[[BrokerProfile, Mapping[str, str]], Any]).
        """

        def build(profile: BrokerProfile, credentials: Mapping[str, str]) -> Any:
            """Validate key agreement, connect one client, and wrap its adapter.

            Args:
                profile: Validated account and provider profile.
                credentials: Value for ``credentials`` (Mapping[str, str]).

            Returns:
                Result value (Any).
            """
            _validate_loop(provider_loop)
            if profile.provider_id != provider:
                raise ValueError("provider factory/profile key mismatch")
            client: Any = None
            try:
                if provider == ProviderKind.MT5_TERMINAL:
                    from integrations.mt5.native_api import create_mt5_adapter_from_profile

                    if mt5_api_factory is not None:
                        client = mt5_api_factory(profile, credentials)
                        from integrations.mt5.live_adapter import Mt5BrokerAdapter

                        return Mt5BrokerAdapter.from_profile(client, profile)
                    return create_mt5_adapter_from_profile(profile, credentials)
                if provider == ProviderKind.IBKR:
                    from integrations.ibkr.adapter import IbkrAdapter
                    from integrations.ibkr.native_client import IbAsyncNativeClient

                    connector = ibkr_factory or (
                        lambda p, c: IbAsyncNativeClient.connect(p, sdk_module=ibkr_sdk_module)
                    )
                    client = _submit(
                        provider_loop, lambda: connector(profile, credentials), timeout
                    )
                    return IbkrAdapter.from_profile(client, provider_loop, profile, timeout=timeout)
                if provider == ProviderKind.RITHMIC:
                    from integrations.rithmic.live_adapter import RithmicAdapter
                    from integrations.rithmic.native_client import NativeRithmicClient

                    connector = rithmic_factory or (
                        lambda p, c: NativeRithmicClient.connect_profile(p, dict(c))
                    )
                    client = _submit(
                        provider_loop, lambda: connector(profile, credentials), timeout
                    )
                    return RithmicAdapter.from_profile(
                        client, provider_loop, profile, timeout=timeout
                    )
                if provider == ProviderKind.TRADOVATE:
                    from integrations.tradovate.adapter import TradovateAdapter
                    from integrations.tradovate.native_client import TradovateNativeClient

                    connector = tradovate_factory or (
                        lambda p, c: TradovateNativeClient.connect(
                            p, dict(c), transport_factory=tradovate_transport_factory
                        )
                    )
                    client = _submit(
                        provider_loop, lambda: connector(profile, credentials), timeout
                    )
                    return TradovateAdapter.from_profile(
                        client, provider_loop, profile, timeout=timeout
                    )
                if provider == ProviderKind.CQG_WEBAPI:
                    from integrations.cqg_webapi.adapter import CQGWebAPIAdapter
                    from integrations.cqg_webapi.native_client import CQGNativeClient

                    def connect_cqg() -> Any:
                        """Compose CQG through its generated module and selected socket seam.

                        Returns:
                            Result value (Any).
                        """
                        if cqg_factory is not None:
                            return cqg_factory(profile, credentials)
                        if not cqg_sdk_module:
                            raise RuntimeError("CQG generated SDK module is required")
                        if cqg_socket_factory is None:
                            return CQGNativeClient.connect_profile(
                                profile, dict(credentials), sdk_module=cqg_sdk_module
                            )
                        socket = cqg_socket_factory(profile, credentials)
                        if inspect.isawaitable(socket):

                            async def connect_socket() -> Any:
                                """Await the injected socket and close it if CQG login fails.

                                Returns:
                                    Result value (Any).
                                """
                                opened = await socket
                                try:
                                    return await CQGNativeClient.connect_profile(
                                        profile,
                                        dict(credentials),
                                        sdk_module=cqg_sdk_module,
                                        socket=opened,
                                    )
                                except Exception:
                                    close = getattr(opened, "close", None)
                                    if callable(close):
                                        result = close()
                                        if inspect.isawaitable(result):
                                            await result
                                    raise

                            return connect_socket()

                        async def connect_sync_socket() -> Any:
                            """Connect the native CQG client over a synchronous socket factory.

                            Returns:
                                Result value (Any).
                            """
                            try:
                                return await CQGNativeClient.connect_profile(
                                    profile,
                                    dict(credentials),
                                    sdk_module=cqg_sdk_module,
                                    socket=socket,
                                )
                            except Exception:
                                close = getattr(socket, "close", None)
                                if callable(close):
                                    result = close()
                                    if inspect.isawaitable(result):
                                        await result
                                raise

                        return connect_sync_socket()

                    client = _submit(provider_loop, connect_cqg, timeout)
                    return CQGWebAPIAdapter.from_profile(
                        client, provider_loop, profile, timeout=timeout
                    )
                raise ValueError("unknown provider key")
            except Exception:
                if client is not None:
                    if provider == ProviderKind.MT5_TERMINAL:
                        shutdown = getattr(client, "shutdown", None)
                        if callable(shutdown):
                            shutdown()
                    else:
                        _close_on_loop(provider_loop, client, timeout)
                raise

        return build

    for key in (
        ProviderKind.IBKR,
        ProviderKind.RITHMIC,
        ProviderKind.TRADOVATE,
        ProviderKind.CQG_WEBAPI,
        ProviderKind.MT5_TERMINAL,
    ):
        registry.register(key, factory(key))
