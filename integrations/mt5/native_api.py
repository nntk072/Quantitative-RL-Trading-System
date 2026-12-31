"""Account-bound MetaTrader 5 Python terminal transport."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from importlib import import_module
from threading import RLock
from typing import Any, Protocol

from integrations.mt5.live_adapter import Mt5BrokerAdapter
from live.contract.broker import BrokerError
from live.contract.provider import BrokerProfile, ProviderKind


class MetaTrader5Module(Protocol):
    """Vendor API surface needed by the generic terminal broker adapter."""

    def initialize(self, *args: object, **kwargs: object) -> bool:
        """Initialize a terminal session for one exact account.

        Args:
            *args: Positional arguments forwarded to the underlying call.
            **kwargs: Keyword arguments forwarded to the underlying call.

        Returns:
            Result value (bool).
        """
        ...

    def account_info(self) -> Any:
        """Return the active terminal account identity and balances.

        Returns:
            Result value (Any).
        """
        ...

    def symbol_info(self, symbol: str) -> Any:
        """Return terminal metadata for one provider symbol.

        Args:
            symbol: Canonical or provider instrument symbol.

        Returns:
            Result value (Any).
        """
        ...

    def symbol_info_tick(self, symbol: str) -> Any:
        """Return the latest terminal quote for one provider symbol.

        Args:
            symbol: Canonical or provider instrument symbol.

        Returns:
            Result value (Any).
        """
        ...

    def positions_get(self, **kwargs: Any) -> Any:
        """Return open positions matching provider filters.

        Args:
            **kwargs: Keyword arguments forwarded to the underlying call.

        Returns:
            Result value (Any).
        """
        ...

    def orders_get(self, **kwargs: Any) -> Any:
        """Return active orders matching provider filters.

        Args:
            **kwargs: Keyword arguments forwarded to the underlying call.

        Returns:
            Result value (Any).
        """
        ...

    def history_orders_get(self, start: Any, end: Any) -> Any:
        """Return historical orders in a provider time interval.

        Args:
            start: Value for ``start`` (Any).
            end: Value for ``end`` (Any).

        Returns:
            Result value (Any).
        """
        ...

    def history_deals_get(self, start: Any, end: Any) -> Any:
        """Return historical deals in a provider time interval.

        Args:
            start: Value for ``start`` (Any).
            end: Value for ``end`` (Any).

        Returns:
            Result value (Any).
        """
        ...

    def order_send(self, request: dict[str, Any]) -> Any:
        """Send one provider-native order request.

        Args:
            request: Value for ``request`` (dict[str, Any]).

        Returns:
            Result value (Any).
        """
        ...

    def order_check(self, request: dict[str, Any]) -> Any:
        """Check one provider-native order request.

        Args:
            request: Value for ``request`` (dict[str, Any]).

        Returns:
            Result value (Any).
        """
        ...

    def shutdown(self) -> Any:
        """Close the terminal session.

        Returns:
            Result value (Any).
        """
        ...


_TERMINAL_LOCK = RLock()
_ACTIVE_TERMINAL: MetaTrader5Terminal | None = None


class MetaTrader5Terminal:
    """Load and serialize one exact-account MetaTrader5 Python terminal session."""

    _API_METHODS = frozenset(
        {
            "initialize",
            "account_info",
            "symbol_info",
            "symbol_info_tick",
            "positions_get",
            "orders_get",
            "history_orders_get",
            "history_deals_get",
            "order_send",
            "order_check",
            "shutdown",
        }
    )

    def __init__(self, module: MetaTrader5Module, login: int, server: str) -> None:
        """Bind an initialized vendor module to its verified account identity.

        Args:
            module: Value for ``module`` (MetaTrader5Module).
            login: Numeric broker terminal login.
            server: Broker terminal server name.
        """
        self._module = module
        self._login = login
        self._server = server
        self._closed = False

    @classmethod
    def connect(
        cls,
        login: int,
        *,
        password: str,
        server: str,
        terminal_path: str | None = None,
        timeout_ms: int = 60_000,
        api_module: MetaTrader5Module | None = None,
    ) -> MetaTrader5Terminal:
        """Connect to an explicitly named account without accepting terminal defaults.

        Args:
            login: Positive numeric account login.
            password: Account password supplied by the caller's secret resolver.
            server: Exact broker server name.
            terminal_path: Optional terminal executable path.
            timeout_ms: Positive connection timeout in milliseconds.
            api_module: Injected vendor module for synthetic tests; production loads MetaTrader5.

        Returns:
            A session whose active account and server matched the requested identity.

        Raises:
            BrokerError: If the vendor API is unavailable, the session cannot initialize, or
                the terminal reports a different account.
            ValueError: If the requested identity or timeout is malformed.
        """
        global _ACTIVE_TERMINAL
        if type(login) is not int or login <= 0:
            raise ValueError("MetaTrader 5 login must be a positive integer")
        if not isinstance(password, str) or not password:
            raise ValueError("MetaTrader 5 password must be nonempty text")
        if not isinstance(server, str) or not server.strip():
            raise ValueError("MetaTrader 5 server must be nonempty")
        if terminal_path is not None and (
            not isinstance(terminal_path, str) or not terminal_path.strip()
        ):
            raise ValueError("MetaTrader 5 terminal path must be nonempty when provided")
        if type(timeout_ms) is not int or timeout_ms <= 0:
            raise ValueError("MetaTrader 5 timeout must be a positive integer")
        module = api_module
        if module is None:
            try:
                module = import_module("MetaTrader5")
            except ImportError:
                raise BrokerError("MetaTrader 5 Python package is unavailable") from None
        if any(not callable(getattr(module, name, None)) for name in cls._API_METHODS):
            raise BrokerError("MetaTrader 5 module does not implement the required terminal API")
        with _TERMINAL_LOCK:
            if _ACTIVE_TERMINAL is not None:
                raise BrokerError("MetaTrader 5 process already has a managed connection")
            arguments: dict[str, object] = {
                "login": login,
                "password": password,
                "server": server,
                "timeout": timeout_ms,
            }
            try:
                initialized = (
                    module.initialize(terminal_path, **arguments)
                    if terminal_path is not None
                    else module.initialize(**arguments)
                )
            except Exception:
                raise BrokerError("MetaTrader 5 terminal initialization failed") from None
            if initialized is not True:
                raise BrokerError("MetaTrader 5 terminal initialization failed")
            try:
                info = module.account_info()
                if (
                    info is None
                    or type(getattr(info, "login", None)) is not int
                    or info.login != login
                    or getattr(info, "server", None) != server
                ):
                    raise BrokerError("MetaTrader 5 terminal account identity does not match")
            except Exception as exc:
                with suppress(Exception):
                    module.shutdown()
                if isinstance(exc, BrokerError):
                    raise
                raise BrokerError("MetaTrader 5 account identity could not be verified") from None
            terminal = cls(module, login, server)
            _ACTIVE_TERMINAL = terminal
            return terminal

    def _invoke(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Serialize vendor calls and verify the terminal identity before each operation.

        Args:
            name: Configuration setting or field name.
            *args: Positional arguments forwarded to the underlying call.
            **kwargs: Keyword arguments forwarded to the underlying call.

        Returns:
            Result value (Any).
        """
        with _TERMINAL_LOCK:
            if self._closed or _ACTIVE_TERMINAL is not self:
                raise BrokerError("MetaTrader 5 terminal connection is unavailable")
            try:
                info = self._module.account_info()
            except Exception:
                raise BrokerError("MetaTrader 5 terminal account identity is unavailable") from None
            if (
                info is None
                or type(getattr(info, "login", None)) is not int
                or info.login != self._login
                or getattr(info, "server", None) != self._server
            ):
                raise BrokerError("MetaTrader 5 terminal account identity changed")
            if name == "account_info":
                return info
            try:
                return getattr(self._module, name)(*args, **kwargs)
            except Exception:
                raise BrokerError(f"MetaTrader 5 {name} failed") from None

    def account_info(self) -> Any:
        """Return account information after rechecking the connected identity.

        Returns:
            Result value (Any).
        """
        return self._invoke("account_info")

    def symbol_info(self, symbol: str) -> Any:
        """Return terminal metadata for one provider symbol.

        Args:
            symbol: Canonical or provider instrument symbol.

        Returns:
            Result value (Any).
        """
        return self._invoke("symbol_info", symbol)

    def symbol_info_tick(self, symbol: str) -> Any:
        """Return the latest quote for one provider symbol.

        Args:
            symbol: Canonical or provider instrument symbol.

        Returns:
            Result value (Any).
        """
        return self._invoke("symbol_info_tick", symbol)

    def positions_get(self, **kwargs: Any) -> Any:
        """Return open positions matching provider filters.

        Args:
            **kwargs: Keyword arguments forwarded to the underlying call.

        Returns:
            Result value (Any).
        """
        return self._invoke("positions_get", **kwargs)

    def orders_get(self, **kwargs: Any) -> Any:
        """Return active orders matching provider filters.

        Args:
            **kwargs: Keyword arguments forwarded to the underlying call.

        Returns:
            Result value (Any).
        """
        return self._invoke("orders_get", **kwargs)

    def history_orders_get(self, start: Any, end: Any) -> Any:
        """Return historical orders in a provider time interval.

        Args:
            start: Value for ``start`` (Any).
            end: Value for ``end`` (Any).

        Returns:
            Result value (Any).
        """
        return self._invoke("history_orders_get", start, end)

    def history_deals_get(self, start: Any, end: Any) -> Any:
        """Return historical deals in a provider time interval.

        Args:
            start: Value for ``start`` (Any).
            end: Value for ``end`` (Any).

        Returns:
            Result value (Any).
        """
        return self._invoke("history_deals_get", start, end)

    def order_send(self, request: dict[str, Any]) -> Any:
        """Send one provider-native order request after checking account identity.

        Args:
            request: Value for ``request`` (dict[str, Any]).

        Returns:
            Result value (Any).
        """
        return self._invoke("order_send", request)

    def order_check(self, request: dict[str, Any]) -> Any:
        """Check one provider-native order request after checking account identity.

        Args:
            request: Value for ``request`` (dict[str, Any]).

        Returns:
            Result value (Any).
        """
        return self._invoke("order_check", request)

    def shutdown(self) -> None:
        """Close the terminal session through the generic MT5 adapter contract."""
        self.close()

    def close(self) -> None:
        """Close the managed terminal session and release its process-wide binding."""
        global _ACTIVE_TERMINAL
        with _TERMINAL_LOCK:
            if self._closed:
                return
            try:
                self._module.shutdown()
            except Exception:
                raise BrokerError("MetaTrader 5 terminal shutdown failed") from None
            finally:
                self._closed = True
                if _ACTIVE_TERMINAL is self:
                    _ACTIVE_TERMINAL = None


def create_mt5_adapter_from_profile(
    profile: BrokerProfile,
    credentials: Mapping[str, str],
    *,
    terminal_path: str | None = None,
    connection_timeout_ms: int = 60_000,
    adapter_timeout_seconds: float = 5.0,
    api_module: MetaTrader5Module | None = None,
) -> Mt5BrokerAdapter:
    """Connect the native terminal API and bind it to a validated MT5 account profile.

    Args:
        profile: Exact enabled MT5 profile selected by the provider registry.
        credentials: Resolved secret fields supplied by the registry.
        terminal_path: Optional explicit terminal executable path.
        connection_timeout_ms: Provider connection timeout in milliseconds.
        adapter_timeout_seconds: Maximum age accepted by the generic terminal adapter.
        api_module: Injected vendor module for synthetic contract tests.

    Returns:
        A generic broker adapter bound to the exact profile account, server, and routes.

    Raises:
        BrokerError: If profile identity, credentials, terminal connection, or adapter mapping
            cannot be established.
    """
    if profile.provider_id != ProviderKind.MT5_TERMINAL:
        raise BrokerError("MetaTrader 5 factory requires an MT5 terminal profile")
    if not profile.enabled:
        raise BrokerError("MetaTrader 5 profile is disabled")
    if any(reference.field != "password" for reference in profile.credential_refs):
        raise BrokerError("MetaTrader 5 profile contains an unsupported credential field")
    if len(profile.credential_refs) != 1:
        raise BrokerError("MetaTrader 5 profile requires one password credential reference")
    if set(credentials) != {"password"} or not credentials.get("password"):
        raise BrokerError("MetaTrader 5 account password is unavailable")
    account_id = profile.scope.account_id
    try:
        login = int(account_id)
    except (TypeError, ValueError):
        raise BrokerError("MetaTrader 5 profile account ID is not a numeric login") from None
    if login <= 0 or str(login) != account_id:
        raise BrokerError("MetaTrader 5 profile account ID is not canonical")
    terminal = MetaTrader5Terminal.connect(
        login,
        password=credentials["password"],
        server=profile.routing_realm,
        terminal_path=terminal_path,
        timeout_ms=connection_timeout_ms,
        api_module=api_module,
    )
    try:
        return Mt5BrokerAdapter.from_profile(
            terminal,
            profile,
            timeout_seconds=adapter_timeout_seconds,
        )
    except Exception:
        terminal.close()
        raise
