"""MetaTrader-specific adapters, loaded only when an adapter is requested."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_PUBLIC_EXPORTS = {
    "InstrumentMapping": ("integrations.mt5.live_adapter", "InstrumentMapping"),
    "MT5Data": ("integrations.mt5.domain.data_sources.mt5_data", "MT5Data"),
    "MT5Trader": ("integrations.mt5.domain.trader", "MT5Trader"),
    "Mt5BrokerAdapter": ("integrations.mt5.live_adapter", "Mt5BrokerAdapter"),
    "MetaTrader5Terminal": ("integrations.mt5.native_api", "MetaTrader5Terminal"),
    "create_mt5_adapter_from_profile": (
        "integrations.mt5.native_api",
        "create_mt5_adapter_from_profile",
    ),
    "RiskManager": ("integrations.mt5.domain.risk_manager", "RiskManager"),
    "TerminalApi": ("integrations.mt5.live_adapter", "TerminalApi"),
    "ensure_mt5_logged_in": (
        "integrations.mt5.domain.mt5_connection",
        "ensure_mt5_logged_in",
    ),
}

__all__ = list(_PUBLIC_EXPORTS)


def __getattr__(name: str) -> Any:
    """Resolve a public MetaTrader adapter lazily, importing its module on first access.

    Importing this package does not import the ``MetaTrader5`` bindings. The
    resolved object is cached in the module globals so later lookups bypass
    this hook.

    Args:
        name: Public export name, one of the keys of ``_PUBLIC_EXPORTS``.

    Returns:
        The resolved class or function exported under ``name``.

    Raises:
        AttributeError: If ``name`` is not a public export of this package.
    """
    target = _PUBLIC_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, symbol_name = target
    value = getattr(import_module(module_name), symbol_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List module attributes together with the lazily exported names.

    Returns:
        Sorted attribute names, including every entry in ``__all__``.
    """
    return sorted((*globals(), *__all__))
