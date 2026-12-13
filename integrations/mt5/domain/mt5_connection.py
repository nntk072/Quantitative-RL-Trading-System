"""Process-wide MetaTrader terminal initialization and account login."""

from __future__ import annotations

import MetaTrader5 as mt5
from loguru import logger


def ensure_mt5_logged_in(
    *, login: str | int, password: str, server: str, terminal_path: str
) -> None:
    """Initialize the MT5 terminal if needed, then log in to the requested account.

    The terminal is initialized only when ``terminal_info()`` reports no
    terminal. Login is skipped when the current account already matches
    ``login``, so repeated calls do not re-authenticate.

    Args:
        login: Numeric MT5 account number, as an integer or a numeric string.
        password: Account password passed to ``mt5.login``.
        server: Broker server name passed to ``mt5.login``.
        terminal_path: Path to the MetaTrader terminal executable.

    Raises:
        ValueError: If ``login`` cannot be converted to an integer account number.
        RuntimeError: If the terminal fails to initialize or the login is rejected.
    """
    if mt5.terminal_info() is None and not mt5.initialize(path=terminal_path):
        logger.error(f"MT5 initialize failed: {mt5.last_error()}")
        raise RuntimeError("Failed to initialize MT5")

    try:
        login_int = int(login)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"LOGIN must be an integer account number, got: {login!r}") from exc

    acct = mt5.account_info()
    if acct is not None and getattr(acct, "login", None) == login_int:
        return

    if not mt5.login(login=login_int, password=password, server=server):
        logger.error(f"MT5 login failed: {mt5.last_error()}")
        raise RuntimeError("Failed to login to MT5")
