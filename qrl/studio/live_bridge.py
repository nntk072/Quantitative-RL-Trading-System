"""Read-only broker environment readiness inspector (never reads or exposes secret values)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

_BROKER_ENV_SPECS: tuple[dict[str, Any], ...] = (
    {
        "broker_id": "mt5",
        "label": "MetaTrader 5 (Windows Terminal)",
        "platform": "win32",
        "required_env_vars": ("MT5_LOGIN", "MT5_PASSWORD", "MT5_SERVER"),
    },
    {
        "broker_id": "rithmic",
        "label": "Rithmic (Futures)",
        "platform": "all",
        "required_env_vars": ("RITHMIC_USER", "RITHMIC_PASSWORD", "RITHMIC_SERVER"),
    },
    {
        "broker_id": "ibkr",
        "label": "Interactive Brokers (TWS / Gateway)",
        "platform": "all",
        "required_env_vars": ("IBKR_HOST", "IBKR_PORT", "IBKR_ACCOUNT"),
    },
    {
        "broker_id": "tradovate",
        "label": "Tradovate (Futures REST/WS)",
        "platform": "all",
        "required_env_vars": ("TRADOVATE_USER", "TRADOVATE_PASSWORD"),
    },
    {
        "broker_id": "cqg_webapi",
        "label": "CQG WebAPI (Futures)",
        "platform": "all",
        "required_env_vars": ("CQG_USERNAME", "CQG_PASSWORD"),
    },
    {
        "broker_id": "databento",
        "label": "Databento (Historical / Live Futures)",
        "platform": "all",
        "required_env_vars": ("DATABENTO_API_KEY",),
    },
)


def check_broker_env_readiness(env: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """Report which broker environment variable names are configured without reading values.

    Args:
        env: Optional environment mapping; defaults to ``os.environ``.

    Returns:
        List of readiness dicts with ``configured`` boolean and ``missing_env_vars`` names only.
    """
    source = os.environ if env is None else env
    results: list[dict[str, Any]] = []
    for spec in _BROKER_ENV_SPECS:
        required: tuple[str, ...] = spec["required_env_vars"]
        missing = [name for name in required if not str(source.get(name, "")).strip()]
        results.append(
            {
                "broker_id": spec["broker_id"],
                "label": spec["label"],
                "platform": spec["platform"],
                "required_env_vars": list(required),
                "missing_env_vars": missing,
                "configured": len(missing) == 0,
            }
        )
    return results
