"""Execution-cost stress for the native environment: a spec with costs raised, nothing else changed.

Only cost increases are defined. Latency and intrabar ambiguity variants are not defined here: they
depend on the fill rule and on fill timing, which the execution-model owner must define (ledger
item NATIVE-EXECUTION OWNER 8). Raising costs never changes the fill rule, so it can be defined now.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def cost_stressed_spec(
    spec: Mapping[str, Any],
    *,
    commission_multiplier: float = 1.0,
    extra_slippage_ticks: int = 0,
) -> dict[str, Any]:
    """Return a copy of an environment spec with commission and slippage raised.

    Args:
        spec: Native environment spec; it is not modified.
        commission_multiplier: Factor applied to the commission per lot; at least 1.
        extra_slippage_ticks: Ticks added to the market and protective slippage; at least 0.

    Returns:
        The stressed spec.

    Raises:
        ValueError: If a value would reduce costs.
    """
    if commission_multiplier < 1.0 or extra_slippage_ticks < 0:
        raise ValueError("cost stress may only raise costs")
    execution = dict(spec["execution"])
    execution["commission_cents_per_lot"] = round(
        execution["commission_cents_per_lot"] * commission_multiplier
    )
    execution["market_slippage_ticks"] = execution["market_slippage_ticks"] + extra_slippage_ticks
    execution["protective_slippage_ticks"] = (
        execution["protective_slippage_ticks"] + extra_slippage_ticks
    )
    return dict(spec) | {"execution": execution}


__all__ = ["cost_stressed_spec"]
