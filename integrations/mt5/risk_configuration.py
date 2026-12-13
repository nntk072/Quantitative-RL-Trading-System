"""Validated MT5 live-risk configuration shared by live entry points."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, TypedDict, cast

from loguru import logger

DEFAULT_RISK_PER_SYMBOL = 0.01
DEFAULT_MAX_TOTAL_RISK = 0.02
DEFAULT_STOP_LOSS_PIPS = 50.0
DEFAULT_INTERVAL_MINUTES = 1.0
DEFAULT_EXECUTION_SLIPPAGE_POINTS = 5.0
DEFAULT_COMMISSION_PER_LOT = 0.0


class LiveRiskOverrides(TypedDict):
    """Validated values passed to the RL paper/live entrypoint."""

    risk_per_symbol: float
    max_total_risk: float
    risk_per_symbol_usd_cap: float | None
    stop_loss_pips: float
    interval_minutes: float
    execution_slippage_points: float
    commission_per_lot: float


@dataclass(frozen=True, slots=True)
class LiveRiskConfiguration:
    """Risk sizing and polling settings for the MT5 RL live runtime.

    Attributes:
        risk_per_symbol: Per-symbol risk as a fraction of account balance.
        max_total_risk: Aggregate stop risk plus reserve as a fraction of balance.
        risk_per_symbol_usd_cap: Optional absolute per-symbol cap in account currency.
        stop_loss_pips: Stop-loss distance used for sizing, in pips.
        interval_minutes: Polling interval of the live runtime, in minutes.
        execution_slippage_points: Modeled adverse stop slippage, in price points.
        commission_per_lot: Modeled commission per lot per side, in account currency.
    """

    risk_per_symbol: float = DEFAULT_RISK_PER_SYMBOL
    max_total_risk: float = DEFAULT_MAX_TOTAL_RISK
    risk_per_symbol_usd_cap: float | None = None
    stop_loss_pips: float = DEFAULT_STOP_LOSS_PIPS
    interval_minutes: float = DEFAULT_INTERVAL_MINUTES
    execution_slippage_points: float = DEFAULT_EXECUTION_SLIPPAGE_POINTS
    commission_per_lot: float = DEFAULT_COMMISSION_PER_LOT

    def as_dict(self) -> LiveRiskOverrides:
        """Return the risk settings as a plain mapping of floats.

        Returns:
            Mapping of every field converted to ``float``. The USD cap stays ``None`` when unset.
        """
        values = asdict(self)
        return {
            "risk_per_symbol": float(values["risk_per_symbol"]),
            "max_total_risk": float(values["max_total_risk"]),
            "risk_per_symbol_usd_cap": values["risk_per_symbol_usd_cap"],
            "stop_loss_pips": float(values["stop_loss_pips"]),
            "interval_minutes": float(values["interval_minutes"]),
            "execution_slippage_points": float(values["execution_slippage_points"]),
            "commission_per_lot": float(values["commission_per_lot"]),
        }


def _read_value(block: Any, key: str) -> Any:
    """Read ``key`` from a mapping, a mapping-like object, or an attribute-bearing object.

    Args:
        block: Mapping, object with a ``get`` method, or plain object. ``None`` yields ``None``.
        key: Field name to read.

    Returns:
        The stored value, or ``None`` when the field is absent.
    """
    if isinstance(block, Mapping):
        return block.get(key)
    getter = getattr(block, "get", None)
    if callable(getter):
        return getter(key, None)
    return getattr(block, key, None)


def load_live_risk_configuration(cfg: Any) -> LiveRiskConfiguration:
    """Resolve risk values from ``live_risk_overrides`` and validate them.

    Field sources: the optional USD cap comes from ``ftmo.risk_sizing_limit_usd``,
    falling back to ``ftmo.risk_per_trade_limit``. ``execution_slippage_points``
    and ``commission_per_lot`` come from the ``costs`` block. All other fields
    come from ``live_risk_overrides``. A missing field keeps its module default
    and logs a warning. Non-finite, boolean, or out-of-range values fail closed
    so an incomplete config cannot silently enable invalid sizing. Zero is
    accepted only for the two cost fields.

    Args:
        cfg: Run configuration mapping, or an object exposing the same blocks.

    Returns:
        Validated live risk configuration.

    Raises:
        ValueError: If a provided value is boolean, non-numeric, non-finite, or
            outside its allowed range. The message names the config path.
    """
    block = _read_value(cfg, "live_risk_overrides")
    defaults = LiveRiskConfiguration()
    if block is None:
        logger.warning(
            "no live_risk_overrides block in run config; using repository defaults {}",
            defaults.as_dict(),
        )

    values: dict[str, float] = {}
    risk_per_symbol_usd_cap: float | None = None
    for key, default in defaults.as_dict().items():
        if key == "risk_per_symbol_usd_cap":
            ftmo = _read_value(cfg, "ftmo")
            raw_cap = _read_value(ftmo, "risk_sizing_limit_usd")
            if raw_cap is None:
                raw_cap = _read_value(ftmo, "risk_per_trade_limit")
            if raw_cap is None:
                risk_per_symbol_usd_cap = None
                continue
            if isinstance(raw_cap, bool):
                raise ValueError("ftmo.risk_sizing_limit_usd must be a finite positive number")
            try:
                cap = float(raw_cap)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "ftmo.risk_sizing_limit_usd must be a finite positive number"
                ) from exc
            if not math.isfinite(cap) or cap <= 0.0:
                raise ValueError("ftmo.risk_sizing_limit_usd must be a finite positive number")
            risk_per_symbol_usd_cap = cap
            continue
        if key == "execution_slippage_points":
            raw_value = _read_value(_read_value(cfg, "costs"), "slippage_points")
            config_path = "costs.slippage_points"
            allow_zero = True
        elif key == "commission_per_lot":
            raw_value = _read_value(_read_value(cfg, "costs"), "commission_per_lot")
            config_path = "costs.commission_per_lot"
            allow_zero = True
        else:
            raw_value = _read_value(block, key)
            config_path = f"live_risk_overrides.{key}"
            allow_zero = False
        if raw_value is None:
            logger.warning("{} missing; using default {}", config_path, default)
            values[key] = cast(float, default)
            continue
        if isinstance(raw_value, bool):
            qualifier = "non-negative" if allow_zero else "positive"
            raise ValueError(f"{config_path} must be a finite {qualifier} number")
        try:
            value = float(raw_value)
        except (TypeError, ValueError) as exc:
            qualifier = "non-negative" if allow_zero else "positive"
            raise ValueError(f"{config_path} must be a finite {qualifier} number") from exc
        if not math.isfinite(value) or value < 0.0 or (not allow_zero and value == 0.0):
            qualifier = "non-negative" if allow_zero else "positive"
            raise ValueError(f"{config_path} must be a finite {qualifier} number")
        values[key] = value

    return LiveRiskConfiguration(
        **values,
        risk_per_symbol_usd_cap=risk_per_symbol_usd_cap,
    )


__all__ = ["LiveRiskConfiguration", "LiveRiskOverrides", "load_live_risk_configuration"]
