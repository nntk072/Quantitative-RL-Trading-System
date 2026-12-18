"""Per-variant FTMO policy YAML loading and validation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VARIANT_POLICY_DIR = PROJECT_ROOT / "config" / "variants"
DEFAULT_VARIANT_POLICY_FILE = "default_ftmo_policy.yaml"
EXPERIMENTS_CONFIG_PATH = PROJECT_ROOT / "config" / "experiments.yaml"

_NUMERIC_FIELDS = {
    "risk_per_trade_limit",
    "risk_sizing_limit_usd",
    "trailing_dd_limit",
    "soft_trailing_dd_limit",
    "risk_per_trade_limit_pct",
    "daily_loss_limit_pct",
    "soft_daily_loss_limit_pct",
    "max_loss_limit_initial_pct",
    "soft_max_loss_limit_initial_pct",
}
_REQUIRED_FIELDS = _NUMERIC_FIELDS | {"limit_value_mode", "max_drawdown_mode"}
_PERCENT_FIELDS = {
    "risk_per_trade_limit_pct",
    "daily_loss_limit_pct",
    "soft_daily_loss_limit_pct",
    "max_loss_limit_initial_pct",
    "soft_max_loss_limit_initial_pct",
}


def _registered_variant_names() -> set[str]:
    """Return declared variant names from ``config/experiments.yaml``.

    Returns:
        Set of registered variant names, or an empty set if unavailable.
    """
    if not EXPERIMENTS_CONFIG_PATH.is_file():
        return set()
    try:
        raw = yaml.safe_load(EXPERIMENTS_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return set()
    if not isinstance(raw, dict):
        return set()
    variants = raw.get("variants")
    if not isinstance(variants, list):
        return set()
    return {str(item["name"]) for item in variants if isinstance(item, dict) and "name" in item}


def load_variant_ftmo_config(name: str, *, required: bool = True) -> dict[str, Any]:
    """Load one variant's FTMO risk settings from ``config/variants``.

    Checks ``<variant>.yaml`` first for per-variant overrides; when absent and ``name``
    is a registered variant (or ``VARIANT_POLICY_DIR`` has been redirected with its own
    default file), falls back to ``default_ftmo_policy.yaml``.
    A missing file is allowed only when ``required`` is false, which is for callers
    resolving temporary experiment registries.

    Args:
        name: Variant name to resolve.
        required: Whether a missing policy is an error.

    Returns:
        The validated ``ftmo`` settings, or an empty mapping when missing and not required.

    Raises:
        ValueError: When the policy is missing and required, cannot be parsed, an explicit
            override names another variant, has missing or extra ``ftmo`` fields, does not
            use percent-of-equity limits, has an unsupported drawdown mode, or has a
            non-numeric, negative, or out-of-range value.
    """
    path = VARIANT_POLICY_DIR / f"{name}.yaml"
    default_path = VARIANT_POLICY_DIR / DEFAULT_VARIANT_POLICY_FILE
    using_default = False
    if not path.is_file():
        allow_default = default_path.is_file() and (
            VARIANT_POLICY_DIR != PROJECT_ROOT / "config" / "variants"
            or name in _registered_variant_names()
        )
        if allow_default:
            path = default_path
            using_default = True
        elif required:
            raise ValueError(f"missing per-variant policy YAML: {path}")
        else:
            return {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot load per-variant policy YAML {path}: {exc}") from exc
    if not isinstance(raw, dict) or (not using_default and raw.get("variant") != name):
        raise ValueError(f"{path} must declare variant: {name}")
    ftmo = raw.get("ftmo")
    if not isinstance(ftmo, dict):
        raise ValueError(f"{path} must contain an ftmo mapping")
    missing = _REQUIRED_FIELDS - set(ftmo)
    extra = set(ftmo) - _REQUIRED_FIELDS
    if missing or extra:
        raise ValueError(
            f"{path} ftmo fields mismatch; missing={sorted(missing)}, extra={sorted(extra)}"
        )
    if ftmo["limit_value_mode"] != "percent_equity":
        raise ValueError(f"{path} must use percentage-based loss limits")
    if ftmo["max_drawdown_mode"] not in {"static", "eod", "intraday_trailing"}:
        raise ValueError(f"{path} has invalid ftmo.max_drawdown_mode")
    normalized: dict[str, Any] = {
        "limit_value_mode": str(ftmo["limit_value_mode"]),
        "max_drawdown_mode": str(ftmo["max_drawdown_mode"]),
    }
    for key in sorted(_NUMERIC_FIELDS):
        value = ftmo[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{path} ftmo.{key} must be numeric")
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            raise ValueError(f"{path} ftmo.{key} must be finite and non-negative")
        if key in _PERCENT_FIELDS and number > 1.0:
            raise ValueError(f"{path} ftmo.{key} must be a fraction in [0, 1]")
        normalized[key] = number
    return normalized


def variant_ftmo_overrides(name: str, *, required: bool = True) -> list[str]:
    """Return the validated per-variant FTMO settings as flat ``ftmo.<key>=<value>`` overrides.

    Args:
        name: Variant name whose policy file is loaded.
        required: Whether a missing policy file is an error.

    Returns:
        One override string per setting, in file order; empty when the file is missing and not required.
    """
    values = load_variant_ftmo_config(name, required=required)
    return [f"ftmo.{key}={value}" for key, value in values.items()]


__all__ = ["VARIANT_POLICY_DIR", "load_variant_ftmo_config", "variant_ftmo_overrides"]
