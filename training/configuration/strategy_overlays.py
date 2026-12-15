"""Canonical strategy-overlay discovery and merge behavior."""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig

from configuration import load_config_overlay, merge_config_overlay

_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
_STRATEGY_CONFIGS = {
    "po3_ifvg": _CONFIG_DIR / "strategies" / "po3_ifvg.yaml",
    "distribution": _CONFIG_DIR / "strategies" / "distribution.yaml",
}


def strategy_overlay_path(strategy: str) -> Path | None:
    """Return the configuration overlay path for a strategy, or ``None`` for the baseline.

    Args:
        strategy: Strategy name.

    Returns:
        The overlay file path, or ``None`` when the strategy is ``baseline`` and needs no overlay.

    Raises:
        ValueError: When the strategy is not registered.
        FileNotFoundError: When the registered overlay file is missing.
    """
    if strategy == "baseline":
        return None
    try:
        path = _STRATEGY_CONFIGS[strategy]
    except KeyError as exc:
        raise ValueError(f"unknown strategy: {strategy}") from exc
    if not path.is_file():
        raise FileNotFoundError(f"strategy configuration is missing: {path}")
    return path


def merge_strategy_config(base: DictConfig, strategy: str) -> DictConfig:
    """Apply the validated overlay of a strategy to a complete base configuration.

    Args:
        base: Complete base configuration; it is not modified.
        strategy: Strategy name whose overlay is applied.

    Returns:
        The merged configuration, or ``base`` unchanged for the baseline strategy.
    """
    path = strategy_overlay_path(strategy)
    if path is None:
        return base
    return merge_config_overlay(base, load_config_overlay(path))
