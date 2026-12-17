"""Configuration loading via OmegaConf."""

from __future__ import annotations

import math
from collections.abc import Mapping
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any, cast

from omegaconf import DictConfig, OmegaConf

from configuration.schema import reject_unknown_keys


def _load_default_config() -> DictConfig:
    """Load the canonical defaults from the checkout or installed package.

    Returns:
        The merged default configuration.
    """
    checkout_default = Path(__file__).resolve().parents[1] / "config" / "base" / "default.yaml"
    if checkout_default.is_file():
        return load_config_overlay(checkout_default)
    packaged_default = files("configuration").joinpath("_resources", "default.yaml")
    with as_file(packaged_default) as default_path:
        return load_config_overlay(default_path)


def load_config(
    overrides: list[str] | None = None,
    config_path: str | Path | None = None,
) -> DictConfig:
    """Load the default config, merge an optional YAML overlay, then apply overrides.

    Args:
        overrides (list[str], optional): ``key=value`` string overrides applied on top of the loaded YAML.
        config_path (str | Path, optional): YAML config file to load instead of ``config/base/default.yaml``.
            Use this to select a full configuration or a partial feature overlay.

    Returns:
        Merged configuration with the requested overrides applied.
    """
    cfg_path = Path(config_path) if config_path else None
    base = _load_default_config()
    extra = load_config_overlay(cfg_path) if cfg_path is not None else OmegaConf.create()
    cfg = merge_config_overlay(base, extra)
    return apply_overrides(cfg, overrides)


def load_config_overlay(
    path: str | Path,
    *,
    _seen: frozenset[Path] = frozenset(),
) -> DictConfig:
    """Load one YAML mapping, resolving optional ``extends`` parent overlays.

    Args:
        path: YAML file to read.
        _seen: Internal set of already-visited canonical paths used to reject cycles.

    Returns:
        Parsed YAML mapping with any parent overlays merged underneath it and
        ``extends`` removed.

    Raises:
        ValueError: If the YAML root is not a mapping, an ``extends`` value is
            invalid, or an inheritance cycle is detected.
    """
    overlay_path = Path(path).resolve()
    if overlay_path in _seen:
        raise ValueError(f"circular configuration extends reference: {overlay_path}")
    overlay = OmegaConf.load(overlay_path)
    if not isinstance(overlay, DictConfig):
        raise ValueError(f"configuration overlay root must be a mapping: {path}")
    raw_container = OmegaConf.to_container(overlay, resolve=False)
    if not isinstance(raw_container, dict) or "extends" not in raw_container:
        return overlay
    extends_value = raw_container.pop("extends")
    if isinstance(extends_value, str):
        parent_specs = [extends_value]
    elif (
        isinstance(extends_value, list)
        and extends_value
        and all(isinstance(item, str) for item in extends_value)
    ):
        parent_specs = list(extends_value)
    else:
        raise ValueError(f"invalid extends declaration in {overlay_path}: {extends_value!r}")
    seen = _seen | {overlay_path}
    merged: DictConfig = OmegaConf.create()
    for parent_spec in parent_specs:
        if not parent_spec.strip():
            raise ValueError(f"empty extends path in {overlay_path}")
        parent_path = Path(parent_spec)
        if not parent_path.is_absolute():
            parent_path = (overlay_path.parent / parent_path).resolve()
        parent_overlay = load_config_overlay(parent_path, _seen=seen)
        merged = cast(DictConfig, OmegaConf.merge(merged, parent_overlay))
    child_cfg = OmegaConf.create(raw_container)
    return cast(DictConfig, OmegaConf.merge(merged, child_cfg))


def merge_config_overlay(base: DictConfig, overlay: Mapping[str, Any] | DictConfig) -> DictConfig:
    """Validate a partial config against ``base`` and merge it once.

    All YAML overlays share this entry point so nested typos and section/type
    mismatches are rejected consistently in training and live configuration.

    Args:
        base: Complete configuration that defines the allowed keys and value types.
        overlay: Partial configuration whose values replace those in ``base``.

    Returns:
        New merged configuration with optimizer values validated.

    Raises:
        ValueError: If either root is not a mapping or an optimizer value is invalid.
        ConfigSchemaError: If ``overlay`` has unknown keys or mismatched value types.
    """
    overlay_cfg = overlay if isinstance(overlay, DictConfig) else OmegaConf.create(dict(overlay))
    base_container = OmegaConf.to_container(base, resolve=False)
    overlay_container = OmegaConf.to_container(overlay_cfg, resolve=False)
    if not isinstance(base_container, Mapping) or not isinstance(overlay_container, Mapping):
        raise ValueError("configuration base and overlay roots must be mappings")
    base_mapping = cast(Mapping[str, Any], base_container)
    overlay_mapping = cast(Mapping[str, Any], overlay_container)
    reject_unknown_keys(overlay_mapping, base_mapping)
    merged = cast(DictConfig, OmegaConf.merge(base, overlay_cfg))
    _validate_optimizer_values(merged)
    return merged


def apply_overrides(cfg: DictConfig, overrides: list[str] | None) -> DictConfig:
    """Apply ``key=value`` string overrides on top of an already-merged ``cfg``.

    Separate from :func:`load_config` so callers that merge another layer can
    apply CLI overrides last; merging an overlay afterwards would revert them.
    Values are coerced to int, float, or bool when possible; ``[...]`` and
    ``{...}`` values are parsed as flat scalar lists or existing mappings.
    The result is re-validated against the default config schema.

    Args:
        cfg (DictConfig): Config to mutate in place; returned for convenience.
        overrides (list[str], optional): ``key=value`` strings applied after the merge.

    Returns:
        The same ``cfg`` object after the overrides are applied.

    Raises:
        ValueError: If ``cfg`` is not a mapping, an override key is not in the
            defaults, a list or mapping override is malformed, or an optimizer
            value is invalid.
        ConfigSchemaError: If an override value has a type that differs from the default.
    """
    if not isinstance(cfg, DictConfig):
        raise ValueError("configuration roots must be mappings")
    if not overrides:
        _validate_optimizer_values(cfg)
        return cfg
    # Paths are taken before overrides so keys from earlier overlay merges are not flagged as typos.
    known_paths = _config_paths(cfg)
    mapping_paths = _mapping_paths(cfg)
    for ov in overrides:
        if "=" not in ov:
            raise ValueError(f"override {ov!r} must be in KEY=VALUE form")
        raw_key, _, val = ov.partition("=")
        key = raw_key.strip()
        if not key:
            raise ValueError(f"override {ov!r} has an empty key")
        if key not in known_paths:
            raise ValueError(
                f"override key {key!r} does not exist in default.yaml — check for a typo"
            )
        coerced: object = val
        if val.lstrip().startswith(("[", "{")):
            try:
                parsed = OmegaConf.to_container(
                    OmegaConf.from_dotlist([f"value={val}"]), resolve=False
                )
                coerced = parsed["value"] if isinstance(parsed, dict) else None
            except Exception as exc:
                error_kind = "list" if val.lstrip().startswith("[") else "structured"
                raise ValueError(
                    f"invalid {error_kind} override for {key.strip()!r}: {val!r}"
                ) from exc
            if isinstance(coerced, list):
                if any(
                    not isinstance(item, (str, int, float, bool))
                    or isinstance(item, float)
                    and not math.isfinite(item)
                    for item in coerced
                ):
                    raise ValueError(
                        f"override for {key.strip()!r} must be a flat list of finite scalar values"
                    )
            elif not isinstance(coerced, dict) or key.strip() not in mapping_paths:
                raise ValueError(f"override for {key.strip()!r} must match an existing mapping")
        else:
            try:
                coerced = int(val)
            except ValueError:
                try:
                    coerced = float(val)
                except ValueError:
                    if val.lower() in ("true", "false"):
                        coerced = val.lower() == "true"
        OmegaConf.update(cfg, key.strip(), coerced, merge=True)
    # Key-name validation above prevents accidental new leaves, but a known
    # leaf can still receive the wrong CLI type (for example,
    # ``ppo.learning_rate=fast``). Validate the completed effective config
    # against the same defaults schema used for YAML overlays before callers
    # use it to construct an environment or launch a run.
    schema_container = OmegaConf.to_container(_load_default_config(), resolve=False)
    config_container = OmegaConf.to_container(cfg, resolve=False)
    if not isinstance(schema_container, Mapping) or not isinstance(config_container, Mapping):
        raise ValueError("configuration schema and effective config roots must be mappings")
    reject_unknown_keys(
        cast(Mapping[str, Any], config_container),
        cast(Mapping[str, Any], schema_container),
    )
    _validate_optimizer_values(cfg)
    _validate_domain_invariants(cfg)
    return cfg


def _is_finite_number(value: Any) -> bool:
    """Return True when ``value`` is a finite int/float (excluding bool).

    Args:
        value: Candidate configuration value.

    Returns:
        True when ``value`` is a finite ``int`` or ``float`` (and not ``bool``).
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_domain_invariants(cfg: DictConfig) -> None:
    """Validate physical positivity and ordering invariants across account, costs, FTMO, and eval.

    Args:
        cfg: Effective configuration mapping to validate.
    """
    account = cfg.get("account")
    if isinstance(account, DictConfig):
        for key in ("initial_balance", "leverage"):
            val = account.get(key)
            if val is not None and (not _is_finite_number(val) or float(val) <= 0.0):
                raise ValueError(f"account.{key} must be finite and greater than zero")
    costs = cfg.get("costs")
    if isinstance(costs, DictConfig):
        for key in ("spread_us100", "spread_us500", "slippage_points", "commission_per_lot"):
            val = costs.get(key)
            if val is not None and (not _is_finite_number(val) or float(val) < 0.0):
                raise ValueError(f"costs.{key} must be finite and non-negative")
    ftmo = cfg.get("ftmo")
    if isinstance(ftmo, DictConfig):
        soft_daily = ftmo.get("soft_daily_loss_limit_pct")
        hard_daily = ftmo.get("daily_loss_limit_pct")
        if (
            _is_finite_number(soft_daily)
            and _is_finite_number(hard_daily)
            and float(soft_daily) > float(hard_daily)
        ):
            raise ValueError(
                "ftmo.soft_daily_loss_limit_pct must not exceed ftmo.daily_loss_limit_pct"
            )
        soft_max = ftmo.get("soft_max_loss_limit_initial_pct")
        hard_max = ftmo.get("max_loss_limit_initial_pct")
        if (
            _is_finite_number(soft_max)
            and _is_finite_number(hard_max)
            and float(soft_max) > float(hard_max)
        ):
            raise ValueError(
                "ftmo.soft_max_loss_limit_initial_pct must not exceed ftmo.max_loss_limit_initial_pct"
            )
    evaluation = cfg.get("evaluation")
    if isinstance(evaluation, DictConfig):
        ppy = evaluation.get("periods_per_year")
        if ppy is not None and (not _is_finite_number(ppy) or float(ppy) <= 0.0):
            raise ValueError("evaluation.periods_per_year must be finite and greater than zero")


def _validate_optimizer_values(cfg: DictConfig) -> None:
    """Check learning rate and discount-style coefficients of the ``ppo`` and ``sac`` sections.

    Args:
        cfg: Effective config after defaults, overlays, and caller overrides.

    Raises:
        ValueError: If ``learning_rate`` is not a finite number above zero, or
            ``gamma`` and ``gae_lambda`` (PPO) or ``tau`` (SAC) are not finite within [0, 1].
    """
    for section in ("ppo", "sac"):
        optimizer = cfg.get(section)
        if not isinstance(optimizer, DictConfig):
            continue
        learning_rate = optimizer.get("learning_rate")
        if (
            not isinstance(learning_rate, (int, float))
            or isinstance(learning_rate, bool)
            or not math.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            raise ValueError(f"{section}.learning_rate must be finite and greater than zero")
        fields = ("gamma", "gae_lambda") if section == "ppo" else ("gamma", "tau")
        for key in fields:
            value = optimizer.get(key)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{section}.{key} must be finite and within [0, 1]")


def _config_paths(cfg: DictConfig, prefix: str = "") -> set[str]:
    """Return every existing dot-path, including mapping nodes.

    Args:
        cfg: Configuration subtree whose paths are collected.
        prefix: Dot-path prefix already assigned to ``cfg``.

    Returns:
        Existing configuration paths relative to the root prefix.
    """
    paths: set[str] = set()
    for key in cfg:
        key_text = str(key)
        path = f"{prefix}.{key_text}" if prefix else key_text
        paths.add(path)
        child = cfg[key]
        if isinstance(child, DictConfig):
            paths.update(_config_paths(child, path))
    return paths


def _mapping_paths(cfg: DictConfig, prefix: str = "") -> set[str]:
    """Return existing dot-paths that resolve to mappings.

    Args:
        cfg: Configuration subtree whose mapping paths are collected.
        prefix: Dot-path prefix already assigned to ``cfg``.

    Returns:
        Existing paths whose values are nested configuration mappings.
    """
    paths: set[str] = set()
    for key in cfg:
        key_text = str(key)
        path = f"{prefix}.{key_text}" if prefix else key_text
        child = cfg[key]
        if isinstance(child, DictConfig):
            paths.add(path)
            paths.update(_mapping_paths(child, path))
    return paths
