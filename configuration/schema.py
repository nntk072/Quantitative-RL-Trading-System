from __future__ import annotations

from collections.abc import Mapping
from typing import Any

CURRENT_CONFIG_SCHEMA_VERSION = 1

_NULLABLE_SCHEMA_TYPES: dict[str, str] = {
    "config.data.prebuilt_feature_cache": "str",
    "config.data.prebuilt_feature_cache_sha256": "str",
    "config.data.prebuilt_feature_normalization_sha256": "str",
    "config.evaluation.development_start": "str",
    "config.evaluation.development_end": "str",
    "config.trading_policy.repeated_payout.min_agent_risk_frac": "float",
    "config.trading_policy.repeated_payout.max_agent_risk_frac": "float",
    "config.trading_policy.repeated_payout.execution_reserve_usd": "float",
    "config.features.structure.candidate_price_increment": "float",
    "config.env.observation_feature_allowlist": "list[str]",
    "config.env.max_episode_steps": "int",
    "config.ppo.target_kl": "float",
    "config.quality_execution.requested_n_envs": "int",
    "config.quality_execution.effective_n_envs": "int",
    "config.backtest.validation.take_profit_per_trade_usd": "float",
    "config.training.survival_gate_manifest": "str",
    "config.training.max_dead_rollout_fraction": "float",
    "config.training.max_days": "int",
    "config.strategy.variant_id": "str",
}


def _matches_nullable_kind(value: Any, kind: str) -> bool:
    """Check whether a non-``None`` value matches a declared nullable field kind.

    Args:
        value: Configuration value to validate.
        kind: Expected type identifier (``"str"``, ``"int"``, ``"float"``, or ``"list[str]"``).

    Returns:
        ``True`` when ``value`` satisfies ``kind``, otherwise ``False``.
    """
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "str":
        return isinstance(value, str)
    if kind == "list[str]":
        return isinstance(value, list) and all(isinstance(item, str) for item in value)
    raise ConfigSchemaError(f"unsupported nullable schema kind: {kind}")


class ConfigSchemaError(ValueError):
    """Raised when configuration data violates the repository schema."""

    pass


def _resolve_schema_reference(
    schema: Mapping[str, Any], value: str, *, _seen: frozenset[str] = frozenset()
) -> Any:
    """Resolve a full OmegaConf path reference to its declared schema leaf.

    Args:
        schema: Schema tree containing the referenced configuration path.
        value: Value that may contain an OmegaConf interpolation.
        _seen: References already followed, used to stop interpolation cycles.

    Returns:
        Referenced schema leaf, original literal, or ``None`` for invalid/cyclic references.
    """
    if not (value.startswith("${") and value.endswith("}")):
        return value
    if value in _seen:
        return None
    target: Any = schema
    for component in value[2:-1].split("."):
        if not isinstance(target, Mapping) or component not in target:
            return None
        target = target[component]
    if isinstance(target, str) and target.startswith("${") and target.endswith("}"):
        return _resolve_schema_reference(schema, target, _seen=_seen | {value})
    return target


def _reference_is_declared(
    schema: Mapping[str, Any], value: str, *, _seen: frozenset[str] = frozenset()
) -> bool:
    """Return whether a ``${...}`` reference names a declared schema path, even a null leaf.

    Args:
        schema: Schema tree containing the referenced configuration path.
        value: Full OmegaConf path reference.
        _seen: References already followed, used to stop interpolation cycles.

    Returns:
        True when every component exists and the chain ends at a declared value, which may be
        ``None``. False for missing components and cyclic references.
    """
    if value in _seen:
        return False
    target: Any = schema
    for component in value[2:-1].split("."):
        if not isinstance(target, Mapping) or component not in target:
            return False
        target = target[component]
    if isinstance(target, str) and target.startswith("${") and target.endswith("}"):
        return _reference_is_declared(schema, target, _seen=_seen | {value})
    return True


def reject_unknown_keys(
    values: Mapping[str, Any],
    schema: Mapping[str, Any],
    *,
    path: str = "config",
    _schema_root: Mapping[str, Any] | None = None,
) -> None:
    """Recursively check ``values`` against the defaults ``schema`` tree.

    Rejects keys absent from ``schema``, scalar/mapping shape mismatches, ``None`` for
    non-nullable defaults, and scalar or list-item types that differ from the schema
    default (``int`` is accepted for ``float`` defaults; ``bool`` never counts as a
    number). Declared nullable keys are type-checked when non-``None``.

    Args:
        values: Configuration subtree to validate.
        schema: Defaults subtree defining the allowed keys and value types.
        path: Dotted location of ``values``, used only in error messages.
        _schema_root: Root schema used to resolve ``${...}`` references in nested fields.

    Raises:
        ConfigSchemaError: If a key is unknown, a reference has no declared target,
            a mapping and scalar are swapped, or a value has the wrong type.
    """
    schema_root = schema if _schema_root is None else _schema_root
    unknown = sorted(set(values) - set(schema))
    if unknown:
        raise ConfigSchemaError(f"unknown keys at {path}: {unknown}")
    for key, value in values.items():
        schema_value = schema[key]
        if (
            isinstance(schema_value, str)
            and schema_value.startswith("${")
            and schema_value.endswith("}")
        ):
            # A default value may intentionally remain an OmegaConf reference
            # (for example, a plotting level list linked to the feature list).
            # Its target is validated at the referenced config path below.
            if value == schema_value:
                continue
            referenced_schema = _resolve_schema_reference(schema_root, schema_value)
            if referenced_schema is None and not _reference_is_declared(schema_root, schema_value):
                raise ConfigSchemaError(
                    f"schema reference at {path}.{key} has no declared target: {schema_value}"
                )
            schema_value = referenced_schema
        value_is_mapping = isinstance(value, Mapping)
        schema_is_mapping = isinstance(schema_value, Mapping)
        if value_is_mapping and not schema_is_mapping:
            raise ConfigSchemaError(f"expected a scalar at {path}.{key}, received a nested mapping")
        if schema_is_mapping and not value_is_mapping:
            raise ConfigSchemaError(f"expected a mapping at {path}.{key}, received a scalar")
        if value_is_mapping and schema_is_mapping:
            reject_unknown_keys(
                value,
                schema_value,
                path=f"{path}.{key}",
                _schema_root=schema_root,
            )
            continue
        field_path = f"{path}.{key}"
        if schema_value is None:
            if value is None:
                continue
            expected_label = _NULLABLE_SCHEMA_TYPES.get(field_path)
            if expected_label is not None and not _matches_nullable_kind(value, expected_label):
                raise ConfigSchemaError(
                    f"expected {expected_label} at {field_path}, received {type(value).__name__}"
                )
            continue
        if value is None:
            raise ConfigSchemaError(
                f"expected {type(schema_value).__name__} at {field_path}, received NoneType"
            )
        if isinstance(schema_value, list):
            matches = isinstance(value, list)
            if matches and schema_value:
                expected_types = {type(item) for item in schema_value}
                for item in value:
                    if expected_types == {float}:
                        item_matches = isinstance(item, (int, float)) and not isinstance(item, bool)
                    else:
                        item_matches = type(item) in expected_types
                    if not item_matches:
                        matches = False
                        break
        elif isinstance(schema_value, bool):
            matches = isinstance(value, bool)
        # bool subclasses int, so it is excluded explicitly from numeric defaults.
        elif isinstance(schema_value, int):
            matches = isinstance(value, int) and not isinstance(value, bool)
        elif isinstance(schema_value, float):
            matches = isinstance(value, (int, float)) and not isinstance(value, bool)
        else:
            matches = type(value) is type(schema_value)
        if not matches:
            expected_type = (
                f"list[{','.join(sorted(item.__name__ for item in {type(x) for x in schema_value}))}]"
                if isinstance(schema_value, list) and schema_value
                else type(schema_value).__name__
            )
            raise ConfigSchemaError(
                f"expected {expected_type} at {path}.{key}, received {type(value).__name__}"
            )
