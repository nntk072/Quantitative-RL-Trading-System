"""Validated access to the separate RL learning-quality experiment registry."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

DEFAULT_QUALITY_REGISTRY = (
    Path(__file__).resolve().parents[2] / "config" / "quality_experiments.yaml"
)

_SELECTABLE_STATUSES = frozenset(
    {"control", "implemented_unit_tested", "existing_encoder_implementation"}
)
_RESEARCH_DOMAINS = frozenset({"data", "environment", "learning", "representation", "trading"})
_MISSING = object()


def _override_type_matches(expected: object, value: object) -> bool:
    """Return whether an override value has a type compatible with the default it replaces.

    ``None`` on either side always matches. ``bool`` and ``int`` must match exactly, ``float`` accepts ``int`` or
    ``float``, and other types use ``isinstance``.

    Args:
        expected: Default value from the base configuration.
        value: Override value from the registry.

    Returns:
        ``True`` when the override type is compatible with the default.
    """
    if expected is None or value is None:
        return True
    if type(expected) is bool:
        return type(value) is bool
    if type(expected) is int:
        return type(value) is int
    if type(expected) is float:
        return type(value) in (int, float)
    return isinstance(value, type(expected))


def _validate_override_schema(registry: DictConfig) -> None:
    """Reject registry typos and type drift by checking variant overrides and resource contracts against the default config.

    Args:
        registry: Quality registry mapping whose variants are checked.

    Raises:
        ValueError: When an override path does not exist in ``config/base/default.yaml``, its type differs from the default,
            or a resource contract is not a map, has unknown keys, or has an invalid field type or value.
    """
    from configuration import load_config

    base = load_config()
    for family in registry.families:
        for variant in family.variants:
            overrides = variant.get("overrides", {})
            if not isinstance(overrides, DictConfig):
                raise ValueError(f"quality variant {variant.id!r} overrides must be a map")
            for key, value in overrides.items():
                path = str(key)
                expected = OmegaConf.select(base, path, default=_MISSING)
                if expected is _MISSING:
                    raise ValueError(
                        f"quality variant {variant.id!r} override {path!r} "
                        "does not exist in config/base/default.yaml"
                    )
                if not _override_type_matches(expected, value):
                    raise ValueError(
                        f"quality variant {variant.id!r} override {path!r} has "
                        f"type {type(value).__name__}; default config expects "
                        f"{type(expected).__name__}"
                    )
            resource_contract = variant.get("resource_contract", {})
            if not isinstance(resource_contract, Mapping):
                raise ValueError(f"quality variant {variant.id!r} resource_contract must be a map")
            unknown_contract_keys = set(resource_contract) - {
                "exact_n_envs",
                "expected_n_envs",
                "aggregate_rollout_steps",
            }
            if unknown_contract_keys:
                raise ValueError(
                    f"quality variant {variant.id!r} has unknown resource contract "
                    f"keys: {sorted(unknown_contract_keys)}"
                )
            if (
                "exact_n_envs" in resource_contract
                and type(resource_contract["exact_n_envs"]) is not bool
            ):
                raise ValueError(
                    f"quality variant {variant.id!r} resource_contract.exact_n_envs must be boolean"
                )
            for field in ("expected_n_envs", "aggregate_rollout_steps"):
                if field in resource_contract and (
                    type(resource_contract[field]) is not int or int(resource_contract[field]) <= 0
                ):
                    raise ValueError(
                        f"quality variant {variant.id!r} resource_contract.{field} "
                        "must be a positive integer"
                    )
            if bool(resource_contract.get("exact_n_envs", False)) and (
                "expected_n_envs" not in resource_contract
            ):
                raise ValueError(
                    f"quality variant {variant.id!r} exact_n_envs requires "
                    "resource_contract.expected_n_envs"
                )


def load_quality_registry(path: str | Path = DEFAULT_QUALITY_REGISTRY) -> DictConfig:
    """Load and validate the learning-quality comparison registry.

    Args:
        path: Registry YAML path.

    Returns:
        The validated registry mapping.

    Raises:
        TypeError: When the registry root is not a mapping.
        ValueError: When it has no families, a family lacks an ID, domain, or variants, a variant ID is missing or
            duplicated, a parent is unknown or declared later, or the development control is missing or unknown.
    """
    loaded = OmegaConf.load(Path(path))
    if not isinstance(loaded, DictConfig):
        raise TypeError("quality registry root must be a mapping")
    registry = loaded
    families = registry.get("families")
    if not families:
        raise ValueError("quality registry requires at least one comparison family")
    variant_ids: set[str] = set()
    for family in families:
        family_id = str(family.get("id", ""))
        domain = str(family.get("domain", ""))
        variants = family.get("variants")
        if not family_id or not variants or domain not in _RESEARCH_DOMAINS:
            raise ValueError("every quality family requires an id, research domain, and variants")
        for variant in variants:
            variant_id = str(variant.get("id", ""))
            if not variant_id or variant_id in variant_ids:
                raise ValueError(f"missing or duplicate quality variant id: {variant_id!r}")
            parent = variant.get("parent")
            if (
                parent is not None
                and parent not in variant_ids
                and not str(parent).endswith("_winner")
            ):
                raise ValueError(
                    f"quality variant {variant_id!r} references unknown or future parent {parent!r}"
                )
            variant_ids.add(variant_id)
    if not registry.get("development_control"):
        raise ValueError("quality registry requires a development_control")
    for family in families:
        control = str(family.get("control", ""))
        if control not in variant_ids and not control.endswith("_winner"):
            raise ValueError(f"quality family {family.id!r} has unknown control {control!r}")
    _validate_override_schema(registry)
    return registry


def get_quality_variant(
    variant_id: str,
    path: str | Path = DEFAULT_QUALITY_REGISTRY,
) -> tuple[str, DictConfig]:
    """Return the owning comparison family and the dotted-key overrides of one registered variant.

    Args:
        variant_id: Registered variant ID.
        path: Registry YAML path.

    Returns:
        ``(family_id, overrides)``.

    Raises:
        KeyError: When the variant ID is not registered.
        ValueError: When the variant's overrides are not a map.
    """
    registry = load_quality_registry(path)
    for family in registry.families:
        for variant in family.variants:
            if str(variant.id) == variant_id:
                overrides = variant.get("overrides", {})
                if not isinstance(overrides, DictConfig):
                    raise ValueError(f"quality variant {variant_id!r} overrides must be a map")
                return str(family.id), overrides
    raise KeyError(f"unknown quality variant: {variant_id}")


def quality_variant_metadata(variant_id: str) -> dict[str, str | None]:
    """Return the provenance fields of one registered variant.

    Args:
        variant_id: Registered variant ID.

    Returns:
        Mapping with the variant ``id``, its ``family`` and ``domain``, its direct ``parent`` (``None`` for roots), and its status.

    Raises:
        KeyError: When the variant ID is not registered.
    """
    registry = load_quality_registry()
    for family in registry.families:
        for variant in family.variants:
            if str(variant.id) == variant_id:
                parent = variant.get("parent")
                return {
                    "id": variant_id,
                    "family": str(family.id),
                    "domain": str(family.domain),
                    "parent": None if parent is None else str(parent),
                    "status": str(variant.get("status", "unspecified")),
                }
    raise KeyError(f"unknown quality variant: {variant_id}")


def quality_variant_resource_contract(variant_id: str) -> dict[str, bool | int]:
    """Return the validated runtime resource constraints of one registered variant.

    Args:
        variant_id: Registered variant ID.

    Returns:
        The contract mapping, with integer fields kept as ``int`` and other values as ``bool``.

    Raises:
        KeyError: When the variant ID is not registered.
    """
    registry = load_quality_registry()
    for family in registry.families:
        for variant in family.variants:
            if str(variant.id) == variant_id:
                contract = variant.get("resource_contract", {})
                return {
                    str(key): value if type(value) is int else bool(value)
                    for key, value in contract.items()
                }
    raise KeyError(f"unknown quality variant: {variant_id}")


def validate_quality_resource_shape(
    variant_id: str,
    *,
    requested_n_envs: int,
    effective_n_envs: int,
    aggregate_rollout_steps: int,
) -> None:
    """Stop a quality rollout arm whose resource scaling or CLI overrides would change its rollout shape.

    Args:
        variant_id: Registered variant ID whose contract is checked.
        requested_n_envs: Environment count requested on the command line or in the config.
        effective_n_envs: Environment count after resource scaling.
        aggregate_rollout_steps: Aggregate rollout length of the run.

    Raises:
        ValueError: When the requested or effective environment count, or the aggregate rollout length, differs from the
            variant's contract.
    """
    contract = quality_variant_resource_contract(variant_id)
    expected_n_envs = contract.get("expected_n_envs")
    if contract.get("exact_n_envs", False):
        if requested_n_envs != expected_n_envs:
            raise ValueError(
                f"quality variant {variant_id!r} requires requested_n_envs="
                f"{expected_n_envs}, but config/CLI resolved {requested_n_envs}"
            )
        if effective_n_envs != expected_n_envs:
            raise ValueError(
                f"quality variant {variant_id!r} requires exactly {expected_n_envs} "
                f"environments, but resource scaling selected {effective_n_envs}; "
                "use an allocation that satisfies the registered resource contract"
            )
    expected_rollout = contract.get("aggregate_rollout_steps")
    if expected_rollout is not None and aggregate_rollout_steps != expected_rollout:
        raise ValueError(
            f"quality variant {variant_id!r} requires aggregate_rollout_steps="
            f"{expected_rollout}, but config/CLI resolved {aggregate_rollout_steps}"
        )


def apply_quality_variant(cfg: DictConfig, variant_id: str) -> DictConfig:
    """Apply the complete resolved parent lineage of a selectable quality variant to a configuration.

    Overrides are applied from the root ancestor down to the variant. The result records the variant ID in
    ``quality_variant_id``. A parent named ``*_winner`` must be resolved by an earlier comparison, so it is refused.

    Args:
        cfg: Base run configuration; it is copied, not modified.
        variant_id: Registered variant ID to apply.

    Returns:
        A copy of ``cfg`` with the lineage overrides applied.

    Raises:
        KeyError: When the variant ID is not registered.
        ValueError: When a parent is unresolved, the variant status is not selectable, an override path is missing from the
            base config, or an override type differs from the base value.
        TypeError: When the copied base configuration is not a mapping.
    """
    registry = load_quality_registry()
    variants = {
        str(variant.id): variant for family in registry.families for variant in family.variants
    }
    if variant_id not in variants:
        raise KeyError(f"unknown quality variant: {variant_id}")
    lineage: list[DictConfig] = []
    current = variant_id
    while current:
        variant = variants.get(current)
        if variant is None:
            raise ValueError(
                f"quality variant {variant_id!r} depends on unresolved parent {current!r}; "
                "select the prior comparison winner before continuing"
            )
        parent = variant.get("parent")
        if parent is not None and str(parent).endswith("_winner"):
            raise ValueError(
                f"quality variant {variant_id!r} depends on unresolved parent {parent!r}; "
                "select the prior comparison winner before continuing"
            )
        status = str(variant.get("status", "unspecified"))
        if status not in _SELECTABLE_STATUSES:
            raise ValueError(
                f"quality variant {current!r} is not implemented and selectable (status={status!r})"
            )
        lineage.append(variant)
        current = str(parent) if parent is not None else ""
    cloned = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    if not isinstance(cloned, DictConfig):
        raise TypeError("quality base config must be a mapping")
    result = cloned
    for variant in reversed(lineage):
        for key, value in variant.get("overrides", {}).items():
            path = str(key)
            expected = OmegaConf.select(result, path, default=_MISSING)
            if expected is _MISSING:
                raise ValueError(
                    f"quality variant {variant_id!r} override {path!r} "
                    "does not exist in the supplied base config"
                )
            if not _override_type_matches(expected, value):
                raise ValueError(
                    f"quality variant {variant_id!r} override {path!r} has "
                    f"type {type(value).__name__}; supplied config expects "
                    f"{type(expected).__name__}"
                )
            OmegaConf.update(result, path, value, merge=True, force_add=False)
    result.quality_variant_id = variant_id
    return result


__all__ = [
    "DEFAULT_QUALITY_REGISTRY",
    "apply_quality_variant",
    "get_quality_variant",
    "load_quality_registry",
    "quality_variant_metadata",
    "quality_variant_resource_contract",
    "validate_quality_resource_shape",
]
