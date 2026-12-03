"""Component registry for experiment variants: selection, compatibility and identity.

Each component is registered once in ``config/variant_catalog.yaml``. A variant
selects exactly one component per component dimension from its resolved facts,
the declared compatibility predicates are checked against that selection, and
the effective configuration is reduced to three identities:

* ``design_id`` is the scientific design: components whose dimension has design
  identity, their implementation digests, the budget, declared parameters and the
  design-scope configuration overrides. It excludes the seed.
* ``run_id`` is the design plus the seed. Runs are deduplicated on this value.
* ``resume_id`` is the run plus the backend and performance-profile selection, so
  a hardware or backend change invalidates exact resume without changing the
  scientific design. Attempt identifiers are derived separately and are never
  hashed into any identity.

Pure Python and offline: no configuration is loaded here. Callers that need the
configuration to validate override keys do that in the resolver.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from artifacts.identity import artifact_id, file_sha256

REGISTRY_SCHEMA_VERSION = 1
RESOLVED_FACT_FIELDS: tuple[str, ...] = (
    "algo",
    "arch",
    "reward_mode",
    "strategy",
    "strategy_actions",
    "trade_setup_actions",
    "candidate_geometry_actions",
    "agent_entry_execution",
    "include_pd_context",
    "feature_profile",
    "use_vae",
)
COMPONENT_DIMENSIONS: tuple[str, ...] = (
    "dataset",
    "fold",
    "fit_scope",
    "feature_set",
    "observation",
    "action_schema",
    "encoder",
    "algorithm",
    "reward",
    "execution",
    "risk",
    "backend",
    "performance_profile",
)
VALUE_DIMENSIONS: tuple[str, ...] = ("seed", "budget")
OVERRIDE_FACT_PREFIX = "override."
_IDENTITY_KINDS = frozenset({"design", "resume"})
_SECTION_KEYS = frozenset(
    {"schema_version", "variant_fields", "defaults_fields", "dimensions", "registry"}
)
_DIMENSION_KEYS = frozenset(
    {"kind", "identity", "version", "modules", "source", "value_type", "minimum"}
)
_COMPONENT_KEYS = frozenset(
    {
        "id",
        "dimension",
        "title",
        "description",
        "when",
        "requires",
        "requires_any",
        "excludes",
        "settings",
    }
)
_COMPONENT_ID = re.compile(r"[a-z][a-z0-9_]{0,63}")
_CONFIG_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*")


class RegistryError(ValueError):
    """Raised when registry data, a selection or a composition is invalid."""


@dataclass(frozen=True, slots=True)
class Dimension:
    """Declared dimension of the variant registry.

    Attributes:
        name: Dimension name from the closed vocabulary.
        kind: ``component`` for registered components, ``value`` for scalar values.
        identity: ``design`` or ``resume`` for components; ``run`` or ``design`` for values.
        version: Manual label included in implementation identity.
        modules: Repository-relative modules whose contents are hashed into identity.
        source_section: Catalog section that supplies this dimension's components.
        source_fact: Resolved fact that selects a component derived from ``source_section``.
        value_type: Scalar type for value dimensions.
        minimum: Inclusive lower bound for value dimensions.
    """

    name: str
    kind: Literal["component", "value"]
    identity: str
    version: str
    modules: tuple[str, ...]
    source_section: str | None
    source_fact: str | None
    value_type: str | None
    minimum: int | None


@dataclass(frozen=True, slots=True)
class Component:
    """One registered component with its selection rule and compatibility predicates.

    Attributes:
        dimension: Component dimension this component belongs to.
        component_id: Identifier unique within the dimension.
        title: Short human-readable name.
        description: One-sentence description.
        when: Sorted fact conditions; ``None`` means the fact must be absent.
        requires: ``dimension/id`` references that must also be selected.
        requires_any: ``dimension/id`` references of which at least one must be selected.
        excludes: ``dimension/id`` references that must not be selected together.
        settings: Configuration overrides this component contributes when composed.
    """

    dimension: str
    component_id: str
    title: str
    description: str
    when: tuple[tuple[str, str | None], ...]
    requires: tuple[str, ...]
    requires_any: tuple[str, ...]
    excludes: tuple[str, ...]
    settings: tuple[tuple[str, str], ...]

    @property
    def key(self) -> str:
        """Return the ``dimension/id`` reference that names this component.

        Returns:
            The qualified component reference.
        """
        return f"{self.dimension}/{self.component_id}"


@dataclass(frozen=True, slots=True)
class ComponentRegistry:
    """Validated registry with per-component implementation digests.

    Attributes:
        dimensions: Declared dimensions keyed by name.
        components: Registered components keyed by ``dimension/id``.
        by_dimension: Components grouped by dimension, in declaration order.
        variant_fields: Keys a variant row may declare.
        defaults_fields: Keys the experiment defaults block may declare.
        implementation_digests: Implementation identity keyed by ``dimension/id``.
        execution_keys: Configuration keys owned by resume-scope dimensions.
    """

    dimensions: Mapping[str, Dimension]
    components: Mapping[str, Component]
    by_dimension: Mapping[str, tuple[Component, ...]]
    variant_fields: frozenset[str]
    defaults_fields: frozenset[str]
    implementation_digests: Mapping[str, str]
    execution_keys: frozenset[str]

    def component(self, dimension: str, component_id: str) -> Component:
        """Return a registered component.

        Args:
            dimension: Component dimension name.
            component_id: Identifier inside the dimension.

        Returns:
            The registered component.

        Raises:
            RegistryError: If the component is not registered.
        """
        key = f"{dimension}/{component_id}"
        found = self.components.get(key)
        if found is None:
            raise RegistryError(f"unregistered component: {key}")
        return found


@dataclass(frozen=True, slots=True)
class RunIdentity:
    """Identity of one seeded run of an effective variant.

    Attributes:
        design_id: Scientific design digest, independent of seed and hardware.
        seed: Seed for this run.
        run_id: Digest of the design and seed; the deduplication key.
        resume_id: Digest of the run plus backend and performance selection.
    """

    design_id: str
    seed: int
    run_id: str
    resume_id: str


@dataclass(frozen=True, slots=True)
class EffectiveVariant:
    """Immutable effective configuration of one variant, before seed expansion.

    Attributes:
        name: Variant name, or a synthetic label for composed runs.
        selection: Selected component identifier per component dimension.
        budget: Training budget in environment steps.
        seeds: Seeds the variant declares.
        design_overrides: Design-scope configuration overrides, last value wins.
        execution_overrides: Resume-scope overrides owned by backend and performance.
        parameters: Declared design parameters keyed by dimension.
        implementation_digests: Implementation digest per selected component dimension.
        design_id: Scientific design digest.
        resume_selection: Backend and performance selection with implementation digests.
        identity_complete: False when an input (for example a VAE checkpoint) was not hashed.
    """

    name: str
    selection: Mapping[str, str]
    budget: int
    seeds: tuple[int, ...]
    design_overrides: Mapping[str, str]
    execution_overrides: Mapping[str, str]
    parameters: Mapping[str, Mapping[str, Any]]
    implementation_digests: Mapping[str, str]
    design_id: str
    resume_selection: Mapping[str, str]
    identity_complete: bool = True

    def run_identity(self, seed: int) -> RunIdentity:
        """Return the identity of one seeded run.

        Args:
            seed: A seed the variant declares.

        Returns:
            The design, run and resume identities for that seed.

        Raises:
            RegistryError: If the seed is not one of the declared seeds.
        """
        if seed not in self.seeds:
            raise RegistryError(f"{self.name}: seed {seed} is not declared")
        return _run_identity(self, seed)


@dataclass(frozen=True, slots=True)
class Membership:
    """One comparison-family arm that reports a planned run.

    Attributes:
        family_id: Comparison family identifier.
        label: Arm label local to the family.
        variant: Variant name the arm uses.
    """

    family_id: str
    label: str
    variant: str


@dataclass(frozen=True, slots=True)
class PlannedRun:
    """One deduplicated run and every comparison that reports it.

    Attributes:
        identity: Identity of the run.
        variants: Variant names that resolve to this run, in declaration order.
        memberships: Comparison memberships of this run, in declaration order.
    """

    identity: RunIdentity
    variants: tuple[str, ...]
    memberships: tuple[Membership, ...]


@dataclass(frozen=True, slots=True)
class RunPlan:
    """Deduplicated runs for a set of comparison families.

    Attributes:
        runs: Unique runs in first-appearance order.
        arm_memberships: Number of arm-seed pairs before deduplication.
    """

    runs: tuple[PlannedRun, ...]
    arm_memberships: int

    @property
    def unique_runs(self) -> int:
        """Return the number of unique runs.

        Returns:
            Count of deduplicated runs.
        """
        return len(self.runs)


@dataclass(frozen=True, slots=True)
class Manifest:
    """Explicit comparison axes for a matrix expansion.

    Attributes:
        axes: Values per axis; axis names are dimensions or ``bundle``.
        fixed: Single values for dimensions and value dimensions not on an axis.
        bundles: Named groups of component selections that move together.
    """

    axes: Mapping[str, tuple[str | int, ...]]
    fixed: Mapping[str, str | int]
    bundles: Mapping[str, Mapping[str, str]]


@dataclass(frozen=True, slots=True)
class Expansion:
    """Result of expanding a manifest through the compatibility predicates.

    Attributes:
        candidates: Number of combinations the manifest declares.
        accepted: Effective single-seed variants that passed every predicate.
        rejected: Violated predicates with the number of combinations each one rejected.
    """

    candidates: int
    accepted: tuple[EffectiveVariant, ...]
    rejected: Mapping[str, int]


def _fact_text(value: Any) -> str | None:
    """Normalize one resolved fact to the string vocabulary used by ``when``.

    Args:
        value: Resolved field value.

    Returns:
        ``None`` for absent values, ``true``/``false`` for booleans, otherwise text.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _when_value(value: Any, where: str) -> str | None:
    """Validate one ``when`` value, which must be a quoted string or null.

    Args:
        value: Value from the catalog.
        where: Location text for error messages.

    Returns:
        Normalized condition value.

    Raises:
        RegistryError: If the value is not a string, boolean or null.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value.strip()
    raise RegistryError(f"{where}: condition values must be quoted strings, booleans or null")


def _when_key(key: str, where: str) -> str:
    """Validate one fact name used by a selection rule.

    Args:
        key: Fact name.
        where: Location text for error messages.

    Returns:
        The validated fact name.

    Raises:
        RegistryError: If the fact is outside the closed vocabulary.
    """
    if key in RESOLVED_FACT_FIELDS:
        return key
    if key.startswith(OVERRIDE_FACT_PREFIX) and _CONFIG_KEY.fullmatch(
        key[len(OVERRIDE_FACT_PREFIX) :]
    ):
        return key
    raise RegistryError(f"{where}: unknown selection fact {key!r}")


def _ref_list(value: Any, where: str) -> tuple[str, ...]:
    """Validate a list of ``dimension/id`` component references.

    Args:
        value: Raw list from the catalog, or ``None``.
        where: Location text for error messages.

    Returns:
        Tuple of references.

    Raises:
        RegistryError: If the value is not a list of ``dimension/id`` strings.
    """
    if value is None:
        return ()
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise RegistryError(f"{where}: must be a list of dimension/id references")
    refs = tuple(item.strip() for item in value)
    for ref in refs:
        dimension, _, component_id = ref.partition("/")
        if dimension not in COMPONENT_DIMENSIONS or not _COMPONENT_ID.fullmatch(component_id):
            raise RegistryError(f"{where}: invalid component reference {ref!r}")
    return refs


def _settings(value: Any, where: str) -> tuple[tuple[str, str], ...]:
    """Validate configuration overrides contributed by one component.

    Args:
        value: Raw mapping from the catalog, or ``None``.
        where: Location text for error messages.

    Returns:
        Sorted tuple of key and value text.

    Raises:
        RegistryError: If a key is not a dotted configuration key or a value is not a scalar.
    """
    if value is None:
        return ()
    if not isinstance(value, Mapping):
        raise RegistryError(f"{where}: settings must be a mapping")
    items: list[tuple[str, str]] = []
    for key, raw in value.items():
        if not isinstance(key, str) or not _CONFIG_KEY.fullmatch(key):
            raise RegistryError(f"{where}: invalid settings key {key!r}")
        if isinstance(raw, bool):
            text = "true" if raw else "false"
        elif isinstance(raw, (int, float, str)):
            text = str(raw).strip()
        else:
            raise RegistryError(f"{where}: setting {key} must be a scalar")
        if not text:
            raise RegistryError(f"{where}: setting {key} must not be empty")
        items.append((key, text))
    return tuple(sorted(items))


def _digest_component(
    dimension: Dimension, component_id: str, module_digests: Mapping[str, str]
) -> str:
    """Compute the implementation digest of one component.

    Args:
        dimension: The component's dimension.
        component_id: Identifier of the component.
        module_digests: SHA-256 of each module, keyed by repository-relative path.

    Returns:
        Hex digest that changes when the component label or any module changes.
    """
    payload = {
        "dimension": dimension.name,
        "component": component_id,
        "version": dimension.version,
        "modules": dict(sorted(module_digests.items())),
    }
    return artifact_id("variant-component", payload).digest


def _module_digests(root: Path, modules: Iterable[str], where: str) -> dict[str, str]:
    """Hash each declared module under the repository root.

    Args:
        root: Repository root that module paths are relative to.
        modules: Repository-relative module paths.
        where: Location text for error messages.

    Returns:
        SHA-256 digest per module path.

    Raises:
        RegistryError: If a path is absolute, escapes the root or is not a file.
    """
    digests: dict[str, str] = {}
    resolved_root = root.resolve()
    for module in modules:
        candidate = Path(module)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise RegistryError(f"{where}: module path must be repository-relative: {module}")
        target = (resolved_root / candidate).resolve()
        if not target.is_relative_to(resolved_root) or not target.is_file():
            raise RegistryError(f"{where}: module is missing: {module}")
        digests[module] = file_sha256(target)
    return digests


def _parse_dimension(name: str, raw: Any, root: Path) -> Dimension:
    """Validate one dimension declaration.

    Args:
        name: Dimension name from the catalog.
        raw: Raw mapping for the dimension.
        root: Repository root for module hashing.

    Returns:
        The parsed dimension.

    Raises:
        RegistryError: If the declaration is malformed.
    """
    where = f"dimension {name}"
    if not isinstance(raw, Mapping) or set(raw) - _DIMENSION_KEYS:
        raise RegistryError(f"{where}: must be a mapping with known keys")
    kind = raw.get("kind")
    if kind == "value":
        if name not in VALUE_DIMENSIONS or raw.get("value_type") != "int":
            raise RegistryError(f"{where}: value dimensions must be int dimensions")
        minimum = raw.get("minimum")
        if not isinstance(minimum, int) or isinstance(minimum, bool) or minimum < 0:
            raise RegistryError(f"{where}: minimum must be a non-negative integer")
        identity = "run" if name == "seed" else "design"
        return Dimension(name, "value", identity, "v1", (), None, None, "int", minimum)
    if kind != "component" or name not in COMPONENT_DIMENSIONS:
        raise RegistryError(f"{where}: kind must be component for a component dimension")
    identity = str(raw.get("identity", ""))
    if identity not in _IDENTITY_KINDS:
        raise RegistryError(f"{where}: identity must be design or resume")
    version = raw.get("version")
    if not isinstance(version, str) or not version.strip():
        raise RegistryError(f"{where}: version must be a non-empty string")
    modules_raw = raw.get("modules")
    if not isinstance(modules_raw, list) or not modules_raw:
        raise RegistryError(f"{where}: modules must be a non-empty list")
    modules = tuple(str(item) for item in modules_raw)
    _module_digests(root, modules, where)
    source = raw.get("source")
    source_section: str | None = None
    source_fact: str | None = None
    if source is not None:
        if not isinstance(source, Mapping) or set(source) != {"section", "fact"}:
            raise RegistryError(f"{where}: source must declare section and fact")
        source_section = str(source["section"])
        source_fact = str(source["fact"])
        if source_fact not in RESOLVED_FACT_FIELDS:
            raise RegistryError(f"{where}: source fact {source_fact!r} is not a resolved fact")
    return Dimension(
        name,
        "component",
        identity,
        version.strip(),
        modules,
        source_section,
        source_fact,
        None,
        None,
    )


def _parse_component(raw: Any, index: int, dimensions: Mapping[str, Dimension]) -> Component:
    """Validate one registry entry.

    Args:
        raw: Raw mapping for the component.
        index: Position in the registry list, for error messages.
        dimensions: Declared dimensions.

    Returns:
        The parsed component.

    Raises:
        RegistryError: If the entry is malformed or names an unknown dimension.
    """
    where = f"registry entry {index}"
    if not isinstance(raw, Mapping) or set(raw) - _COMPONENT_KEYS:
        raise RegistryError(f"{where}: must be a mapping with known keys")
    missing = {"id", "dimension", "title", "description", "when"} - set(raw)
    if missing:
        raise RegistryError(f"{where}: missing keys {sorted(missing)}")
    dimension = str(raw["dimension"])
    component_id = str(raw["id"])
    where = f"component {dimension}/{component_id}"
    declared = dimensions.get(dimension)
    if declared is None or declared.kind != "component":
        raise RegistryError(f"{where}: dimension is not a declared component dimension")
    if declared.source_section is not None:
        raise RegistryError(f"{where}: dimension is derived from {declared.source_section}")
    if not _COMPONENT_ID.fullmatch(component_id):
        raise RegistryError(f"{where}: invalid component identifier")
    title = str(raw["title"]).strip()
    description = str(raw["description"]).strip()
    if not title or not description:
        raise RegistryError(f"{where}: title and description are required")
    when_raw = raw["when"]
    if not isinstance(when_raw, Mapping):
        raise RegistryError(f"{where}: when must be a mapping")
    when = tuple(
        sorted(
            (_when_key(str(key), where), _when_value(value, where))
            for key, value in when_raw.items()
        )
    )
    return Component(
        dimension=dimension,
        component_id=component_id,
        title=title,
        description=description,
        when=when,
        requires=_ref_list(raw.get("requires"), f"{where} requires"),
        requires_any=_ref_list(raw.get("requires_any"), f"{where} requires_any"),
        excludes=_ref_list(raw.get("excludes"), f"{where} excludes"),
        settings=_settings(raw.get("settings"), where),
    )


def _derived_components(dimension: Dimension, catalog: Mapping[str, Any]) -> tuple[Component, ...]:
    """Build the components a dimension takes from a catalog section.

    Args:
        dimension: Dimension whose components come from ``source_section``.
        catalog: Full catalog mapping.

    Returns:
        One component per entry, selected by equality on the source fact.

    Raises:
        RegistryError: If the section is missing or an entry is malformed.
    """
    section = catalog.get(dimension.source_section or "")
    entries: list[Mapping[str, Any]]
    if isinstance(section, Mapping) and section:
        entries = [
            {"id": key, **value} for key, value in section.items() if isinstance(value, Mapping)
        ]
        if len(entries) != len(section):
            raise RegistryError(f"dimension {dimension.name}: section entries must be mappings")
    elif isinstance(section, list) and section:
        entries = list(section)
    else:
        raise RegistryError(
            f"dimension {dimension.name}: section {dimension.source_section} is missing"
        )
    components: list[Component] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise RegistryError(f"dimension {dimension.name}: section entries must be mappings")
        component_id = str(entry.get("id", ""))
        if not _COMPONENT_ID.fullmatch(component_id):
            raise RegistryError(f"dimension {dimension.name}: invalid id {component_id!r}")
        title = str(entry.get("title", "")).strip()
        description = str(entry.get("description", "")).strip()
        if not title or not description:
            raise RegistryError(
                f"dimension {dimension.name}: {component_id} needs title and description"
            )
        components.append(
            Component(
                dimension=dimension.name,
                component_id=component_id,
                title=title,
                description=description,
                when=((str(dimension.source_fact), component_id),),
                requires=(),
                requires_any=(),
                excludes=(),
                settings=(),
            )
        )
    return tuple(components)


def load_component_registry(catalog: Mapping[str, Any], *, root: Path) -> ComponentRegistry:
    """Validate the catalog component section and compute implementation digests.

    Args:
        catalog: Parsed ``config/variant_catalog.yaml``, including ``components``,
            ``architectures`` and ``algorithms``.
        root: Repository root that declared module paths are relative to.

    Returns:
        Immutable registry with every component and its implementation digest.

    Raises:
        RegistryError: If the schema, a reference, a module or a selection rule is invalid.
    """
    section = catalog.get("components")
    if not isinstance(section, Mapping):
        raise RegistryError("catalog must contain a components mapping")
    if set(section) - _SECTION_KEYS:
        raise RegistryError(f"unknown components keys: {sorted(set(section) - _SECTION_KEYS)}")
    if section.get("schema_version") != REGISTRY_SCHEMA_VERSION:
        raise RegistryError(f"components schema_version must be {REGISTRY_SCHEMA_VERSION}")

    raw_dimensions = section.get("dimensions")
    if not isinstance(raw_dimensions, Mapping):
        raise RegistryError("components.dimensions must be a mapping")
    known = set(COMPONENT_DIMENSIONS) | set(VALUE_DIMENSIONS)
    if set(raw_dimensions) != known:
        raise RegistryError(
            f"components.dimensions must declare exactly {sorted(known)}; "
            f"got {sorted(map(str, raw_dimensions))}"
        )
    dimensions = {
        str(name): _parse_dimension(str(name), raw, root) for name, raw in raw_dimensions.items()
    }
    variant_fields = _name_list(section.get("variant_fields"), "variant_fields")
    defaults_fields = _name_list(section.get("defaults_fields"), "defaults_fields")

    raw_registry = section.get("registry")
    if not isinstance(raw_registry, list):
        raise RegistryError("components.registry must be a list")
    explicit = [_parse_component(raw, index, dimensions) for index, raw in enumerate(raw_registry)]
    derived: list[Component] = []
    for dimension in dimensions.values():
        if dimension.source_section is not None:
            derived.extend(_derived_components(dimension, catalog))

    components: dict[str, Component] = {}
    for component in [*explicit, *derived]:
        if component.key in components:
            raise RegistryError(f"component is registered more than once: {component.key}")
        components[component.key] = component
    for component in components.values():
        for ref in (*component.requires, *component.requires_any, *component.excludes):
            if ref not in components:
                raise RegistryError(f"{component.key} references unregistered {ref}")

    by_dimension: dict[str, list[Component]] = {name: [] for name in COMPONENT_DIMENSIONS}
    for component in components.values():
        by_dimension[component.dimension].append(component)
    for name in COMPONENT_DIMENSIONS:
        if not by_dimension[name]:
            raise RegistryError(f"component dimension {name} has no registered components")

    digests: dict[str, str] = {}
    for component in components.values():
        dimension = dimensions[component.dimension]
        module_digests = _module_digests(root, dimension.modules, component.key)
        digests[component.key] = _digest_component(
            dimension, component.component_id, module_digests
        )

    execution_keys = frozenset(
        key
        for component in components.values()
        if component.dimension in {"backend", "performance_profile"}
        for key, _ in component.settings
    )
    return ComponentRegistry(
        dimensions=MappingProxyType(dimensions),
        components=MappingProxyType(components),
        by_dimension=MappingProxyType({k: tuple(v) for k, v in by_dimension.items()}),
        variant_fields=frozenset(variant_fields),
        defaults_fields=frozenset(defaults_fields),
        implementation_digests=MappingProxyType(digests),
        execution_keys=execution_keys,
    )


def _name_list(value: Any, where: str) -> tuple[str, ...]:
    """Validate a list of unique field names.

    Args:
        value: Raw list from the catalog.
        where: Location text for error messages.

    Returns:
        Tuple of names.

    Raises:
        RegistryError: If the value is not a list of unique non-empty strings.
    """
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise RegistryError(f"components.{where} must be a list of names")
    if len(set(value)) != len(value):
        raise RegistryError(f"components.{where} must not repeat names")
    return tuple(value)


def _matches(when: Sequence[tuple[str, str | None]], facts: Mapping[str, str | None]) -> bool:
    """Return whether every condition of a selection rule holds.

    Args:
        when: Sorted conditions from a component.
        facts: Facts of one variant; absent keys read as ``None``.

    Returns:
        True when each fact equals its condition.
    """
    return all(facts.get(key) == expected for key, expected in when)


def select_components(
    registry: ComponentRegistry, facts: Mapping[str, str | None]
) -> dict[str, str]:
    """Select exactly one component per component dimension from facts.

    Args:
        registry: Validated registry.
        facts: Resolved facts for one variant.

    Returns:
        Component identifier per component dimension.

    Raises:
        RegistryError: If a dimension matches zero or several components.
    """
    selected: dict[str, str] = {}
    for dimension in COMPONENT_DIMENSIONS:
        matches = [
            component
            for component in registry.by_dimension[dimension]
            if _matches(component.when, facts)
        ]
        if len(matches) != 1:
            names = [component.key for component in matches]
            raise RegistryError(
                f"dimension {dimension} matched {len(matches)} components {names} for facts "
                f"{ {k: v for k, v in facts.items() if v is not None} }"
            )
        selected[dimension] = matches[0].component_id
    return selected


def compatibility_violations(
    registry: ComponentRegistry, selection: Mapping[str, str]
) -> tuple[str, ...]:
    """Check the compatibility predicates of a selection.

    Args:
        registry: Validated registry.
        selection: Component identifier per component dimension.

    Returns:
        Human-readable violations; empty when the selection is compatible.
    """
    chosen = {f"{dimension}/{component_id}" for dimension, component_id in selection.items()}
    issues: list[str] = []
    for dimension, component_id in sorted(selection.items()):
        component = registry.component(dimension, component_id)
        for ref in component.requires:
            if ref not in chosen:
                issues.append(f"{component.key} requires {ref}")
        if component.requires_any and not any(ref in chosen for ref in component.requires_any):
            issues.append(f"{component.key} requires one of {list(component.requires_any)}")
        for ref in component.excludes:
            if ref in chosen:
                issues.append(f"{component.key} excludes {ref}")
    return tuple(issues)


def compatibility_matrix(
    registry: ComponentRegistry,
    row_dimension: str,
    column_dimension: str,
    base_selection: Mapping[str, str],
) -> dict[str, dict[str, tuple[str, ...]]]:
    """Mark each row and column pair as compatible when some completion satisfies the predicates.

    A completion chooses components for every other dimension that any predicate
    refers to; dimensions without predicates are taken from ``base_selection``. A
    cell is compatible when at least one completion has no violation. An
    incompatible cell reports the violations of the base completion.

    Args:
        registry: Validated registry.
        row_dimension: Component dimension for the rows.
        column_dimension: Component dimension for the columns; must differ from the rows.
        base_selection: Complete selection supplying the dimensions without predicates.

    Returns:
        Violations per (row, column) pair; an empty tuple means compatible.

    Raises:
        RegistryError: If a dimension is unknown or the two dimensions are the same.
    """
    if row_dimension == column_dimension:
        raise RegistryError("a compatibility matrix needs two different dimensions")
    for dimension in (row_dimension, column_dimension):
        if dimension not in COMPONENT_DIMENSIONS:
            raise RegistryError(f"not a component dimension: {dimension}")
    predicate_dimensions: set[str] = set()
    for component in registry.components.values():
        if component.requires or component.requires_any or component.excludes:
            predicate_dimensions.add(component.dimension)
            for ref in (*component.requires, *component.requires_any, *component.excludes):
                predicate_dimensions.add(ref.partition("/")[0])
    held = sorted(
        dimension
        for dimension in predicate_dimensions
        if dimension not in {row_dimension, column_dimension}
    )
    completions = list(itertools.product(*(registry.by_dimension[dimension] for dimension in held)))
    matrix: dict[str, dict[str, tuple[str, ...]]] = {}
    for row in registry.by_dimension[row_dimension]:
        cells: dict[str, tuple[str, ...]] = {}
        for column in registry.by_dimension[column_dimension]:
            fixed = {
                **base_selection,
                row_dimension: row.component_id,
                column_dimension: column.component_id,
            }
            compatible = any(
                not compatibility_violations(
                    registry,
                    {**fixed, **{d.dimension: d.component_id for d in combo}},
                )
                for combo in completions
            )
            cells[column.component_id] = (
                () if compatible else compatibility_violations(registry, fixed)
            )
        matrix[row.component_id] = cells
    return matrix


def parse_override(item: str) -> tuple[str, str]:
    """Split one ``key=value`` configuration override.

    Args:
        item: Override text.

    Returns:
        Key and value, both stripped.

    Raises:
        RegistryError: If the text is not ``key=value`` with a dotted key.
    """
    key, separator, value = item.partition("=")
    key = key.strip()
    value = value.strip()
    if not separator or not value or not _CONFIG_KEY.fullmatch(key):
        raise RegistryError(f"invalid override {item!r}; expected dotted.key=value")
    return key, value


def overlay_overrides(base: Mapping[str, str], items: Iterable[str]) -> dict[str, str]:
    """Apply ordered overrides on top of a mapping; the last value for a key wins.

    Args:
        base: Overrides already in effect.
        items: ``key=value`` strings in application order.

    Returns:
        New mapping with the overrides applied.
    """
    merged = dict(base)
    for item in items:
        key, value = parse_override(item)
        merged[key] = value
    return merged


def compose_settings(
    registry: ComponentRegistry,
    selection: Mapping[str, str],
    run_overrides: Sequence[str] = (),
) -> dict[str, str]:
    """Compose selected component settings and run-scoped overrides.

    Components apply in dimension order. Two selected components that set the same
    key to different values are a conflict; run-scoped overrides are applied last.

    Args:
        registry: Validated registry.
        selection: Component identifier per component dimension.
        run_overrides: Run-scoped ``key=value`` overrides, applied last.

    Returns:
        Composed configuration overrides.

    Raises:
        RegistryError: If two selected components conflict.
    """
    composed: dict[str, tuple[str, str]] = {}
    for dimension in COMPONENT_DIMENSIONS:
        if dimension not in selection:
            continue
        component = registry.component(dimension, selection[dimension])
        for key, value in component.settings:
            previous = composed.get(key)
            if previous is not None and previous[0] != value:
                raise RegistryError(
                    f"conflicting settings for {key}: {previous[1]} and {component.key}"
                )
            composed[key] = (value, component.key)
    values = {key: value for key, (value, _) in composed.items()}
    return overlay_overrides(values, run_overrides)


def _canonical_mapping(values: Mapping[str, str]) -> dict[str, str]:
    """Return a sorted copy of a string mapping for hashing.

    Args:
        values: Configuration overrides.

    Returns:
        Sorted dictionary.
    """
    return {key: values[key] for key in sorted(values)}


def build_effective_variant(
    registry: ComponentRegistry,
    *,
    name: str,
    selection: Mapping[str, str],
    budget: int,
    seeds: Sequence[int],
    overrides: Mapping[str, str],
    parameters: Mapping[str, Mapping[str, Any]] | None = None,
    identity_complete: bool = True,
) -> EffectiveVariant:
    """Validate a selection and compute the immutable effective variant.

    Args:
        registry: Validated registry.
        name: Variant name or synthetic label.
        selection: Component identifier per component dimension.
        budget: Training budget in environment steps.
        seeds: Seeds the variant declares.
        overrides: Complete effective configuration overrides.
        parameters: Declared design parameters keyed by dimension.
        identity_complete: False when an input was not content-hashed.

    Returns:
        The effective variant with its design digest.

    Raises:
        RegistryError: If the selection, a value or a compatibility predicate is invalid.
    """
    if set(selection) != set(COMPONENT_DIMENSIONS):
        raise RegistryError(
            f"{name}: selection must name exactly the dimensions {list(COMPONENT_DIMENSIONS)}"
        )
    violations = compatibility_violations(registry, selection)
    if violations:
        raise RegistryError(f"{name}: " + "; ".join(violations))
    _check_value("budget", budget, registry)
    seed_values = tuple(seeds)
    if not seed_values:
        raise RegistryError(f"{name}: at least one seed is required")
    for seed in seed_values:
        _check_value("seed", seed, registry)
    if len(set(seed_values)) != len(seed_values):
        raise RegistryError(f"{name}: seeds must be unique")

    design_overrides = {k: v for k, v in overrides.items() if k not in registry.execution_keys}
    execution_overrides = {k: v for k, v in overrides.items() if k in registry.execution_keys}
    implementation = {
        dimension: registry.implementation_digests[f"{dimension}/{component_id}"]
        for dimension, component_id in selection.items()
    }
    parameter_map = {key: dict(value) for key, value in (parameters or {}).items()}
    design_components = {
        dimension: {"component": component_id, "implementation": implementation[dimension]}
        for dimension, component_id in sorted(selection.items())
        if registry.dimensions[dimension].identity == "design"
    }
    design_payload = {
        "components": design_components,
        "budget": budget,
        "overrides": _canonical_mapping(design_overrides),
        "parameters": parameter_map,
        "identity_complete": identity_complete,
    }
    design_id = artifact_id("variant-design", design_payload).digest
    resume_selection = {
        dimension: component_id
        for dimension, component_id in selection.items()
        if registry.dimensions[dimension].identity == "resume"
    }
    return EffectiveVariant(
        name=name,
        selection=MappingProxyType(dict(selection)),
        budget=budget,
        seeds=seed_values,
        design_overrides=MappingProxyType(_canonical_mapping(design_overrides)),
        execution_overrides=MappingProxyType(_canonical_mapping(execution_overrides)),
        parameters=MappingProxyType({k: MappingProxyType(v) for k, v in parameter_map.items()}),
        implementation_digests=MappingProxyType(implementation),
        design_id=design_id,
        identity_complete=identity_complete,
        resume_selection=MappingProxyType(
            {
                dimension: f"{component_id}@{implementation[dimension]}"
                for dimension, component_id in sorted(resume_selection.items())
            }
        ),
    )


def _check_value(dimension: str, value: int, registry: ComponentRegistry) -> None:
    """Check one integer value dimension against its declared minimum.

    Args:
        dimension: Value dimension name.
        value: Candidate value.
        registry: Validated registry.

    Raises:
        RegistryError: If the value is not an int at or above the minimum.
    """
    declared = registry.dimensions[dimension]
    if isinstance(value, bool) or not isinstance(value, int) or declared.minimum is None:
        raise RegistryError(f"{dimension} must be an integer")
    if value < declared.minimum:
        raise RegistryError(f"{dimension} must be at least {declared.minimum}, got {value}")


def _run_identity(effective: EffectiveVariant, seed: int) -> RunIdentity:
    """Compute the run and resume digests for one seed.

    Args:
        effective: Effective variant with its design digest.
        seed: Seed of the run.

    Returns:
        The identity of that run.
    """
    run_id = artifact_id("variant-run", {"design": effective.design_id, "seed": seed}).digest
    resume_id = artifact_id(
        "variant-resume",
        {
            "run": run_id,
            "resume_selection": dict(effective.resume_selection),
            "execution_overrides": dict(effective.execution_overrides),
        },
    ).digest
    return RunIdentity(design_id=effective.design_id, seed=seed, run_id=run_id, resume_id=resume_id)


def attempt_key(identity: RunIdentity, attempt: int) -> str:
    """Name one attempt of a run; attempt keys are not part of any identity.

    Args:
        identity: Identity of the run.
        attempt: One-based attempt number.

    Returns:
        A key that is unique per run and attempt.

    Raises:
        RegistryError: If the attempt number is below one.
    """
    if attempt < 1:
        raise RegistryError("attempt numbers start at 1")
    return f"{identity.resume_id}/attempt-{attempt:03d}"


def compose_variant(
    registry: ComponentRegistry,
    *,
    name: str,
    selection: Mapping[str, str],
    budget: int,
    seeds: Sequence[int],
    run_overrides: Sequence[str] = (),
    parameters: Mapping[str, Mapping[str, Any]] | None = None,
) -> EffectiveVariant:
    """Compose a variant from explicit component selections and run overrides.

    Args:
        registry: Validated registry.
        name: Synthetic label for the composed variant.
        selection: Component identifier per component dimension.
        budget: Training budget in environment steps.
        seeds: Seeds the variant declares.
        run_overrides: Run-scoped ``key=value`` overrides, applied last.
        parameters: Declared design parameters keyed by dimension.

    Returns:
        The effective variant.

    Raises:
        RegistryError: If the composition is invalid.
    """
    overrides = compose_settings(registry, selection, run_overrides)
    return build_effective_variant(
        registry,
        name=name,
        selection=selection,
        budget=budget,
        seeds=seeds,
        overrides=overrides,
        parameters=parameters,
    )


def legacy_facts(
    resolved: Mapping[str, Any], overrides: Mapping[str, str]
) -> dict[str, str | None]:
    """Build selection facts from a legacy resolution and its effective overrides.

    Args:
        resolved: Output of the legacy variant resolver.
        overrides: Normalized effective overrides.

    Returns:
        Facts keyed by resolved field name and ``override.<key>``.
    """
    facts: dict[str, str | None] = {
        field_name: _fact_text(resolved.get(field_name)) for field_name in RESOLVED_FACT_FIELDS
    }
    facts.update({f"{OVERRIDE_FACT_PREFIX}{key}": value for key, value in overrides.items()})
    return facts


def plan_comparison_runs(
    families: Sequence[Mapping[str, Any]],
    effective: Mapping[str, EffectiveVariant],
) -> RunPlan:
    """Deduplicate the runs of comparison families on their full run identity.

    A run that several arms share is planned once; every comparison that reports
    it is kept in its memberships.

    Args:
        families: Comparison families with ``id`` and ``entries`` (``variant``, ``label``).
        effective: Effective variants keyed by variant name.

    Returns:
        The deduplicated run plan.

    Raises:
        RegistryError: If an arm names a variant without an effective configuration, or its
            identity is incomplete.
    """
    grouped: dict[str, tuple[RunIdentity, list[str], list[Membership]]] = {}
    arm_memberships = 0
    for family in families:
        family_id = str(family["id"])
        for entry in family["entries"]:
            variant = str(entry["variant"])
            label = str(entry["label"])
            variant_effective = effective.get(variant)
            if variant_effective is None:
                raise RegistryError(f"arm {variant} has no effective configuration")
            if not variant_effective.identity_complete:
                # An input was not content-hashed (for example a missing checkpoint). Such a run
                # has no reproducible identity, so it is refused at planning time (B3, Update 44).
                raise RegistryError(
                    f"arm {variant} has an incomplete identity: an input is not content-hashed"
                )
            for seed in variant_effective.seeds:
                identity = variant_effective.run_identity(seed)
                arm_memberships += 1
                # The resume identity includes the run digest and the backend selection,
                # so arms that differ only by backend remain separate runs.
                slot = grouped.get(identity.resume_id)
                if slot is None:
                    slot = (identity, [], [])
                    grouped[identity.resume_id] = slot
                _, variants, memberships = slot
                if variant not in variants:
                    variants.append(variant)
                membership = Membership(family_id=family_id, label=label, variant=variant)
                if membership not in memberships:
                    memberships.append(membership)
    runs = tuple(
        PlannedRun(identity=identity, variants=tuple(variants), memberships=tuple(memberships))
        for identity, variants, memberships in grouped.values()
    )
    return RunPlan(runs=runs, arm_memberships=arm_memberships)


def parse_manifest(data: Mapping[str, Any], registry: ComponentRegistry) -> Manifest:
    """Validate an explicit comparison manifest.

    Args:
        data: Mapping with ``axes``, optional ``fixed`` and optional ``bundles``.
        registry: Validated registry.

    Returns:
        The validated manifest.

    Raises:
        RegistryError: If an axis, value, bundle or coverage requirement is invalid.
    """
    if set(data) - {"schema_version", "axes", "fixed", "bundles"}:
        raise RegistryError(
            f"unknown manifest keys: {sorted(set(data) - {'schema_version', 'axes', 'fixed', 'bundles'})}"
        )
    if data.get("schema_version", REGISTRY_SCHEMA_VERSION) != REGISTRY_SCHEMA_VERSION:
        raise RegistryError("manifest schema_version is not supported")
    raw_bundles = data.get("bundles") or {}
    bundles: dict[str, dict[str, str]] = {}
    for bundle_name, members in raw_bundles.items():
        if not isinstance(members, Mapping) or not members:
            raise RegistryError(f"bundle {bundle_name} must map dimensions to components")
        bundle: dict[str, str] = {}
        for dimension, component_id in members.items():
            registry.component(str(dimension), str(component_id))
            bundle[str(dimension)] = str(component_id)
        bundles[str(bundle_name)] = bundle

    axes: dict[str, tuple[str | int, ...]] = {}
    for axis, values in (data.get("axes") or {}).items():
        if not isinstance(values, list) or not values:
            raise RegistryError(f"axis {axis} must list at least one value")
        axes[str(axis)] = tuple(
            _axis_value(str(axis), value, registry, bundles) for value in values
        )
    fixed: dict[str, str | int] = {}
    for key, value in (data.get("fixed") or {}).items():
        fixed[str(key)] = _axis_value(str(key), value, registry, bundles)

    covered: set[str] = set(fixed)
    for axis in axes:
        if axis == "bundle":
            for bundle in bundles.values():
                covered.update(bundle)
        else:
            covered.add(axis)
    overlap = set(fixed) & set(axes)
    if overlap:
        raise RegistryError(f"dimensions both fixed and on an axis: {sorted(overlap)}")
    if "bundle" in axes and any(
        name in axes or name in fixed for bundle in bundles.values() for name in bundle
    ):
        raise RegistryError("bundle dimensions must not also appear on an axis or in fixed")
    missing = set(COMPONENT_DIMENSIONS) | set(VALUE_DIMENSIONS)
    missing -= covered
    if missing:
        raise RegistryError(f"manifest leaves dimensions unspecified: {sorted(missing)}")
    return Manifest(
        axes=MappingProxyType(axes),
        fixed=MappingProxyType(fixed),
        bundles=MappingProxyType({k: MappingProxyType(v) for k, v in bundles.items()}),
    )


def _axis_value(
    axis: str,
    value: Any,
    registry: ComponentRegistry,
    bundles: Mapping[str, Mapping[str, str]],
) -> str | int:
    """Validate one manifest value against its axis.

    Args:
        axis: Axis or fixed-dimension name.
        value: Raw value.
        registry: Validated registry.
        bundles: Bundle definitions parsed so far.

    Returns:
        The validated value.

    Raises:
        RegistryError: If the value is not valid for the axis.
    """
    if axis == "bundle":
        if str(value) not in bundles:
            raise RegistryError(f"unknown bundle {value!r}")
        return str(value)
    if axis in VALUE_DIMENSIONS:
        _check_value(axis, value, registry)
        return int(value)
    if axis in COMPONENT_DIMENSIONS:
        registry.component(axis, str(value))
        return str(value)
    raise RegistryError(f"unknown manifest axis {axis!r}")


def expand_manifest(
    registry: ComponentRegistry, manifest: Manifest, *, name_prefix: str = "manifest"
) -> Expansion:
    """Expand explicit axes and keep only combinations that pass every predicate.

    Args:
        registry: Validated registry.
        manifest: Validated manifest.
        name_prefix: Label prefix for accepted variants.

    Returns:
        Accepted single-seed effective variants and counted rejection reasons.
    """
    axis_names = sorted(manifest.axes)
    axis_values = [manifest.axes[axis] for axis in axis_names]
    candidates = 1
    for values in axis_values:
        candidates *= len(values)
    accepted: list[EffectiveVariant] = []
    rejected: Counter[str] = Counter()
    for index, combo in enumerate(itertools.product(*axis_values)):
        selection: dict[str, str] = {}
        budget: int | None = None
        seed: int | None = None
        for key, value in manifest.fixed.items():
            if key == "budget":
                budget = int(value)
            elif key == "seed":
                seed = int(value)
            else:
                selection[key] = str(value)
        for axis, value in zip(axis_names, combo, strict=True):
            if axis == "bundle":
                selection.update(manifest.bundles[str(value)])
            elif axis == "budget":
                budget = int(value)
            elif axis == "seed":
                seed = int(value)
            else:
                selection[axis] = str(value)
        if budget is None or seed is None:
            raise RegistryError("manifest must fix or axis-select budget and seed")
        violations = compatibility_violations(registry, selection)
        if violations:
            rejected["; ".join(violations)] += 1
            continue
        accepted.append(
            compose_variant(
                registry,
                name=f"{name_prefix}-{index:06d}",
                selection=selection,
                budget=budget,
                seeds=(seed,),
            )
        )
    return Expansion(
        candidates=candidates, accepted=tuple(accepted), rejected=MappingProxyType(dict(rejected))
    )


__all__ = [
    "COMPONENT_DIMENSIONS",
    "RESOLVED_FACT_FIELDS",
    "VALUE_DIMENSIONS",
    "Component",
    "ComponentRegistry",
    "Dimension",
    "EffectiveVariant",
    "Expansion",
    "Manifest",
    "Membership",
    "PlannedRun",
    "RegistryError",
    "RunIdentity",
    "RunPlan",
    "attempt_key",
    "build_effective_variant",
    "compatibility_matrix",
    "compatibility_violations",
    "compose_settings",
    "compose_variant",
    "expand_manifest",
    "legacy_facts",
    "load_component_registry",
    "overlay_overrides",
    "parse_manifest",
    "parse_override",
    "plan_comparison_runs",
    "select_components",
]
