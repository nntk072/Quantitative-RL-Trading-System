"""Component registry: schema, selection, compatibility, composition, identity and expansion."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from configuration.paths import repository_root
from training.configuration.variant_registry import (
    RegistryError,
    attempt_key,
    build_effective_variant,
    compatibility_matrix,
    compatibility_violations,
    compose_settings,
    compose_variant,
    expand_manifest,
    load_component_registry,
    overlay_overrides,
    parse_manifest,
    plan_comparison_runs,
    select_components,
)

ROOT = repository_root(__file__)
FIXTURES = ROOT / "tests" / "fixtures" / "variant_registry"
SYNTHETIC_CATALOG = FIXTURES / "synthetic_catalog.yaml"
LARGE_MANIFEST = FIXTURES / "large_manifest.yaml"

SYNTHETIC_SELECTION = {
    "dataset": "continuous",
    "fold": "holdout",
    "fit_scope": "train_only",
    "feature_set": "full_features",
    "observation": "base_obs",
    "action_schema": "discrete_actions",
    "encoder": "enc_a",
    "algorithm": "alg_a",
    "reward": "dsr",
    "execution": "flat_exec",
    "risk": "static_risk",
    "backend": "be_auto",
    "performance_profile": "pf_subproc",
}


def _catalog() -> dict[str, Any]:
    """Load the synthetic catalog fixture as a mutable copy.

    Returns:
        Parsed fixture mapping.
    """
    return copy.deepcopy(yaml.safe_load(SYNTHETIC_CATALOG.read_text(encoding="utf-8")))


@pytest.fixture
def synthetic_registry():
    """Return the validated synthetic registry built from the fixture.

    Returns:
        The component registry.
    """
    return load_component_registry(_catalog(), root=ROOT)


def _selection(**overrides: str) -> dict[str, str]:
    """Return the default synthetic selection with named dimensions replaced.

    Args:
        **overrides: Component identifiers keyed by dimension.

    Returns:
        A complete selection.
    """
    return {**SYNTHETIC_SELECTION, **overrides}


def test_synthetic_catalog_registers_each_component_once(synthetic_registry) -> None:
    assert len(synthetic_registry.components) == 35
    assert len(synthetic_registry.by_dimension["encoder"]) == 6
    assert len(synthetic_registry.by_dimension["algorithm"]) == 4
    assert set(synthetic_registry.implementation_digests) == set(synthetic_registry.components)


def test_execution_keys_come_only_from_resume_scope_dimensions(synthetic_registry) -> None:
    assert synthetic_registry.execution_keys == frozenset({"device", "env.vector_backend"})


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c: c["components"].update({"unknown": 1}), "unknown components keys"),
        (lambda c: c["components"]["dimensions"].pop("reward"), "exactly"),
        (
            lambda c: c["components"]["dimensions"]["reward"].update({"modules": ["../escape.py"]}),
            "repository-relative",
        ),
        (
            lambda c: c["components"]["dimensions"]["reward"].update(
                {"modules": ["does/not/exist.py"]}
            ),
            "missing",
        ),
        (
            lambda c: c["components"]["registry"].append(
                copy.deepcopy(c["components"]["registry"][0])
            ),
            "more than once",
        ),
        (
            lambda c: c["components"]["registry"][0].update({"when": {"not_a_fact": "x"}}),
            "unknown selection fact",
        ),
        (
            lambda c: c["components"]["registry"][0].update({"when": {"strategy_actions": 1}}),
            "quoted strings",
        ),
        (
            lambda c: c["components"]["registry"][0].update({"requires": ["reward/missing"]}),
            "unregistered",
        ),
        (
            lambda c: c["components"]["registry"][0].update({"requires": ["not a ref"]}),
            "invalid component reference",
        ),
        (
            lambda c: c["components"]["registry"][0].update({"settings": {"Bad Key": "x"}}),
            "invalid settings key",
        ),
        (
            lambda c: c["components"]["registry"][0].update(
                {"dimension": "encoder", "id": "explicit_encoder"}
            ),
            "derived from",
        ),
        (lambda c: c["components"]["registry"][0].update({"title": " "}), "title and description"),
        (lambda c: c["components"]["dimensions"]["budget"].update({"minimum": -1}), "minimum"),
        (
            lambda c: c["components"]["dimensions"]["fit_scope"].update({"identity": "run"}),
            "identity",
        ),
    ],
)
def test_schema_rejects_invalid_registry_data(mutate, message: str) -> None:
    catalog = _catalog()
    mutate(catalog)
    with pytest.raises(RegistryError, match=message):
        load_component_registry(catalog, root=ROOT)


def test_schema_rejects_dimension_without_components(synthetic_registry) -> None:
    catalog = _catalog()
    catalog["components"]["registry"] = [
        entry for entry in catalog["components"]["registry"] if entry["dimension"] != "risk"
    ]
    with pytest.raises(RegistryError, match="dimension risk has no registered components"):
        load_component_registry(catalog, root=ROOT)


def test_schema_rejects_a_module_that_is_not_a_file(tmp_path: Path) -> None:
    catalog = _catalog()
    catalog["components"]["dimensions"]["reward"]["modules"] = ["missing_module.py"]
    with pytest.raises(RegistryError, match="module is missing"):
        load_component_registry(catalog, root=tmp_path)


def test_selection_rejects_an_ambiguous_dimension(synthetic_registry) -> None:
    # Every synthetic component has an empty rule, so each dimension matches several.
    with pytest.raises(RegistryError, match="dimension dataset matched 2 components"):
        select_components(synthetic_registry, {})


def test_requires_and_excludes_are_reported(synthetic_registry) -> None:
    fitted_without_fit = _selection(feature_set="full_features", fit_scope="none")
    assert "feature_set/full_features excludes fit_scope/none" in compatibility_violations(
        synthetic_registry, fitted_without_fit
    )
    default_without_train_only = _selection(feature_set="default_features", fit_scope="none")
    assert any(
        "requires fit_scope/train_only" in issue
        for issue in compatibility_violations(synthetic_registry, default_without_train_only)
    )


def test_requires_any_is_satisfied_by_one_alternative(synthetic_registry) -> None:
    flat_overlay = _selection(
        action_schema="overlay_actions", feature_set="full_features", execution="sl_tp_exec"
    )
    assert compatibility_violations(synthetic_registry, flat_overlay) == ()
    overlay_without_features = _selection(
        action_schema="overlay_actions", feature_set="default_features", execution="sl_tp_exec"
    )
    assert any(
        "requires one of" in issue
        for issue in compatibility_violations(synthetic_registry, overlay_without_features)
    )


def test_compose_settings_applies_components_then_run_overrides(synthetic_registry) -> None:
    composed = compose_settings(
        synthetic_registry,
        _selection(performance_profile="pf_serial", backend="be_cpu"),
        ["env.vector_backend=sharded_bundle"],
    )
    assert composed == {"device": "cpu", "env.vector_backend": "sharded_bundle"}


def test_compose_settings_rejects_conflicting_component_settings() -> None:
    catalog = _catalog()
    catalog["components"]["registry"].append(
        {
            "id": "pf_conflict",
            "dimension": "performance_profile",
            "title": "Conflict",
            "description": "Sets the backend to a value another component sets differently.",
            "when": {},
            "settings": {"device": "gpu"},
        }
    )
    registry = load_component_registry(catalog, root=ROOT)
    with pytest.raises(RegistryError, match="conflicting settings for device"):
        compose_settings(registry, _selection(backend="be_cpu", performance_profile="pf_conflict"))


def test_overlay_last_value_wins_and_bad_items_are_rejected() -> None:
    assert overlay_overrides({"a.b": "1"}, ["a.b=2", "c.d=3", "a.b=4"]) == {"a.b": "4", "c.d": "3"}
    with pytest.raises(RegistryError, match="expected dotted.key=value"):
        overlay_overrides({}, ["no_equals_sign"])
    with pytest.raises(RegistryError, match="expected dotted.key=value"):
        overlay_overrides({}, ["bad key=1"])


def test_identity_is_stable_across_repeated_builds_and_catalog_order(synthetic_registry) -> None:
    first = compose_variant(
        synthetic_registry, name="x", selection=SYNTHETIC_SELECTION, budget=500, seeds=(3, 4)
    )
    second = compose_variant(
        synthetic_registry, name="y", selection=SYNTHETIC_SELECTION, budget=500, seeds=(3, 4)
    )
    assert first.design_id == second.design_id
    assert first.run_identity(3) == second.run_identity(3)

    catalog = _catalog()
    catalog["components"]["registry"] = list(reversed(catalog["components"]["registry"]))
    reordered = load_component_registry(catalog, root=ROOT)
    shuffled = compose_variant(
        reordered, name="z", selection=SYNTHETIC_SELECTION, budget=500, seeds=(3, 4)
    )
    assert shuffled.design_id == first.design_id
    assert shuffled.run_identity(4).run_id == first.run_identity(4).run_id


def test_identity_separates_design_seed_and_resume_scope(synthetic_registry) -> None:
    base = compose_variant(
        synthetic_registry, name="base", selection=SYNTHETIC_SELECTION, budget=500, seeds=(1, 2)
    )
    seed_one = base.run_identity(1)
    seed_two = base.run_identity(2)
    assert seed_one.design_id == seed_two.design_id
    assert seed_one.run_id != seed_two.run_id
    assert seed_one.resume_id != seed_two.resume_id

    cpu = compose_variant(
        synthetic_registry,
        name="cpu",
        selection=_selection(backend="be_cpu"),
        budget=500,
        seeds=(1,),
    )
    assert cpu.design_id == base.design_id
    assert cpu.run_identity(1).run_id == seed_one.run_id
    assert cpu.run_identity(1).resume_id != seed_one.resume_id


def test_identity_changes_when_design_inputs_change(synthetic_registry) -> None:
    base = compose_variant(
        synthetic_registry, name="base", selection=SYNTHETIC_SELECTION, budget=500, seeds=(1,)
    )
    longer = compose_variant(
        synthetic_registry, name="longer", selection=SYNTHETIC_SELECTION, budget=501, seeds=(1,)
    )
    overridden = compose_variant(
        synthetic_registry,
        name="overridden",
        selection=SYNTHETIC_SELECTION,
        budget=500,
        seeds=(1,),
        run_overrides=["env.n_envs=4"],
    )
    other_reward = compose_variant(
        synthetic_registry,
        name="reward",
        selection=_selection(reward="pnl"),
        budget=500,
        seeds=(1,),
    )
    assert (
        len({base.design_id, longer.design_id, overridden.design_id, other_reward.design_id}) == 4
    )


def test_identity_changes_when_an_implementation_module_changes(tmp_path: Path) -> None:
    (tmp_path / "implementation").mkdir()
    changing = tmp_path / "implementation" / "rewards.py"
    changing.write_text("VERSION = 1\n", encoding="utf-8")
    (tmp_path / "implementation" / "stable.py").write_text("STABLE = 1\n", encoding="utf-8")
    catalog = _catalog()
    for dimension in catalog["components"]["dimensions"].values():
        if dimension["kind"] == "component":
            dimension["modules"] = ["implementation/stable.py"]
    catalog["components"]["dimensions"]["reward"]["modules"] = ["implementation/rewards.py"]
    before = load_component_registry(catalog, root=tmp_path)
    changing.write_text("VERSION = 2\n", encoding="utf-8")
    after = load_component_registry(catalog, root=tmp_path)
    assert before.implementation_digests["reward/dsr"] != after.implementation_digests["reward/dsr"]
    assert (
        before.implementation_digests["fit_scope/train_only"]
        == after.implementation_digests["fit_scope/train_only"]
    )


def test_undeclared_seed_is_rejected(synthetic_registry) -> None:
    variant = compose_variant(
        synthetic_registry, name="one", selection=SYNTHETIC_SELECTION, budget=10, seeds=(5,)
    )
    with pytest.raises(RegistryError, match="seed 6 is not declared"):
        variant.run_identity(6)


def test_scalar_values_are_validated(synthetic_registry) -> None:
    with pytest.raises(RegistryError, match="budget must be at least 1"):
        build_effective_variant(
            synthetic_registry,
            name="bad",
            selection=SYNTHETIC_SELECTION,
            budget=0,
            seeds=(1,),
            overrides={},
        )
    with pytest.raises(RegistryError, match="seeds must be unique"):
        build_effective_variant(
            synthetic_registry,
            name="dup",
            selection=SYNTHETIC_SELECTION,
            budget=1,
            seeds=(1, 1),
            overrides={},
        )
    with pytest.raises(RegistryError, match="exactly the dimensions"):
        build_effective_variant(
            synthetic_registry,
            name="partial",
            selection={"reward": "dsr"},
            budget=1,
            seeds=(1,),
            overrides={},
        )


def test_attempt_keys_are_distinct_and_outside_identity(synthetic_registry) -> None:
    variant = compose_variant(
        synthetic_registry, name="a", selection=SYNTHETIC_SELECTION, budget=10, seeds=(1,)
    )
    identity = variant.run_identity(1)
    first = attempt_key(identity, 1)
    second = attempt_key(identity, 2)
    assert first != second
    assert identity.resume_id in first
    assert variant.run_identity(1) == identity
    with pytest.raises(RegistryError, match="start at 1"):
        attempt_key(identity, 0)


def test_plan_counts_a_shared_arm_once_and_reports_every_family(synthetic_registry) -> None:
    shared = compose_variant(
        synthetic_registry, name="shared", selection=SYNTHETIC_SELECTION, budget=10, seeds=(1, 2)
    )
    other = compose_variant(
        synthetic_registry, name="other", selection=_selection(reward="pnl"), budget=10, seeds=(1,)
    )
    families = [
        {
            "id": "fam_one",
            "entries": [{"variant": "shared", "label": "A"}, {"variant": "other", "label": "B"}],
        },
        {"id": "fam_two", "entries": [{"variant": "shared", "label": "C"}]},
    ]
    plan = plan_comparison_runs(families, {"shared": shared, "other": other})
    assert plan.arm_memberships == 5
    assert plan.unique_runs == 3
    shared_run = next(
        run for run in plan.runs if run.identity.run_id == shared.run_identity(1).run_id
    )
    assert shared_run.variants == ("shared",)
    assert [(m.family_id, m.label) for m in shared_run.memberships] == [
        ("fam_one", "A"),
        ("fam_two", "C"),
    ]


def test_identical_resolved_configurations_deduplicate_across_names(synthetic_registry) -> None:
    first = compose_variant(
        synthetic_registry, name="first", selection=SYNTHETIC_SELECTION, budget=10, seeds=(1,)
    )
    second = compose_variant(
        synthetic_registry, name="second", selection=SYNTHETIC_SELECTION, budget=10, seeds=(1,)
    )
    plan = plan_comparison_runs(
        [
            {
                "id": "fam",
                "entries": [
                    {"variant": "first", "label": "A"},
                    {"variant": "second", "label": "B"},
                ],
            }
        ],
        {"first": first, "second": second},
    )
    assert plan.unique_runs == 1
    assert plan.runs[0].variants == ("first", "second")
    assert len(plan.runs[0].memberships) == 2


def test_plan_rejects_an_arm_without_a_configuration(synthetic_registry) -> None:
    with pytest.raises(RegistryError, match="no effective configuration"):
        plan_comparison_runs([{"id": "fam", "entries": [{"variant": "absent", "label": "A"}]}], {})


def test_manifest_rejects_unknown_axes_and_missing_coverage(synthetic_registry) -> None:
    manifest = yaml.safe_load(LARGE_MANIFEST.read_text(encoding="utf-8"))
    bad_axis = copy.deepcopy(manifest)
    bad_axis["axes"]["colour"] = ["red"]
    with pytest.raises(RegistryError, match="unknown manifest axis"):
        parse_manifest(bad_axis, synthetic_registry)
    missing = copy.deepcopy(manifest)
    del missing["fixed"]["fold"]
    with pytest.raises(RegistryError, match="unspecified"):
        parse_manifest(missing, synthetic_registry)
    overlap = copy.deepcopy(manifest)
    overlap["fixed"]["reward"] = "dsr"
    with pytest.raises(RegistryError, match="both fixed and on an axis"):
        parse_manifest(overlap, synthetic_registry)
    bad_value = copy.deepcopy(manifest)
    bad_value["axes"]["reward"] = ["not_registered"]
    with pytest.raises(RegistryError, match="unregistered component"):
        parse_manifest(bad_value, synthetic_registry)


def test_manifest_bundles_move_dimensions_together(synthetic_registry) -> None:
    manifest = {
        "axes": {"bundle": ["overlay_entry", "flat"], "algorithm": ["alg_a"], "encoder": ["enc_a"]},
        "bundles": {
            "overlay_entry": {
                "action_schema": "overlay_actions",
                "feature_set": "full_features",
                "execution": "entry_fsm",
            },
            "flat": {
                "action_schema": "discrete_actions",
                "feature_set": "default_features",
                "execution": "flat_exec",
            },
        },
        "fixed": {
            "reward": "dsr",
            "fit_scope": "train_only",
            "dataset": "continuous",
            "fold": "holdout",
            "observation": "base_obs",
            "risk": "static_risk",
            "backend": "be_auto",
            "performance_profile": "pf_subproc",
            "budget": 100,
            "seed": 1,
        },
    }
    expansion = expand_manifest(synthetic_registry, parse_manifest(manifest, synthetic_registry))
    assert expansion.candidates == 2
    assert len(expansion.accepted) == 2
    assert expansion.accepted[0].selection["execution"] == "entry_fsm"
    assert expansion.accepted[1].selection["feature_set"] == "default_features"


def test_large_matrix_resolves_from_registered_components_only(synthetic_registry) -> None:
    manifest = parse_manifest(
        yaml.safe_load(LARGE_MANIFEST.read_text(encoding="utf-8")), synthetic_registry
    )
    expansion = expand_manifest(synthetic_registry, manifest)

    registered_before = len(synthetic_registry.components)
    assert expansion.candidates == 4 * 6 * 3 * 2 * 2 * 3 * 3 * 3
    assert len(expansion.accepted) + sum(expansion.rejected.values()) == expansion.candidates
    assert len(expansion.accepted) == 1728
    assert len(
        {variant.run_identity(variant.seeds[0]).run_id for variant in expansion.accepted}
    ) == len(expansion.accepted)
    assert expansion.rejected
    assert all("requires" in message or "excludes" in message for message in expansion.rejected)
    assert len(synthetic_registry.components) == registered_before == 35


def test_expansion_never_admits_a_violating_combination(synthetic_registry) -> None:
    manifest = parse_manifest(
        yaml.safe_load(LARGE_MANIFEST.read_text(encoding="utf-8")), synthetic_registry
    )
    expansion = expand_manifest(synthetic_registry, manifest)
    for variant in expansion.accepted:
        assert compatibility_violations(synthetic_registry, variant.selection) == ()


def test_compatibility_matrix_marks_a_pair_compatible_when_some_completion_satisfies_it(
    synthetic_registry,
) -> None:
    matrix = compatibility_matrix(
        synthetic_registry, "action_schema", "execution", SYNTHETIC_SELECTION
    )
    assert matrix["discrete_actions"]["flat_exec"] == ()
    assert matrix["overlay_actions"]["entry_fsm"] == ()
    assert matrix["discrete_actions"]["entry_fsm"] != ()
    assert matrix["discrete_actions"]["sl_tp_exec"] != ()


def test_compatibility_matrix_rejects_identical_or_unknown_dimensions(synthetic_registry) -> None:
    with pytest.raises(RegistryError, match="two different dimensions"):
        compatibility_matrix(synthetic_registry, "reward", "reward", SYNTHETIC_SELECTION)
    with pytest.raises(RegistryError, match="not a component dimension"):
        compatibility_matrix(synthetic_registry, "reward", "budget", SYNTHETIC_SELECTION)
