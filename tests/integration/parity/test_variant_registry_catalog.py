"""Component registry over the real variant catalog: resolution, identity, dedup and rejection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from compute.slurm.admission import ResourceRequest
from configuration.paths import repository_root
from experiments.variants import catalog
from experiments.variants.run_graph import run_task_graph
from training.configuration.variant_registry import (
    COMPONENT_DIMENSIONS,
    RegistryError,
    compatibility_matrix,
    compatibility_violations,
    plan_comparison_runs,
    select_components,
)
from training.configuration.variant_resolution import (
    LADDER_FLAGS,
    VariantError,
    load_experiments,
    load_variant_component_registry,
    resolve_effective_variant,
    resolve_variant,
)

ROOT = repository_root(__file__)
LEGACY_HASHES = ROOT / "tests" / "fixtures" / "variant_registry" / "legacy_resolution_sha256.json"
EXPERIMENTS = ROOT / "config" / "experiments.yaml"
VARIANT_NAMES = [str(row["name"]) for row in load_experiments()["variants"]]


def test_legacy_resolution_output_is_unchanged_by_the_registry() -> None:
    expected = json.loads(LEGACY_HASHES.read_text(encoding="utf-8"))["resolved_sha256"]
    observed = {}
    for name in VARIANT_NAMES:
        resolved = resolve_variant(name, vae_path="probe.pth")
        observed[name] = hashlib.sha256(
            json.dumps(resolved, sort_keys=True, default=str).encode()
        ).hexdigest()
    assert observed == expected


@pytest.mark.parametrize("name", VARIANT_NAMES)
def test_each_selectable_variant_resolves_to_one_compatible_selection(name: str) -> None:
    effective = resolve_effective_variant(name, vae_path="probe.pth")

    assert set(effective.selection) == set(COMPONENT_DIMENSIONS)
    assert compatibility_violations(load_variant_component_registry(), effective.selection) == ()
    assert len(effective.design_id) == 64
    for seed in effective.seeds:
        identity = effective.run_identity(seed)
        assert identity.design_id == effective.design_id
        assert len(identity.run_id) == len(identity.resume_id) == 64


def test_representative_variants_select_expected_components() -> None:
    expected = {
        "ladder_a4b_entry_fsm": {
            "feature_set": "full_po3_features",
            "observation": "entry_state_observed",
            "action_schema": "strategy_overlay_actions",
            "execution": "entry_state_exits",
            "risk": "static_ftmo_risk",
        },
        "entry_execution_policy_market_limit": {
            "action_schema": "trade_setup_agent_entry_actions",
            "execution": "setup_agent_entry_exits",
            "encoder": "tcn",
        },
        "ablation_sac_agent": {
            "algorithm": "sac",
            "action_schema": "discrete_legacy_actions",
            "execution": "legacy_discrete_exits",
        },
        "ladder_a4a_dollar_band_q5_on": {
            "dataset": "quarter_point_price_grid_dataset",
            "risk": "dollar_band_ftmo_risk",
            "observation": "entry_state_latent",
        },
    }
    for name, components in expected.items():
        selection = resolve_effective_variant(name, vae_path="probe.pth").selection
        for dimension, component_id in components.items():
            assert selection[dimension] == component_id, (name, dimension)


def test_zero_matching_components_fail_closed() -> None:
    registry = load_variant_component_registry()
    with pytest.raises(RegistryError, match="dimension feature_set matched 0 components"):
        select_components(registry, {})


def test_registry_variant_fields_cover_every_key_the_resolver_reads() -> None:
    registry = load_variant_component_registry()
    required = {
        *LADDER_FLAGS,
        "name",
        "algo",
        "arch",
        "reward_mode",
        "steps",
        "seeds",
        "strategy",
        "strategy_actions",
        "trade_setup_actions",
        "candidate_geometry_actions",
        "agent_entry_execution",
        "include_pd_context",
        "use_vae",
        "config_overrides",
        "price_grid_increment",
        "price_grid_cache_dir",
    }
    assert required <= registry.variant_fields
    assert {"train_end", "test_start", "algo", "arch"} <= registry.defaults_fields


def test_run_overrides_take_precedence_over_declared_overrides() -> None:
    name = "sustainable_growth_ppo_log"
    declared = resolve_effective_variant(name, vae_path="probe.pth")
    overridden = resolve_effective_variant(
        name, vae_path="probe.pth", config_overrides=["env.n_envs=4"]
    )
    assert declared.design_overrides["env.n_envs"] == "8"
    assert overridden.design_overrides["env.n_envs"] == "4"
    assert overridden.design_id != declared.design_id
    assert overridden.design_overrides["constrained_rl.enabled"] == "false"


def test_repeated_resolution_has_identical_identities() -> None:
    first = resolve_effective_variant("rq_mtf_treatment_mtf", vae_path="probe.pth")
    second = resolve_effective_variant("rq_mtf_treatment_mtf", vae_path="probe.pth")
    assert first.design_id == second.design_id
    assert first.run_identity(42) == second.run_identity(42)


def test_unknown_row_field_is_rejected(tmp_path: Path) -> None:
    experiments = yaml.safe_load(EXPERIMENTS.read_text(encoding="utf-8"))
    experiments["variants"][0]["unreviewed_knob"] = 1
    path = tmp_path / "experiments.yaml"
    path.write_text(yaml.safe_dump(experiments), encoding="utf-8")
    name = str(experiments["variants"][0]["name"])
    with pytest.raises(VariantError, match="unknown variant fields"):
        resolve_effective_variant(name, experiments_path=path, vae_path="probe.pth")


def test_unknown_defaults_field_is_rejected(tmp_path: Path) -> None:
    experiments = yaml.safe_load(EXPERIMENTS.read_text(encoding="utf-8"))
    experiments["defaults"]["unreviewed_default"] = "x"
    path = tmp_path / "experiments.yaml"
    path.write_text(yaml.safe_dump(experiments), encoding="utf-8")
    name = str(experiments["variants"][0]["name"])
    with pytest.raises(VariantError, match="unknown defaults fields"):
        resolve_effective_variant(name, experiments_path=path, vae_path="probe.pth")


def test_fold_that_disagrees_with_configuration_is_rejected(tmp_path: Path) -> None:
    experiments = yaml.safe_load(EXPERIMENTS.read_text(encoding="utf-8"))
    experiments["defaults"]["train_end"] = "2025-06-30"
    path = tmp_path / "experiments.yaml"
    path.write_text(yaml.safe_dump(experiments), encoding="utf-8")
    name = str(experiments["variants"][0]["name"])
    with pytest.raises(VariantError, match="does not match data.split"):
        resolve_effective_variant(name, experiments_path=path, vae_path="probe.pth")


def test_unknown_override_key_is_rejected_by_the_configuration_schema() -> None:
    with pytest.raises(VariantError, match="configuration schema"):
        resolve_effective_variant(
            "ladder_a0_flat", vae_path="probe.pth", config_overrides=["env.not_a_real_key=1"]
        )


def test_vae_identity_depends_on_the_checkpoint_content(tmp_path: Path) -> None:
    missing = resolve_effective_variant(
        "ablation_conditional_narrative", vae_path=str(tmp_path / "absent.pth")
    )
    assert missing.identity_complete is False

    checkpoint = tmp_path / "vae.pth"
    checkpoint.write_bytes(b"checkpoint-one")
    first = resolve_effective_variant("ablation_conditional_narrative", vae_path=str(checkpoint))
    checkpoint.write_bytes(b"checkpoint-two")
    second = resolve_effective_variant("ablation_conditional_narrative", vae_path=str(checkpoint))
    assert first.identity_complete and second.identity_complete
    assert first.design_id != second.design_id


def test_shared_arms_are_planned_once_and_reported_in_each_family(tmp_path: Path) -> None:
    probe = tmp_path / "probe.pth"
    probe.write_bytes(b"probe-checkpoint")
    effective = {
        name: resolve_effective_variant(name, vae_path=str(probe)) for name in VARIANT_NAMES
    }
    raw_families = yaml.safe_load(catalog.CATALOG_PATH.read_text(encoding="utf-8"))["families"]
    plan = plan_comparison_runs(raw_families, effective)

    assert plan.arm_memberships > plan.unique_runs
    shared = [run for run in plan.runs if "rq_mtf_control_tcn" in run.variants]
    assert len(shared) == len(effective["rq_mtf_control_tcn"].seeds)
    for run in shared:
        family_ids = {membership.family_id for membership in run.memberships}
        assert {"mtf_encoder", "mtf_reasoning_models"} <= family_ids


def test_task_graph_has_one_training_node_per_unique_run(tmp_path: Path) -> None:
    raw_families = yaml.safe_load(catalog.CATALOG_PATH.read_text(encoding="utf-8"))["families"]
    probe = tmp_path / "probe.pth"
    probe.write_bytes(b"probe-checkpoint")
    effective = {
        name: resolve_effective_variant(name, vae_path=str(probe)) for name in VARIANT_NAMES
    }
    plan = plan_comparison_runs(raw_families, effective)
    graph = run_task_graph(
        plan,
        resources=ResourceRequest(cpus=8, memory_bytes=32 * 1024**3),
        expected_wall_seconds=3600,
    )
    assert len(graph.nodes) == plan.unique_runs
    assert all(node.spec.kind.value == "train" for node in graph.nodes.values())


def test_backend_only_difference_is_a_separate_run_in_the_real_plan(tmp_path: Path) -> None:
    probe = tmp_path / "probe.pth"
    probe.write_bytes(b"probe-checkpoint")
    auto = resolve_effective_variant("ladder_a4b_entry_fsm", vae_path=str(probe))
    cpu = resolve_effective_variant(
        "ladder_a4b_entry_fsm", vae_path=str(probe), config_overrides=["device=cpu"]
    )
    assert auto.design_id == cpu.design_id
    assert auto.run_identity(auto.seeds[0]).run_id == cpu.run_identity(cpu.seeds[0]).run_id
    assert auto.run_identity(auto.seeds[0]).resume_id != cpu.run_identity(cpu.seeds[0]).resume_id
    plan = plan_comparison_runs(
        [
            {
                "id": "backend_probe",
                "entries": [{"variant": "auto", "label": "A"}, {"variant": "cpu", "label": "B"}],
            }
        ],
        {"auto": auto, "cpu": cpu},
    )
    assert plan.unique_runs == 2 * len(auto.seeds)
    graph = run_task_graph(
        plan,
        resources=ResourceRequest(cpus=8, memory_bytes=32 * 1024**3),
        expected_wall_seconds=3600,
    )
    assert len(graph.nodes) == plan.unique_runs


def test_rendered_page_contains_the_component_registry_and_selection_table() -> None:
    rendered = catalog.render_catalog(catalog.build_catalog())

    assert "## Component registry" in rendered
    assert "## Variant component selection" in rendered
    assert "`quarter_point_price_grid_dataset`" in rendered
    assert "`ladder_a4b_entry_fsm`" in rendered


def test_real_compatibility_matrix_matches_the_declared_predicates() -> None:
    registry = load_variant_component_registry()
    reference = resolve_effective_variant("ladder_a4b_entry_fsm", vae_path="probe.pth").selection
    matrix = compatibility_matrix(registry, "action_schema", "execution", reference)

    assert matrix["discrete_legacy_actions"]["legacy_discrete_exits"] == ()
    assert matrix["discrete_legacy_actions"]["entry_state_exits"] != ()
    assert matrix["strategy_overlay_actions"]["agent_sl_tp_exits"] == ()
    assert matrix["trade_setup_candidate_geometry_actions"]["setup_agent_entry_exits"] == ()


def test_rendered_page_contains_the_compatibility_matrices() -> None:
    rendered = catalog.render_catalog(catalog.build_catalog())

    assert "## Compatibility: `action_schema` by `execution`" in rendered
    assert "## Compatibility: `feature_set` by `action_schema`" in rendered


def test_an_incomplete_identity_is_refused_at_planning_time(tmp_path: Path) -> None:
    missing = resolve_effective_variant(
        "ablation_conditional_narrative", vae_path=str(tmp_path / "absent.pth")
    )
    assert missing.identity_complete is False
    with pytest.raises(RegistryError, match="incomplete identity"):
        plan_comparison_runs(
            [{"id": "vae", "entries": [{"variant": "missing", "label": "A"}]}],
            {"missing": missing},
        )
