from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from configuration.configuration_loader import (
    apply_overrides,
    load_config_overlay,
    merge_config_overlay,
)
from configuration.hashing import canonical_config_bytes, config_sha256
from configuration.paths import RepositoryPaths, repository_root
from configuration.schema import ConfigSchemaError, _resolve_schema_reference, reject_unknown_keys


def test_configuration_serialization_and_repository_path_helpers(tmp_path) -> None:
    config = {"b": 2, "a": 1}
    assert canonical_config_bytes(config) == b'{"a":1,"b":2}'
    assert len(config_sha256(config)) == 64

    paths = RepositoryPaths.from_root(tmp_path)
    assert paths.root == tmp_path.resolve()
    assert paths.outputs == tmp_path.resolve() / "outputs"
    with pytest.raises(FileNotFoundError, match="could not locate repository root"):
        repository_root(tmp_path)


def test_repository_root_accepts_file_anchor() -> None:
    root = repository_root(__file__)
    assert (root / "pyproject.toml").is_file()
    assert repository_root(root) == root


def test_configuration_overlay_and_override_reject_invalid_roots(tmp_path) -> None:
    scalar = tmp_path / "scalar.yaml"
    scalar.write_text("- one\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overlay root must be a mapping"):
        load_config_overlay(scalar)

    with pytest.raises(ValueError, match="base and overlay roots must be mappings"):
        merge_config_overlay(OmegaConf.create([]), {})  # type: ignore[arg-type]


def test_configuration_override_rejects_malformed_list() -> None:
    from configuration.configuration_loader import load_config

    with pytest.raises(ValueError, match="invalid list override"):
        load_config(["features.ema_periods=[9,"])


def test_configuration_override_rejects_non_mapping_default_schema(monkeypatch) -> None:
    import configuration.configuration_loader as loader

    monkeypatch.setattr(loader, "_load_default_config", lambda: OmegaConf.create([]))
    config = OmegaConf.create({"ppo": {"learning_rate": 0.001}})

    with pytest.raises(ValueError, match="schema and effective config roots must be mappings"):
        apply_overrides(config, ["ppo.learning_rate=0.01"])


def test_schema_reference_resolution_handles_literals_missing_paths_and_cycles() -> None:
    assert _resolve_schema_reference({"a": 1}, "literal") == "literal"
    assert _resolve_schema_reference({}, "${missing.path}") is None
    assert _resolve_schema_reference({"a": "${a}"}, "${a}") is None


def test_schema_validation_rejects_broken_references_and_container_shapes() -> None:
    from configuration.schema import _matches_nullable_kind

    with pytest.raises(ConfigSchemaError, match="has no declared target"):
        reject_unknown_keys({"value": 2}, {"value": "${missing.target}"})
    with pytest.raises(ConfigSchemaError, match="expected a scalar"):
        reject_unknown_keys({"value": {"nested": 1}}, {"value": 1})
    with pytest.raises(ConfigSchemaError, match="expected a mapping"):
        reject_unknown_keys({"value": 1}, {"value": {"nested": 1}})
    with pytest.raises(ConfigSchemaError, match="received NoneType"):
        reject_unknown_keys({"ppo": {"learning_rate": None}}, {"ppo": {"learning_rate": 3e-4}})
    with pytest.raises(ConfigSchemaError, match="expected int at config.env.max_episode_steps"):
        reject_unknown_keys(
            {"env": {"max_episode_steps": "bad"}}, {"env": {"max_episode_steps": None}}
        )
    reject_unknown_keys(
        {
            "env": {"observation_feature_allowlist": ["close", "atr"], "max_episode_steps": 100},
            "ppo": {"target_kl": 0.02},
            "strategy": {"variant_id": "v1"},
        },
        {
            "env": {"observation_feature_allowlist": None, "max_episode_steps": None},
            "ppo": {"target_kl": None},
            "strategy": {"variant_id": None},
        },
    )
    with pytest.raises(
        ConfigSchemaError,
        match="expected list\\[str\\] at config.env.observation_feature_allowlist",
    ):
        reject_unknown_keys(
            {"env": {"observation_feature_allowlist": [1, 2]}},
            {"env": {"observation_feature_allowlist": None}},
        )
    with pytest.raises(ConfigSchemaError, match="unsupported nullable schema kind"):
        _matches_nullable_kind("x", "unknown")


def test_load_config_overlay_resolves_extends_and_rejects_cycles(tmp_path) -> None:
    base = tmp_path / "base.yaml"
    mid = tmp_path / "mid.yaml"
    leaf = tmp_path / "leaf.yaml"
    extra = tmp_path / "extra.yaml"
    base.write_text("agent:\n  arch: tcn\nppo:\n  n_steps: 256\n", encoding="utf-8")
    extra.write_text("ppo:\n  batch_size: 64\n", encoding="utf-8")
    mid.write_text(
        f"extends: [{base.name}, {extra.name}]\nagent:\n  arch: gru\n",
        encoding="utf-8",
    )
    leaf.write_text(f"extends: {mid.name}\nppo:\n  n_steps: 512\n", encoding="utf-8")

    resolved = load_config_overlay(leaf)
    assert "extends" not in resolved
    assert resolved.agent.arch == "gru"
    assert resolved.ppo.n_steps == 512
    assert resolved.ppo.batch_size == 64

    cyc_a = tmp_path / "cyc_a.yaml"
    cyc_b = tmp_path / "cyc_b.yaml"
    cyc_a.write_text(f"extends: {cyc_b.name}\n", encoding="utf-8")
    cyc_b.write_text(f"extends: {cyc_a.name}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="circular configuration extends reference"):
        load_config_overlay(cyc_a)

    bad_type = tmp_path / "bad_type.yaml"
    bad_type.write_text("extends: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid extends declaration"):
        load_config_overlay(bad_type)

    empty_ext = tmp_path / "empty_ext.yaml"
    empty_ext.write_text('extends: "   "\n', encoding="utf-8")
    with pytest.raises(ValueError, match="empty extends path"):
        load_config_overlay(empty_ext)

    abs_child = tmp_path / "abs_child.yaml"
    abs_child.write_text(f"extends: {base}\n", encoding="utf-8")
    assert load_config_overlay(abs_child).agent.arch == "tcn"


def test_schema_reference_to_a_declared_null_default_is_accepted() -> None:
    schema = {
        "split": {"validation_start": None},
        "dataset": {"start": "${split.validation_start}"},
    }

    reject_unknown_keys({"dataset": {"start": None}}, schema)
    reject_unknown_keys({"dataset": {"start": "2026-01-02"}}, schema)
    with pytest.raises(ConfigSchemaError, match="has no declared target"):
        reject_unknown_keys({"dataset": {"start": None}}, {"dataset": {"start": "${split.absent}"}})


def test_reference_declaration_check_separates_null_defaults_from_missing_and_cyclic_paths() -> (
    None
):
    from configuration.schema import _reference_is_declared

    schema = {"a": None, "b": "${a}", "loop1": "${loop2}", "loop2": "${loop1}"}
    assert _reference_is_declared(schema, "${a}") is True
    assert _reference_is_declared(schema, "${b}") is True
    assert _reference_is_declared(schema, "${missing}") is False
    assert _reference_is_declared(schema, "${loop1}") is False
