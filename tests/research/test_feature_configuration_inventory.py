from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import research_tools.features.features.build_feature_configuration_inventory as inventory_module
from omegaconf import OmegaConf
from research_tools.features.features.build_feature_configuration_inventory import (
    build_inventory,
    load_profile_config,
)
from research_tools.features.features.verify_real_market_feature_prefix_invariance import (
    apply_profile_config_overrides,
    configured_dataset_windows,
    configured_native_input_paths,
)

from configuration.paths import repository_root

ROOT = repository_root(__file__)


@pytest.fixture(scope="module")
def inventory() -> dict[str, Any]:
    return build_inventory()


def test_feature_configuration_inventory_covers_runtime_profile_sources(
    inventory: dict[str, Any],
) -> None:
    profile_ids = {profile["profile_id"] for profile in inventory["profiles"]}

    assert inventory["generator"]["path"] == (
        "research_tools/features/features/build_feature_configuration_inventory.py"
    )
    assert inventory["generator"]["sha256"]
    assert inventory["resolver_sources"]
    assert "base/default" in profile_ids
    assert {
        f"features/{path.stem}" for path in (ROOT / "config" / "features").glob("*.yaml")
    } <= profile_ids
    research_paths = sorted((ROOT / "config" / "research").glob("*.yaml"))
    runtime_research_paths = [
        path for path in research_paths if "schema_version" not in OmegaConf.load(path)
    ]
    versioned_research_contracts = [
        path for path in research_paths if "schema_version" in OmegaConf.load(path)
    ]
    assert {f"research/{path.stem}" for path in runtime_research_paths} <= profile_ids
    excluded_paths = {item["path"] for item in inventory["excluded_sources"]}
    assert {path.relative_to(ROOT).as_posix() for path in versioned_research_contracts} <= (
        excluded_paths
    )
    assert "research/survival_qualification" in profile_ids
    assert {
        f"strategy_overlay/{path.stem}" for path in (ROOT / "config").glob("[123]_*.yaml")
    } <= profile_ids
    assert {
        f"experiment_run/{path.stem}"
        for path in (ROOT / "config" / "experiment_runs").glob("*.yaml")
    } <= profile_ids

    experiment_catalog = OmegaConf.load(ROOT / "config" / "experiments.yaml")
    assert {
        f"legacy_variant/{variant.name}" for variant in experiment_catalog.variants
    } <= profile_ids


def test_feature_configuration_inventory_preserves_base_list_configuration(
    inventory: dict[str, Any],
) -> None:
    profile = next(
        profile for profile in inventory["profiles"] if profile["profile_id"] == "base/default"
    )

    assert profile["profile_kind"] == "base"
    assert profile["features"]["ema_periods"] == [9, 21, 50, 200]
    assert load_profile_config("base/default").features.ema_periods == [9, 21, 50, 200]


def test_legacy_distribution_profile_hash_includes_runtime_strategy_overlay(
    inventory: dict[str, Any],
) -> None:
    profile = next(
        item
        for item in inventory["profiles"]
        if item["profile_id"] == "legacy_variant/ablation_distribution"
    )
    cfg = load_profile_config(profile["profile_id"])
    feature_tree = OmegaConf.to_container(cfg.features, resolve=True)
    encoded = json.dumps(feature_tree, sort_keys=True, separators=(",", ":")).encode()

    assert hashlib.sha256(encoded).hexdigest() == profile["feature_config_sha256"]
    assert cfg.features.include_pd_context is True
    assert profile["source_paths"][-1]["path"] == "config/strategies/distribution.yaml"


def test_experiment_run_feature_profile_applies_registered_split(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    root = tmp_path / "repo"
    spec_path = root / "config/experiment_runs/custom.yaml"
    spec_path.parent.mkdir(parents=True)
    spec_path.write_text(
        "split:\n"
        "  train_start: '2025-01-02'\n"
        "  train_end: '2025-10-17'\n"
        "  test_start: '2025-10-27'\n"
        "  test_end: '2025-12-23'\n",
        encoding="utf-8",
    )
    base = OmegaConf.create(
        {
            "data": {
                "split": {
                    "train_start": "2024-12-30",
                    "train_end": "2025-12-31",
                    "test_start": "2026-01-01",
                    "test_end": "2026-10-16",
                }
            },
            "features": {},
        }
    )
    monkeypatch.setattr(inventory_module, "ROOT", root)
    monkeypatch.setattr(inventory_module, "load_config", lambda **_kwargs: base.copy())

    resolved = load_profile_config("experiment_run/custom")

    assert OmegaConf.to_container(resolved.data.split, resolve=True) == {
        "train_start": "2025-01-02",
        "train_end": "2025-10-17",
        "test_start": "2025-10-27",
        "test_end": "2025-12-23",
    }


def test_feature_prefix_audit_applies_split_overrides_to_each_profile() -> None:
    cfg = OmegaConf.create(
        {
            "data": {"split": {"train_start": "2024-12-30", "train_end": "2025-12-31"}},
            "evaluation": {"period_role": "final_report_only"},
        }
    )
    profiles = [("base/default", cfg, {"profile_kind": "base"})]

    resolved = apply_profile_config_overrides(
        profiles,
        [
            "data.split.train_start=2025-01-02",
            "data.split.train_end=2025-10-17",
            "evaluation.period_role=development_validation",
        ],
    )

    assert str(resolved[0][1].data.split.train_start) == "2025-01-02"
    assert str(resolved[0][1].data.split.train_end) == "2025-10-17"
    assert str(resolved[0][1].evaluation.period_role) == "development_validation"
    assert resolved[0][2] == {"profile_kind": "base"}


def test_native_feature_audit_includes_configured_htf_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import research_tools.features.features.verify_real_market_feature_prefix_invariance as prefix_mod

    cfg = load_profile_config("base/default")
    for dataset in cfg.data.datasets.values():
        raw_dir = tmp_path / str(dataset.raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)
        for filename in dataset.get("m1_files", {}).values():
            (raw_dir / str(filename)).touch()
        for timeframe_files in dataset.get("timeframe_files", {}).values():
            for filename in timeframe_files.values():
                (raw_dir / str(filename)).touch()
    monkeypatch.setattr(prefix_mod, "ROOT", tmp_path)

    paths = configured_native_input_paths(cfg)

    assert any(path.name.startswith("US100.cash_H1_") for path in paths)
    assert all("_M1_" not in path.name for path in paths)


def test_native_feature_audit_records_split_context_rows() -> None:
    cfg = OmegaConf.create(
        {
            "data": {
                "datasets": {
                    "training": {"start_date": "2025-01-01", "end_date": "2025-01-02"},
                    "testing": {"start_date": "2025-01-03", "end_date": "2025-01-04"},
                }
            }
        }
    )
    frame = pd.DataFrame(
        {"close": [1.0, 2.0, 3.0, 4.0]},
        index=pd.date_range("2025-01-01", periods=4, freq="D", tz="Europe/Helsinki"),
    )

    windows = configured_dataset_windows(cfg, frame)

    assert [item["rows"] for item in windows] == [2, 2]
    assert windows[0]["actual_start"] == frame.index[0].isoformat()
    assert windows[1]["actual_end"] == frame.index[-1].isoformat()
