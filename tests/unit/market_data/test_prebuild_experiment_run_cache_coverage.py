"""Experiment-run cache prebuild: variant and spec validation, cache-dir guard and entry point."""

from __future__ import annotations

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from market_data.commands import prebuild_experiment_run_cache as prebuild


class _Stop(Exception):
    """Raised by a stubbed loader to show the entry point ran without doing heavy work."""


def _experiments(*variants: dict[str, object]) -> dict[str, object]:
    return {"defaults": {}, "variants": list(variants)}


def test_variant_missing_from_experiments_is_refused() -> None:
    with pytest.raises(ValueError, match="must be declared once"):
        prebuild._variant_data_overrides("absent", _experiments({"name": "other"}))


def test_variant_declared_twice_is_refused() -> None:
    experiments = _experiments({"name": "dup"}, {"name": "dup"})

    with pytest.raises(ValueError, match="must be declared once"):
        prebuild._variant_data_overrides("dup", experiments)


def test_price_grid_variant_produces_discretization_overrides() -> None:
    experiments = _experiments(
        {"name": "grid", "price_grid_increment": 0.5, "price_grid_cache_dir": "grid_cache"}
    )

    overrides = prebuild._variant_data_overrides("grid", experiments)

    assert overrides == {
        "data.price_discretization.enabled": "true",
        "data.price_discretization.increment": "0.5",
        "data.price_discretization.rounding": "nearest_half_away_from_zero",
        "data.cache_dir": "grid_cache",
    }


def test_variant_data_config_overrides_are_kept_and_stripped() -> None:
    experiments = _experiments(
        {"name": "plain", "config_overrides": ["data.cache_dir=/x ", "model.lr=0.1"]}
    )

    overrides = prebuild._variant_data_overrides("plain", experiments)

    assert overrides == {"data.cache_dir": "/x"}


def test_variant_data_override_without_value_is_refused() -> None:
    experiments = _experiments({"name": "bad", "config_overrides": ["data.cache_dir="]})

    with pytest.raises(ValueError, match="invalid data override in variant 'bad'"):
        prebuild._variant_data_overrides("bad", experiments)


def test_experiment_run_explicit_overrides_must_be_a_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = tmp_path / "spec.yaml"
    spec.write_text("variants: []\nconfig_overrides:\n  - data.cache_dir=/x\n", encoding="utf-8")
    monkeypatch.setenv("EXPERIMENT_RUN_SPEC", str(spec))

    with pytest.raises(ValueError, match="config_overrides must be a mapping"):
        prebuild._experiment_run_data_overrides()


def test_cache_dir_that_is_not_a_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_file = tmp_path / "cache_is_a_file"
    cache_file.write_text("not a directory", encoding="utf-8")
    cfg = SimpleNamespace(data=SimpleNamespace(cache_dir=str(cache_file)))
    monkeypatch.delenv("EXPERIMENT_RUN_SPEC", raising=False)
    monkeypatch.setattr(prebuild, "load_config", lambda overrides: cfg)
    # mkdir(exist_ok=True) would itself raise on a plain file, so it is stubbed to reach the
    # is_dir guard that protects against a cache path that is not a real directory after mkdir.
    monkeypatch.setattr(Path, "mkdir", lambda self, *args, **kwargs: None)

    with pytest.raises(RuntimeError, match="must be a real directory"):
        prebuild.main()


def test_module_entry_point_reaches_main_and_propagates_loader_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def stop_before_any_build(overrides: list[str]) -> None:
        raise _Stop

    monkeypatch.delenv("EXPERIMENT_RUN_SPEC", raising=False)
    monkeypatch.setattr("configuration.load_config", stop_before_any_build)

    with pytest.raises(_Stop):
        runpy.run_module("market_data.commands.prebuild_experiment_run_cache", run_name="__main__")
