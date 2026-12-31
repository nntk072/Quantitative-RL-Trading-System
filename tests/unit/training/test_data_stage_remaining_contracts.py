"""Remaining fail-closed contracts for training data preparation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from omegaconf import OmegaConf

from artifacts.identity import file_sha256
from configuration.configuration_loader import load_config
from training.runner.data_stage import _prepare_training_data
from training.runner.stages import TrainingConfigurationStage


def test_confirmed_htf_prebuilt_cache_requires_sweep_audit_sidecar(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An otherwise valid cache cannot bypass the confirmed-HTF audit artifact."""
    cfg = load_config(config_path="config/research/survival_qualification.yaml")
    cfg.evaluation.development_only = False
    cfg.costs.use_tick_execution = False
    cfg.features.po3_reference_mode = "htf_confirmed"
    cfg.data.cache_dir = str(tmp_path / "cache")

    primary_symbol = str(cfg.data.primary)
    cache = tmp_path / "prebuilt-features.parquet"
    cache.write_bytes(b"feature cache")
    Path(f"{cache}.hash").write_text("current-hash\n", encoding="utf-8")
    bars = pd.DataFrame(
        {"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.5]},
        index=pd.DatetimeIndex(["2025-01-02 14:30:00Z"]),
    )

    monkeypatch.setattr(
        "training.runner.data_stage.run_pipeline",
        lambda *_args, **_kwargs: {primary_symbol: {"M1": bars}},
    )
    monkeypatch.setattr("training.runner.data_stage.build_tick_books", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        "training.runner.data_stage.get_split_config",
        lambda _cfg: ("2025-01-02", "2025-01-03"),
    )
    monkeypatch.setattr("training.runner.data_stage.get_train_start_config", lambda _cfg: None)
    monkeypatch.setattr(
        "training.runner.data_stage.make_train_mask", lambda index, *_args: [True] * len(index)
    )
    monkeypatch.setattr(
        "training.runner.data_stage.resolve_randomized_fill_latency_ms", lambda _cfg: 0.0
    )
    monkeypatch.setattr(
        "training.runner.data_stage.resolve_tick_execution_required", lambda _cfg: False
    )
    monkeypatch.setattr(
        "training.runner.data_stage.feature_cache_content_hash",
        lambda *_args, **_kwargs: "current-hash",
    )
    monkeypatch.setattr(
        "training.runner.data_stage.build_features",
        lambda *_args, **_kwargs: pytest.fail("missing HTF audit must fail before cache loading"),
    )

    stage = TrainingConfigurationStage(
        args=SimpleNamespace(force=False, mvp=False, use_vae=False),
        cfg=cfg,
        device="cpu",
        lagrangian_cb=None,
    )
    stage.cfg.data.prebuilt_feature_cache = str(cache)

    with pytest.raises(FileNotFoundError, match="missing its HTF sweep audit"):
        _prepare_training_data(stage)

    assert not Path(f"{cache}.htf_sweeps.parquet").exists()


def test_memory_only_feature_build_preserves_identity_without_writing_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = load_config(config_path="config/research/survival_qualification.yaml")
    cfg.evaluation.development_only = False
    cfg.data.split.train_end = "2025-10-17"
    cfg.data.split.test_start = "2026-01-01"
    cfg.data.split.test_end = "2026-10-16"
    cfg.evaluation.period_role = "development_validation"
    cfg.evaluation.development_start = "2025-10-27"
    cfg.evaluation.development_end = "2025-12-23"
    cfg.data.datasets.testing.start_date = "2025-10-18"
    cfg.costs.use_tick_execution = False
    cfg.data.cache_dir = str(tmp_path / "cache")
    OmegaConf.update(cfg, "data.feature_cache_mode", "memory_only", force_add=True)
    primary_symbol = str(cfg.data.primary)
    cache_identity = tmp_path / "features.parquet"
    bars = pd.DataFrame(
        {"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.5]},
        index=pd.DatetimeIndex(
            [
                "2025-01-02 14:30:00Z",
                "2025-10-27 14:30:00Z",
                "2025-12-23 14:30:00Z",
            ]
        ),
    )
    normalization_state = {
        "schema": "feature-normalization-v1",
        "feature_cache_hash": "frozen-feature-identity",
        "stages": {"matrix": {"columns": ["feature"]}},
    }
    observed: dict[str, object] = {}
    horizons: dict[str, str | None] = {}

    def run_pipeline(_cfg: object, **kwargs: object) -> dict[str, dict[str, pd.DataFrame]]:
        value = kwargs.get("end_inclusive")
        horizons["bars"] = str(value) if value is not None else None
        return {primary_symbol: {"M1": bars}}

    def build_ticks(_cfg: object, **kwargs: object) -> dict[str, object]:
        value = kwargs.get("end_inclusive")
        horizons["ticks"] = str(value) if value is not None else None
        return {}

    monkeypatch.setattr(
        "training.runner.data_stage.run_pipeline",
        run_pipeline,
    )
    monkeypatch.setattr("training.runner.data_stage.build_tick_books", build_ticks)
    monkeypatch.setattr(
        "training.runner.data_stage.get_split_config",
        lambda _cfg: ("2025-10-17", "2026-01-01"),
    )
    monkeypatch.setattr("training.runner.data_stage.get_train_start_config", lambda _cfg: None)
    monkeypatch.setattr(
        "training.runner.data_stage.make_train_mask",
        lambda index, *_args: pd.Series([True] * len(index), index=index),
    )
    monkeypatch.setattr(
        "training.runner.data_stage.resolve_randomized_fill_latency_ms", lambda _cfg: 0.0
    )
    monkeypatch.setattr(
        "training.runner.data_stage.resolve_tick_execution_required", lambda _cfg: False
    )
    monkeypatch.setattr(
        "training.runner.data_stage.feature_cache_content_hash",
        lambda *_args, **_kwargs: "frozen-feature-identity",
    )
    monkeypatch.setattr(
        "training.runner.data_stage.feature_cache_path",
        lambda *_args, **_kwargs: cache_identity,
    )

    def build_in_memory(_bars: pd.DataFrame, **kwargs: object) -> pd.DataFrame:
        observed.update(kwargs)
        fit_state_path = kwargs["fit_state_path"]
        assert isinstance(fit_state_path, Path)
        fit_state_path.write_text(json.dumps(normalization_state), encoding="utf-8")
        return pd.DataFrame({"feature": [0.25] * len(bars)}, index=bars.index)

    monkeypatch.setattr("training.runner.data_stage.build_features", build_in_memory)
    monkeypatch.setattr(
        "training.runner.data_stage.attach_policy_market_context",
        lambda _bars, features, *_args, **_kwargs: features,
    )
    monkeypatch.setattr(
        "training.runner.data_stage.validate_portfolio_gate", lambda **_kwargs: None
    )
    stage = TrainingConfigurationStage(
        args=SimpleNamespace(force=False, mvp=False, use_vae=False),
        cfg=cfg,
        device="cpu",
        lagrangian_cb=None,
    )

    prepared = _prepare_training_data(stage)

    assert observed["cache_path"] is None
    assert not cache_identity.exists()
    assert not Path(f"{cache_identity}.hash").exists()
    assert prepared.feature_cache_hash == "frozen-feature-identity"
    assert prepared.feature_cache_materialized is False
    assert prepared.feature_normalization_state == normalization_state
    assert prepared.test_bars.index.equals(bars.index[1:])
    assert prepared.test_feat.index.equals(bars.index[1:])
    assert horizons == {
        "bars": str(cfg.evaluation.development_end),
        "ticks": str(cfg.evaluation.development_end),
    }


def test_read_only_feature_cache_pins_artifacts_and_requires_a_cache_hit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = load_config(config_path="config/research/survival_qualification.yaml")
    cfg.evaluation.development_only = False
    cfg.data.split.train_end = "2025-10-17"
    cfg.data.split.test_start = "2026-01-01"
    cfg.data.split.test_end = "2026-10-16"
    cfg.evaluation.period_role = "development_validation"
    cfg.evaluation.development_start = "2025-10-27"
    cfg.evaluation.development_end = "2025-12-23"
    cfg.data.datasets.testing.start_date = "2025-10-18"
    cfg.costs.use_tick_execution = False
    cfg.data.cache_dir = str(tmp_path / "cache")
    OmegaConf.update(cfg, "data.feature_cache_mode", "read_only", force_add=True)
    primary_symbol = str(cfg.data.primary)
    cache_path = tmp_path / "frozen-features.parquet"
    cache_path.write_bytes(b"pinned feature matrix")
    Path(f"{cache_path}.hash").write_text("frozen-feature-identity\n", encoding="utf-8")
    normalization_path = Path(f"{cache_path}.normalization.json")
    normalization_state = {
        "schema": "feature-normalization-v1",
        "feature_cache_hash": "frozen-feature-identity",
        "stages": {"matrix": {"columns": ["feature"]}},
    }
    normalization_path.write_text(json.dumps(normalization_state), encoding="utf-8")
    cfg.data.prebuilt_feature_cache = str(cache_path)
    cfg.data.prebuilt_feature_cache_sha256 = file_sha256(cache_path)
    cfg.data.prebuilt_feature_normalization_sha256 = file_sha256(normalization_path)
    bars = pd.DataFrame(
        {"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.5]},
        index=pd.DatetimeIndex(["2025-01-02 14:30:00Z"]),
    )
    observed: dict[str, object] = {}

    monkeypatch.setattr(
        "training.runner.data_stage.run_pipeline",
        lambda *_args, **_kwargs: {primary_symbol: {"M1": bars}},
    )
    monkeypatch.setattr("training.runner.data_stage.build_tick_books", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        "training.runner.data_stage.get_split_config",
        lambda _cfg: ("2025-01-02", "2025-01-03"),
    )
    monkeypatch.setattr("training.runner.data_stage.get_train_start_config", lambda _cfg: None)
    monkeypatch.setattr(
        "training.runner.data_stage.make_train_mask",
        lambda index, *_args: pd.Series([True] * len(index), index=index),
    )
    monkeypatch.setattr(
        "training.runner.data_stage.resolve_randomized_fill_latency_ms", lambda _cfg: 0.0
    )
    monkeypatch.setattr(
        "training.runner.data_stage.resolve_tick_execution_required", lambda _cfg: False
    )
    monkeypatch.setattr(
        "training.runner.data_stage.feature_cache_content_hash",
        lambda *_args, **_kwargs: "frozen-feature-identity",
    )

    def load_frozen_cache(_bars: pd.DataFrame, **kwargs: object) -> pd.DataFrame:
        observed.update(kwargs)
        return pd.DataFrame({"feature": [0.25]}, index=bars.index)

    monkeypatch.setattr("training.runner.data_stage.build_features", load_frozen_cache)
    monkeypatch.setattr(
        "training.runner.data_stage.attach_policy_market_context",
        lambda _bars, features, *_args, **_kwargs: features,
    )
    monkeypatch.setattr(
        "training.runner.data_stage.validate_portfolio_gate", lambda **_kwargs: None
    )
    stage = TrainingConfigurationStage(
        args=SimpleNamespace(force=False, mvp=False, use_vae=False),
        cfg=cfg,
        device="cpu",
        lagrangian_cb=None,
    )

    for field in (
        "prebuilt_feature_cache_sha256",
        "prebuilt_feature_normalization_sha256",
    ):
        expected_digest = str(getattr(stage.cfg.data, field))
        setattr(stage.cfg.data, field, "wrong-pinned-digest")
        with pytest.raises(ValueError, match="pinned SHA-256"):
            _prepare_training_data(stage)
        setattr(stage.cfg.data, field, expected_digest)

    assert observed == {}

    prepared = _prepare_training_data(stage)

    assert observed["cache_path"] == cache_path
    assert observed["cache_required"] is True
    assert prepared.feature_cache_hash == "frozen-feature-identity"
    assert prepared.feature_cache_materialized is False


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("unknown_mode", "feature_cache_mode must be"),
        ("memory_prebuilt", "cannot be used with memory_only"),
        ("readonly_without_path", "read_only feature mode requires"),
        ("readonly_without_pins", "requires pinned cache and normalization"),
        ("missing_sidecar", "cache or its .hash sidecar is missing"),
        ("changed_identity", "does not match the effective data/config hash"),
        ("missing_normalization", "missing its train-fitted normalization state"),
    ],
)
def test_feature_cache_configuration_rejects_unverified_artifacts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str, message: str
) -> None:
    cfg = load_config(config_path="config/research/survival_qualification.yaml")
    cfg.evaluation.development_only = False
    OmegaConf.update(cfg, "features.expressions", [], force_add=True)
    cache = tmp_path / "features.parquet"
    cache.write_bytes(b"synthetic cache")
    mode = {
        "unknown_mode": "unknown",
        "memory_prebuilt": "memory_only",
        "readonly_without_path": "read_only",
        "readonly_without_pins": "read_only",
    }.get(case, "read_write")
    OmegaConf.update(cfg, "data.feature_cache_mode", mode, force_add=True)
    cfg.data.prebuilt_feature_cache = None if case == "readonly_without_path" else str(cache)
    cfg.data.prebuilt_feature_cache_sha256 = None
    cfg.data.prebuilt_feature_normalization_sha256 = None
    if case not in {"missing_sidecar"}:
        Path(str(cache) + ".hash").write_text(
            "changed" if case == "changed_identity" else "expected", encoding="utf-8"
        )
    primary = str(cfg.data.primary)
    bars = pd.DataFrame({"close": [100.0]}, index=pd.DatetimeIndex(["2025-01-02 14:30:00Z"]))
    monkeypatch.setattr(
        "training.runner.data_stage.run_pipeline", lambda *_a, **_kw: {primary: {"M1": bars}}
    )
    monkeypatch.setattr("training.runner.data_stage.build_tick_books", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        "training.runner.data_stage.get_split_config", lambda _cfg: ("2025-01-02", "2025-01-03")
    )
    monkeypatch.setattr("training.runner.data_stage.get_train_start_config", lambda _cfg: None)
    monkeypatch.setattr("training.runner.data_stage.evaluation_input_end", lambda _cfg: None)
    monkeypatch.setattr("training.runner.data_stage.evaluation_period_start", lambda _cfg: None)
    monkeypatch.setattr(
        "training.runner.data_stage.make_train_mask",
        lambda index, *_a: pd.Series(True, index=index),
    )
    monkeypatch.setattr(
        "training.runner.data_stage.resolve_randomized_fill_latency_ms", lambda _cfg: 0.0
    )
    monkeypatch.setattr(
        "training.runner.data_stage.resolve_tick_execution_required", lambda _cfg: False
    )
    monkeypatch.setattr(
        "training.runner.data_stage.feature_cache_content_hash", lambda *_a, **_kw: "expected"
    )
    stage = TrainingConfigurationStage(
        args=SimpleNamespace(force=False, mvp=False, use_vae=False),
        cfg=cfg,
        device="cpu",
        lagrangian_cb=None,
    )

    with pytest.raises((ValueError, FileNotFoundError), match=message):
        _prepare_training_data(stage)
