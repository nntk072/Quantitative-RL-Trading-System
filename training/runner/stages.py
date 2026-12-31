"""Typed stage results for the training preparation workflow."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from features.contracts import FeatureAssetClass
from features.input_view import FuturesFeatureIdentity
from market_data.futures.rollover import RollOpportunityCompletenessWitness


@dataclass(slots=True)
class TrainingConfigurationStage:
    """Resolved command, domain config, device and training-risk callback."""

    args: Any
    cfg: Any
    device: Any
    lagrangian_cb: Any


@dataclass(slots=True)
class TrainingDataStage:
    """Prepared train/test inputs and their cache and provenance identities."""

    primary_ticks: Any
    primary_sym: str
    cache_dir: Path
    train_start: Any
    train_end: Any
    test_start: Any
    evaluation_start: Any
    schedule_path: Path
    feature_columns: list[str]
    feat_cache: Path
    feature_normalization_state_path: Path | None
    train_bars: Any
    train_feat: Any
    test_bars: Any
    test_feat: Any
    train_sec: Any
    test_sec: Any
    vae_model: Any
    env_vae: Any
    pre_ny_by_date: Any
    dataset_records: dict[str, Any]
    primary_timeframe_bars: dict[str, Any] = field(default_factory=dict)
    secondary_timeframe_bars: dict[str, Any] = field(default_factory=dict)
    feature_cache_mode: str = "read_write"
    feature_cache_hash: str = ""
    feature_cache_materialized: bool = True
    feature_normalization_state: dict[str, Any] = field(default_factory=dict)
    futures_identity: FuturesFeatureIdentity | None = None
    roll_opportunity_witnesses: tuple[RollOpportunityCompletenessWitness, ...] | None = None
    asset_class: FeatureAssetClass = "non_futures"


@dataclass(slots=True)
class TrainingRunAssetsStage:
    """Output layout, worker specs, and bounded monitoring data for a run."""

    seeds: list[int]
    is_multi_seed: bool
    run_dir: Path
    model_dir: Path
    data_source: str
    obs_mmap: str | None
    bundle_path: Path | None
    test_bundle_path: Path | None
    train_env_spec: Any
    train_eval_spec: Any
    test_eval_spec: Any
    # One bundle spec per evaluation stage, keyed by stage name; empty when stages are unset.
    stage_eval_specs: dict[str, Any]
    train_bar_count: int
    test_bar_count: int
    best_bars: Any
    best_features: Any
    dashboard_bars: Any
    dashboard_features: Any


@dataclass(slots=True)
class TrainingPreparation:
    """Composition of the independently prepared training workflow stages."""

    configuration: TrainingConfigurationStage
    data: TrainingDataStage
    run_assets: TrainingRunAssetsStage


__all__ = [
    "TrainingConfigurationStage",
    "TrainingDataStage",
    "TrainingRunAssetsStage",
    "TrainingPreparation",
]
