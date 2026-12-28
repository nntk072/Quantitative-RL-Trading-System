from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from research_tools.trading.evaluation import run_matched_setup_baselines as matched_baselines
from research_tools.trading.evaluation.run_matched_setup_baselines import (
    _additional_policies,
    _clip_frames_to_end,
    parse_args,
    select_period,
)

import evaluation.rollout as rollout_package
from configuration.configuration_loader import load_config
from decisioning.trade_setup import (
    NO_TRADE_ID,
    TRADE_SETUP_CATEGORY_COUNT,
    TRADE_SETUP_IDEAS,
    TRADE_SETUP_TIMEFRAMES,
    TradeSetupActionSchema,
    trade_setup_candidate_id,
    trade_setup_center,
)
from evaluation.rollout import matched_setup_baselines as baseline_rollout
from evaluation.rollout.matched_setup_baselines import RuleSetupBaselineArm
from evaluation.rollout.structure_priority_setup import StructurePrioritySetupRolloutModel


def _inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    index = pd.date_range("2025-01-01", periods=6, freq="D", tz="Etc/GMT-3")
    bars = pd.DataFrame({"close": range(6)}, index=index)
    features = pd.DataFrame({"feature": range(6)}, index=index)
    return bars, features


def test_period_selection_uses_declared_development_bounds() -> None:
    cfg = load_config(
        [
            "data.split.train_start=2025-01-02",
            "data.split.train_end=2025-01-04",
            "data.split.test_start=2025-01-05",
        ]
    )
    bars, features = _inputs()

    selected_bars, selected_features = select_period(bars, features, cfg, "development")

    assert selected_bars.index.equals(bars.index[1:4])
    assert selected_features.index.equals(selected_bars.index)


def test_period_selection_uses_configured_development_validation_window() -> None:
    cfg = load_config(
        [
            "data.split.train_start=2025-01-02",
            "data.split.train_end=2025-01-04",
            "data.split.test_start=2025-01-07",
            "data.split.test_end=2025-01-08",
            "data.datasets.testing.start_date=2025-01-05",
            "evaluation.period_role=development_validation",
            "evaluation.development_start=2025-01-05",
            "evaluation.development_end=2025-01-06",
        ]
    )
    bars, features = _inputs()

    selected_bars, selected_features = select_period(bars, features, cfg, "development_validation")

    assert selected_bars.index.equals(bars.index[4:6])
    assert selected_features.index.equals(selected_bars.index)


def test_development_baseline_inputs_drop_report_only_rows_before_feature_build() -> None:
    bars, _ = _inputs()

    clipped = _clip_frames_to_end({"M1": bars}, end_date="2025-01-04")

    assert clipped["M1"].index.equals(bars.index[:4])


def test_development_baseline_input_path_clips_sentinel_before_features(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    cfg = load_config(config_path="config/research/trade_setup_mtf_reasoning_2m.yaml")
    primary = str(cfg.data.primary)
    secondary = str(cfg.data.secondary)
    index = pd.DatetimeIndex(["2025-12-31 14:30", "2026-01-01 14:30"])
    bars = pd.DataFrame({"close": [100.0, 900_001.0]}, index=index)
    observed: dict[str, Any] = {}
    tickbook = SimpleNamespace(content_sha256=lambda: "synthetic-tickbook-hash")

    def fake_run_pipeline(
        _cfg, *, datasets: list[str], end_inclusive: str | None
    ) -> dict[str, dict[str, pd.DataFrame]]:
        observed["bar_cutoff"] = end_inclusive
        assert datasets == ["training"]
        return {
            primary: {"M1": bars.copy()},
            secondary: {"M1": bars.copy()},
        }

    def fake_build_features(primary_m1: pd.DataFrame, **_kwargs: object) -> pd.DataFrame:
        observed["feature_input"] = primary_m1.copy()
        return pd.DataFrame({"feature": primary_m1["close"]}, index=primary_m1.index)

    def fake_tick_books(_cfg, **kwargs: object) -> dict[str, object]:
        observed["tick_cutoff"] = kwargs.get("end_inclusive")
        return {primary: tickbook}

    monkeypatch.setattr(matched_baselines, "run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(matched_baselines, "build_features", fake_build_features)
    monkeypatch.setattr(
        matched_baselines,
        "feature_cache_path",
        lambda *_args, **_kwargs: tmp_path / "features.parquet",
    )
    monkeypatch.setattr(matched_baselines, "build_tick_books", fake_tick_books)
    monkeypatch.setattr(
        matched_baselines,
        "attach_policy_market_context",
        lambda _bars, features, *_args, **_kwargs: features,
    )
    monkeypatch.setattr(
        matched_baselines, "_source_files", lambda *_args, **_kwargs: {"config": tmp_path}
    )

    selected_bars, selected_features, selected_ticks, _sources = matched_baselines._prepare_inputs(
        cfg,
        dataset_name="training",
        period_role="development",
        config_path=tmp_path / "config.yaml",
    )

    assert observed["bar_cutoff"] == "2025-12-31"
    assert observed["tick_cutoff"] == "2025-12-31"
    assert observed["feature_input"].index.equals(index[:1])
    assert observed["feature_input"]["close"].tolist() == [100.0]
    assert selected_bars.index.equals(index[:1])
    assert selected_features.index.equals(index[:1])
    assert selected_ticks is tickbook


def test_development_validation_inputs_keep_train_fit_mask_and_cap_validation_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    cfg = load_config(
        [
            "data.split.train_start=2025-01-02",
            "data.split.train_end=2025-01-04",
            "data.split.test_start=2025-01-07",
            "data.split.test_end=2025-01-08",
            "data.datasets.testing.start_date=2025-01-05",
            "evaluation.period_role=development_validation",
            "evaluation.development_start=2025-01-05",
            "evaluation.development_end=2025-01-06",
        ]
    )
    primary = str(cfg.data.primary)
    index = pd.date_range("2025-01-01", periods=8, freq="D", tz="Etc/GMT-3")
    bars = pd.DataFrame({"close": range(8)}, index=index)
    tickbook = SimpleNamespace(content_sha256=lambda: "synthetic-tickbook-hash")
    observed: dict[str, Any] = {}

    def fake_run_pipeline(
        _cfg, *, datasets: list[str], end_inclusive: str | None
    ) -> dict[str, dict[str, pd.DataFrame]]:
        observed["bar_cutoff"] = end_inclusive
        assert datasets == ["training"]
        return {primary: {"M1": bars.copy()}}

    def fake_build_features(
        feature_bars: pd.DataFrame, *, train_mask: pd.Series, **_kwargs: object
    ) -> pd.DataFrame:
        observed["feature_input"] = feature_bars.copy()
        observed["train_mask"] = train_mask.copy()
        return pd.DataFrame({"feature": feature_bars["close"]}, index=feature_bars.index)

    def fake_tick_books(_cfg, **kwargs: object) -> dict[str, object]:
        observed["tick_cutoff"] = kwargs.get("end_inclusive")
        return {primary: tickbook}

    monkeypatch.setattr(matched_baselines, "run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(matched_baselines, "build_features", fake_build_features)
    monkeypatch.setattr(
        matched_baselines,
        "feature_cache_path",
        lambda *_args, **_kwargs: tmp_path / "features.parquet",
    )
    monkeypatch.setattr(matched_baselines, "build_tick_books", fake_tick_books)
    monkeypatch.setattr(
        matched_baselines,
        "attach_policy_market_context",
        lambda _bars, features, *_args, **_kwargs: features,
    )
    monkeypatch.setattr(
        matched_baselines, "_source_files", lambda *_args, **_kwargs: {"config": tmp_path}
    )

    selected_bars, selected_features, selected_ticks, _sources = matched_baselines._prepare_inputs(
        cfg,
        dataset_name="training",
        period_role="development_validation",
        config_path=tmp_path / "config.yaml",
    )

    expected_feature_index = index[:6]
    assert observed["bar_cutoff"] == "2025-01-06"
    assert observed["tick_cutoff"] == "2025-01-06"
    assert observed["feature_input"].index.equals(expected_feature_index)
    np.testing.assert_array_equal(observed["train_mask"], [False, True, True, True, False, False])
    assert selected_bars.index.equals(index[4:6])
    assert selected_features.index.equals(selected_bars.index)
    assert selected_ticks is tickbook


def test_development_validation_rejects_config_role_mismatch_before_loading(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    cfg = load_config(config_path="config/base/default.yaml")
    monkeypatch.setattr(
        matched_baselines,
        "run_pipeline",
        lambda *_args, **_kwargs: pytest.fail("role mismatch must fail before loading inputs"),
    )

    with pytest.raises(ValueError, match="period_role must match evaluation.period_role"):
        matched_baselines._prepare_inputs(
            cfg,
            dataset_name="training",
            period_role="development_validation",
            config_path=tmp_path / "config.yaml",
        )


def test_period_selection_labels_exposed_report_split_explicitly() -> None:
    cfg = load_config(
        [
            "data.split.train_start=2025-12-30",
            "data.split.train_end=2025-12-31",
            "data.split.test_start=2026-01-01",
        ]
    )
    index = pd.DatetimeIndex(
        [
            "2025-12-31 23:59",
            "2026-01-01 00:00",
            "2026-10-16 23:59",
            "2026-10-17 00:00",
        ],
        tz="Etc/GMT-3",
    )
    bars = pd.DataFrame({"close": range(len(index))}, index=index)
    features = pd.DataFrame({"feature": range(len(index))}, index=index)

    selected_bars, selected_features = select_period(bars, features, cfg, "exposed_report_only")

    assert selected_bars.index.equals(bars.index[1:3])
    assert selected_features.index.equals(selected_bars.index)


def test_period_selection_replays_each_configured_stage_window_separately() -> None:
    cfg = load_config(
        [
            "data.split.train_start=2025-01-02",
            "data.split.train_end=2025-12-19",
            "data.split.validation_start=2026-01-02",
            "data.split.validation_end=2026-03-31",
            "data.split.test_start=2026-04-01",
            "data.split.test_end=2026-10-16",
        ]
    )
    index = pd.DatetimeIndex(
        [
            "2025-12-31 23:59",
            "2026-01-02 10:00",
            "2026-03-31 23:59",
            "2026-04-01 00:00",
            "2026-10-16 23:59",
            "2026-10-17 00:00",
        ],
        tz="Etc/GMT-3",
    )
    bars = pd.DataFrame({"close": range(len(index))}, index=index)
    features = pd.DataFrame({"feature": range(len(index))}, index=index)

    validation, validation_features = select_period(
        bars, features, cfg, "exposed_report_only", "validation"
    )
    testing, _ = select_period(bars, features, cfg, "exposed_report_only", "testing")

    assert validation.index.equals(bars.index[1:3])
    assert validation_features.index.equals(validation.index)
    assert testing.index.equals(bars.index[3:5])
    with pytest.raises(ValueError, match="not configured"):
        select_period(bars, features, cfg, "exposed_report_only", "holdout")


def test_period_selection_rejects_unknown_role_and_empty_split() -> None:
    cfg = load_config(
        [
            "data.split.train_start=2025-01-01",
            "data.split.train_end=2025-01-03",
            "data.split.test_start=2025-01-04",
        ]
    )
    bars, features = _inputs()

    with pytest.raises(ValueError, match="period_role must be"):
        select_period(bars, features, cfg, "synthetic")
    with pytest.raises(ValueError, match="split is empty"):
        select_period(bars.iloc[:3], features.iloc[:3], cfg, "exposed_report_only")


def test_cli_requires_an_explicit_period_role() -> None:
    with pytest.raises(SystemExit):
        parse_args(["--config", "config/base/default.yaml"])


def test_cli_opts_into_fixed_structure_priority_rule() -> None:
    cfg = load_config(
        [
            "env.strategy_actions=true",
            "env.trade_setup_actions=true",
            "ppo.policy_distribution=trade_setup_hybrid_v1",
        ]
    )

    assert (
        _additional_policies(
            cfg,
            include_structure_priority=False,
            normalized_risk=0.5,
        )
        == {}
    )
    policies = _additional_policies(
        cfg,
        include_structure_priority=True,
        normalized_risk=0.25,
    )

    assert set(policies) == {"structure_priority"}
    arm = policies["structure_priority"]
    assert isinstance(arm, RuleSetupBaselineArm)
    assert isinstance(arm.model, StructurePrioritySetupRolloutModel)
    metadata = arm.model.policy_metadata
    assert metadata["baseline_tier"] == "tier_1_deterministic_structure_rule"
    assert metadata["idea_priority"] == list(TRADE_SETUP_IDEAS)
    assert metadata["timeframe_priority"] == list(TRADE_SETUP_TIMEFRAMES)
    assert metadata["normalized_risk"] == 0.25
    assert metadata["training_performed"] is False
    assert metadata["selection_or_tuning_performed"] is False


def test_cli_accepts_the_registered_technical_rule_baseline() -> None:
    args = parse_args(
        [
            "--config",
            "config/base/default.yaml",
            "--period-role",
            "development",
            "--execution-seed",
            "1",
            "--random-policy-seed",
            "2",
            "--absolute-risk-budget-usd",
            "250",
            "--baselines",
            "technical_rule",
        ]
    )

    assert args.baselines == ["technical_rule"]


def test_cli_accepts_development_validation_period_role() -> None:
    args = parse_args(
        [
            "--config",
            "config/base/default.yaml",
            "--period-role",
            "development_validation",
            "--execution-seed",
            "1",
            "--random-policy-seed",
            "2",
            "--absolute-risk-budget-usd",
            "250",
        ]
    )

    assert args.period_role == "development_validation"


def test_cli_accepts_registered_data_bundle_identity() -> None:
    args = parse_args(
        [
            "--config",
            "config/base/default.yaml",
            "--period-role",
            "development",
            "--execution-seed",
            "1",
            "--random-policy-seed",
            "2",
            "--absolute-risk-budget-usd",
            "250",
            "--data-bundle-manifest",
            "/scratch/bundle/manifest.json",
            "--expected-data-bundle-manifest-sha256",
            "a" * 64,
        ]
    )

    assert args.data_bundle_manifest == Path("/scratch/bundle/manifest.json")
    assert args.expected_data_bundle_manifest_sha256 == "a" * 64


def test_registered_data_bundle_manifest_fails_closed_on_hash_or_config_mismatch(
    tmp_path,
) -> None:
    manifest_path = tmp_path / "bundle" / "manifest.json"
    manifest_path.parent.mkdir()
    manifest_path.write_text(
        json.dumps(
            {
                "key": "bundle",
                "bundle_version": 7,
                "arrays": {},
                "source_fingerprints": {},
                "config": {"env": {"completed_htf_history_enabled": False}},
            }
        ),
        encoding="utf-8",
    )
    expected_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    compatible = {"env": {"completed_htf_history_enabled": False}}

    resolved = matched_baselines._load_registered_data_bundle_manifest(
        manifest_path,
        expected_sha256=expected_hash,
        resolved_config=compatible,
    )

    resolved_path, registered_manifest = resolved
    assert resolved_path == manifest_path.resolve()
    assert registered_manifest is not None
    assert registered_manifest["key"] == "bundle"
    with pytest.raises(ValueError, match="manifest SHA-256"):
        matched_baselines._load_registered_data_bundle_manifest(
            manifest_path,
            expected_sha256="0" * 64,
            resolved_config=compatible,
        )
    with pytest.raises(ValueError, match="config mismatch.*completed_htf_history_enabled"):
        matched_baselines._load_registered_data_bundle_manifest(
            manifest_path,
            expected_sha256=expected_hash,
            resolved_config={"env": {"completed_htf_history_enabled": True}},
        )


def test_additional_policy_builder_binds_technical_rule_to_development_bars() -> None:
    cfg = load_config(
        [
            "env.strategy_actions=true",
            "env.trade_setup_actions=true",
            "env.obs_window=2",
            "ppo.policy_distribution=trade_setup_hybrid_v1",
        ]
    )
    bars, _ = _inputs()
    try:
        policies = _additional_policies(
            cfg,
            include_structure_priority=False,
            normalized_risk=0.5,
            baseline_names=("technical_rule",),
            bars=bars,
        )
    except TypeError as exc:
        pytest.fail(f"technical-rule builder does not accept its development inputs: {exc}")

    assert set(policies) == {"technical_rule"}
    metadata = policies["technical_rule"].model.policy_metadata
    assert metadata["policy_id"] == "ema_macd_rsi_setup_v1"
    assert metadata.get("first_action_bar_index") == 2
    assert metadata["indicator_parameters"] == {
        "ema_fast": 12,
        "ema_slow": 26,
        "macd_fast": 12,
        "macd_slow": 26,
        "macd_signal": 9,
        "rsi_period": 14,
        "rsi_overbought": 70.0,
        "rsi_oversold": 30.0,
    }
    assert metadata["training_performed"] is False
    assert metadata["selection_or_tuning_performed"] is False


def test_technical_rule_uses_only_an_eligible_candidate_in_signal_direction() -> None:
    policy_type = getattr(rollout_package, "TechnicalRuleSetupPolicy", None)
    assert policy_type is not None, "matched technical-rule policy is missing"
    schema = TradeSetupActionSchema(
        names=("trade_setup", "risk"),
        has_sl_mode=False,
        has_tp_mode=False,
        has_multi_tp=False,
        has_simplex=False,
    )
    long_id = trade_setup_candidate_id(TRADE_SETUP_IDEAS[0], TRADE_SETUP_TIMEFRAMES[0], 1)
    short_id = trade_setup_candidate_id(TRADE_SETUP_IDEAS[0], TRADE_SETUP_TIMEFRAMES[0], -1)
    policy = policy_type(schema, signals=[0.0, 1.0, -1.0, 1.0], first_bar_index=1)
    mask = np.zeros(TRADE_SETUP_CATEGORY_COUNT, dtype=np.float32)
    mask[NO_TRADE_ID] = 1.0
    mask[long_id] = 1.0
    mask[short_id] = 1.0

    long_action = policy({"trade_setup_mask": mask})
    short_action = policy({"trade_setup_mask": mask})
    no_eligible_direction = policy(
        {"trade_setup_mask": np.eye(1, TRADE_SETUP_CATEGORY_COUNT, NO_TRADE_ID)[0]}
    )

    assert long_action[0] == pytest.approx(trade_setup_center(long_id))
    assert short_action[0] == pytest.approx(trade_setup_center(short_id))
    assert no_eligible_direction[0] == pytest.approx(trade_setup_center(NO_TRADE_ID))


def test_structure_priority_baseline_uses_configured_entry_execution_schema() -> None:
    cfg = load_config(
        [
            "env.strategy_actions=true",
            "env.trade_setup_actions=true",
            "env.agent_entry_execution=true",
            "ppo.policy_distribution=trade_setup_hybrid_v1",
        ]
    )

    policies = _additional_policies(
        cfg,
        include_structure_priority=True,
        normalized_risk=0.5,
    )

    arm = policies["structure_priority"]
    assert "entry_execution" in arm.model.hybrid_action_coordinates
    assert arm.model.policy_metadata["entry_execution"] == "market"


def test_structure_priority_cli_flag_is_opt_in() -> None:
    base = [
        "--config",
        "config/base/default.yaml",
        "--period-role",
        "development",
        "--execution-seed",
        "1",
        "--random-policy-seed",
        "2",
        "--absolute-risk-budget-usd",
        "250",
    ]

    assert parse_args(base).include_structure_priority is False
    assert parse_args([*base, "--include-structure-priority"]).include_structure_priority is True


def test_tier0_rollout_returns_synthetic_trade_equity_and_seeded_policy_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config(
        [
            "env.strategy_actions=true",
            "env.trade_setup_actions=true",
            "ppo.policy_distribution=trade_setup_hybrid_v1",
        ]
    )
    index = pd.date_range("2025-01-02 15:00", periods=3, freq="min", tz="UTC")
    bars = pd.DataFrame({"close": [100.0, 101.0, 102.0]}, index=index)
    features = pd.DataFrame({"synthetic_feature": [0.0, 0.5, 1.0]}, index=index)
    tickbook = SimpleNamespace(content_sha256=lambda: "synthetic-tickbook-hash")
    action_schema = TradeSetupActionSchema(
        names=("trade_setup", "risk"),
        has_sl_mode=False,
        has_tp_mode=False,
        has_multi_tp=False,
        has_simplex=False,
    )
    construction: dict[str, Any] = {}

    class SyntheticEnvironment:
        def __init__(
            self,
            bars: pd.DataFrame,
            features: pd.DataFrame,
            *,
            episodic: bool,
            tickbook: Any,
        ) -> None:
            construction.update(
                bars=bars,
                features=features,
                episodic=episodic,
                tickbook=tickbook,
            )
            self.action_schema = action_schema

    raw_trades = pd.DataFrame(
        [
            {"type": "open", "time": index[1], "direction": 1, "price": 101.0},
            {"type": "close", "time": index[2], "direction": 1, "price": 102.0, "pnl": 1.0},
        ]
    )
    raw_equity = pd.Series([100.0, 100.5, 101.0], index=index, name="equity")
    rollout_observed: dict[str, Any] = {}

    def evaluate_model(
        model: Any,
        received_bars: pd.DataFrame,
        received_features: pd.DataFrame,
        *,
        env: Any,
        tickbook: Any,
        execution_seed: int,
        strategy_actions: bool,
        trade_setup_actions: bool,
        deterministic: bool,
    ) -> dict[str, Any]:
        action, _state = model.predict(
            {"trade_setup_mask": np.ones(TRADE_SETUP_CATEGORY_COUNT)},
            deterministic=deterministic,
        )
        rollout_observed.update(
            model=model,
            action=action,
            bars=received_bars,
            features=received_features,
            env=env,
            tickbook=tickbook,
            execution_seed=execution_seed,
            strategy_actions=strategy_actions,
            trade_setup_actions=trade_setup_actions,
        )
        return {
            "equity": raw_equity,
            "trades": raw_trades,
            "n_sessions": 1,
            "n_breach_sessions": 0,
            "n_steps": 2,
            "exposure_bars": 1,
            "exposure_fraction": 0.5,
            "breach_events": [],
            "completed_data_split": True,
            "episode_end_reason": "data_end",
        }

    metric = SimpleNamespace(n_trades=1, total_return_pct=1.0)
    interval = SimpleNamespace(estimate=1.0, lower=0.5, upper=1.5, level=0.95)
    monkeypatch.setattr(baseline_rollout, "TradingEnv", SyntheticEnvironment)
    monkeypatch.setattr(
        baseline_rollout,
        "build_eval_common",
        lambda *_args, **_kwargs: ({"initial_balance": 100.0}, None, None, None, None),
    )
    monkeypatch.setattr(baseline_rollout, "evaluate_model", evaluate_model)
    monkeypatch.setattr(baseline_rollout, "calculate_metrics", lambda *_args, **_kwargs: metric)
    monkeypatch.setattr(baseline_rollout, "account_path_metric_inputs", lambda _raw: {})
    monkeypatch.setattr(baseline_rollout, "_periods_per_year", lambda _cfg: 252)
    monkeypatch.setattr(
        baseline_rollout,
        "pair_trades",
        lambda _trades: [({"type": "open"}, {"type": "close", "pnl": 1.0})],
    )
    monkeypatch.setattr(
        baseline_rollout,
        "metrics_with_ci",
        lambda *_args, **_kwargs: {"total_return_pct": interval},
    )

    outputs = baseline_rollout.evaluate_tier0_setup_baselines(
        cfg,
        bars,
        features,
        tickbook,
        execution_seed=17,
        random_policy_seed=23,
        period_role="synthetic",
        bootstrap_samples=4,
        baseline_names=("random_eligible_setup",),
    )

    result = outputs["random_eligible_setup"]
    assert result["equity"] is raw_equity
    assert result["trade_fill_event_ledger"] is raw_trades
    assert result["decisions"].empty
    assert result["metrics"] is metric
    assert result["confidence_intervals"]["metrics"]["total_return_pct"]["estimate"] == 1.0
    assert result["policy_metadata"]["random_policy_seed"] == 23
    assert result["policy_metadata"]["execution_seed"] == 17
    assert result["policy_metadata"]["action_schema"] == action_schema.to_dict()
    assert result["evaluation"]["n_steps"] == 2
    assert construction["bars"] is bars
    assert construction["features"] is features
    assert construction["episodic"] is False
    assert construction["tickbook"] is tickbook
    assert rollout_observed["bars"] is bars
    assert rollout_observed["features"] is features
    assert rollout_observed["tickbook"] is tickbook
    assert rollout_observed["execution_seed"] == 17
    assert rollout_observed["strategy_actions"] is True
    assert rollout_observed["trade_setup_actions"] is True
    assert rollout_observed["action"].shape == (action_schema.width,)
    assert rollout_observed["action"][0] != trade_setup_center(NO_TRADE_ID)
