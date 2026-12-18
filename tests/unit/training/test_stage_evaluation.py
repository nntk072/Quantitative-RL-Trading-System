from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from evaluation.period_role import EvaluationStage
from training.runner.stage_evaluation import build_stage_eval_spec, stage_payload


def test_stage_payload_records_the_stage_identity_and_metrics() -> None:
    stage = EvaluationStage(
        name="test", role="final_report_only", start="2026-04-01", end="2026-10-16"
    )

    payload = stage_payload(
        stage,
        total_return_pct=5.65,
        n_trades=114,
        sharpe=1.78,
        max_drawdown=0.0296,
        profit_factor=1.21,
        policy_action_mode="deterministic",
    )

    assert payload == {
        "name": "test",
        "role": "final_report_only",
        "start": "2026-04-01",
        "end": "2026-10-16",
        "policy_action_mode": "deterministic",
        "total_return_pct": 5.65,
        "n_trades": 114,
        "sharpe": 1.78,
        "max_drawdown": 0.0296,
        "profit_factor": 1.21,
    }


def test_stage_payload_keeps_undefined_sharpe_as_null() -> None:
    stage = EvaluationStage(
        name="validation", role="development_validation", start="2026-01-01", end="2026-03-31"
    )

    payload = stage_payload(
        stage,
        total_return_pct=0.0,
        n_trades=0,
        sharpe=None,
        max_drawdown=0.0,
        profit_factor=None,
        policy_action_mode="stochastic",
    )

    assert payload["sharpe"] is None
    assert payload["profit_factor"] is None
    assert payload["n_trades"] == 0


def test_build_stage_eval_spec_bundles_the_stage_window_and_builds_an_evaluation_spec(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from simulation.environment.spec import EnvSpec

    calls: dict[str, Any] = {}

    def fake_ticks(primary_ticks: Any, bars: Any, *, source_clock_model: str) -> str:
        calls["ticks"] = (primary_ticks, source_clock_model)
        return "tickbook"

    def fake_bundle(
        cache_dir: Any,
        bars: Any,
        features: Any,
        cfg: Any,
        *,
        raw_columns: list[str],
        feature_config_hash: str,
        tickbook: str,
        pre_ny_by_date: Any,
    ) -> Path:
        calls["bundle"] = (raw_columns, feature_config_hash, tickbook, pre_ny_by_date)
        return tmp_path / "bundle"

    def fake_from_cfg(cfg: Any, **kwargs: Any) -> str:
        calls["spec"] = kwargs
        return "spec"

    monkeypatch.setattr("market_data.loading.ticks.ticks_covering", fake_ticks)
    monkeypatch.setattr("simulation.environment.bundles.build_env_bundle", fake_bundle)
    monkeypatch.setattr(EnvSpec, "from_cfg", staticmethod(fake_from_cfg))
    monkeypatch.setattr(
        "training.setup.environments.strategy_from_cfg",
        lambda cfg: (SimpleNamespace(raw_columns=["open", "close"]),),
    )
    cfg = SimpleNamespace(data={"timestamp_clock": "exchange"})

    spec = build_stage_eval_spec(
        cfg,
        algo="ppo",
        reward="dsr",
        arch="mlp",
        cache_dir=tmp_path,
        feat_cache_stem="stem",
        bars="bars",
        features="features",
        primary_ticks="ticks",
    )

    assert spec == "spec"
    assert calls["ticks"] == ("ticks", "exchange")
    assert calls["bundle"] == (["open", "close"], "stem", "tickbook", None)
    assert calls["spec"]["bundle_dir"] == str(tmp_path / "bundle")
    assert calls["spec"]["evaluation"] is True
    assert calls["spec"]["episodic"] is False
