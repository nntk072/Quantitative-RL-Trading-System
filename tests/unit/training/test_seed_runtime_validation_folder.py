"""The development-validation stage keeps its replay and bars for the validation folder."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import simulation.environment.bundles as bundles
import simulation.environment.worker as worker
from evaluation.period_role import EvaluationStage
from training.runner import seed_runtime
from training.runner.seed_runtime import SeedRunner


def test_validation_stage_replay_and_bars_are_kept_apart_from_the_testing_stage(
    monkeypatch: Any, tmp_path: Any
) -> None:
    monkeypatch.setattr(seed_runtime, "_setup_rngs", lambda seed: None)
    monkeypatch.setattr(seed_runtime, "evaluation_periods_per_year", lambda cfg: 252)
    monkeypatch.setattr(seed_runtime, "account_path_metric_inputs", lambda result: {})
    monkeypatch.setattr(
        seed_runtime,
        "calculate_metrics",
        lambda equity, **kwargs: SimpleNamespace(
            total_return_pct=1.0, n_trades=2, sharpe=0.5, max_drawdown=0.1, profit_factor=1.2
        ),
    )
    monkeypatch.setattr(worker, "make_bundle_env", lambda spec: spec.bundle_dir)
    monkeypatch.setattr(bundles, "bars_for_export", lambda path: f"bars:{path}")
    monkeypatch.setattr(
        seed_runtime,
        "_evaluate_final_split",
        lambda provider, **kwargs: {"equity": [1.0], "trades": [], "stage_env": kwargs["env"]},
    )

    specs = {
        "validation": SimpleNamespace(bundle_dir="/bundles/validation"),
        "testing": SimpleNamespace(bundle_dir="/bundles/testing"),
    }
    cfg = SimpleNamespace(account=SimpleNamespace(initial_balance=10_000.0))
    configuration = SimpleNamespace(cfg=cfg, args=SimpleNamespace(algo="ppo", reward="r", arch="a"))
    data = SimpleNamespace(
        cache_dir=tmp_path,
        feat_cache=SimpleNamespace(stem="feat"),
        test_bars=None,
        test_feat=None,
        primary_ticks=None,
        test_sec=None,
    )
    runner: Any = object.__new__(SeedRunner)
    runner.context = SimpleNamespace(
        preparation=SimpleNamespace(
            configuration=configuration,
            data=data,
            run_assets=SimpleNamespace(stage_eval_specs=specs),
        )
    )
    runner.seed = 42
    runner.seed_dir = tmp_path
    runner.provider = object()
    runner.model_path = "checkpoint"
    runner.final_eval_deterministic = False
    runner.eval_common = {}
    (tmp_path / "evaluations").mkdir()
    stages = (
        EvaluationStage(
            name="validation",
            role="development_validation",
            start="2026-01-02",
            end="2026-03-31",
        ),
        EvaluationStage(
            name="testing",
            role="final_report_only",
            start="2026-04-01",
            end="2026-10-16",
        ),
    )

    runner.evaluate_stages(stages)

    validation_result, validation_metrics, validation_bars, validation_secondary = (
        runner.validation_stage
    )
    assert validation_result["stage_env"] == "/bundles/validation"
    assert validation_bars == "bars:/bundles/validation"
    assert validation_secondary is None
    assert validation_metrics.n_trades == 2
    assert runner.test_result["stage_env"] == "/bundles/testing"
