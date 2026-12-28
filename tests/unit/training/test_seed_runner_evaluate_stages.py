from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from evaluation.period_role import EvaluationStage
from training.runner import seed_runtime
from training.runner.seed_runtime import SeedRunner

VALIDATION = EvaluationStage(
    name="validation", role="development_validation", start="2026-01-02", end="2026-03-31"
)
TESTING = EvaluationStage(
    name="testing", role="final_report_only", start="2026-04-01", end="2026-10-16"
)


def _runner(tmp_path: Any, *, stage_specs: dict[str, Any]) -> Any:
    data = SimpleNamespace(
        cache_dir=tmp_path,
        feat_cache=SimpleNamespace(stem="feat"),
        test_bars="bars",
        test_feat="feat_frame",
        primary_ticks=None,
        test_sec=None,
    )
    preparation = SimpleNamespace(
        configuration=SimpleNamespace(
            cfg=SimpleNamespace(account=SimpleNamespace(initial_balance=100000.0)),
            args=SimpleNamespace(algo="ppo", reward="equity_log_growth", arch="tcn"),
        ),
        data=data,
        run_assets=SimpleNamespace(stage_eval_specs=stage_specs),
    )
    runner: Any = SeedRunner.__new__(SeedRunner)
    runner.context = SimpleNamespace(preparation=preparation)
    runner.seed = 42
    runner.provider = object()
    runner.model_path = tmp_path / "model.zip"
    runner.final_eval_deterministic = True
    runner.eval_common = {}
    runner.seed_dir = tmp_path / "seed42"
    return runner


def _spec(name: str, root: Any) -> SimpleNamespace:
    """Stand in for a stage ``EnvSpec``: its name and the bundle folder it reads.

    Args:
        name: Stage name used in the fake bundle environment.
        root: Folder that holds the stage bundles.

    Returns:
        Object exposing ``name`` and ``bundle_dir``.
    """
    return SimpleNamespace(name=name, bundle_dir=root / name)


def _patch_bars_for_export(monkeypatch: pytest.MonkeyPatch) -> None:
    """Return a marker for the validation stage bars instead of reading a real bundle.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """
    monkeypatch.setattr(
        "simulation.environment.bundles.bars_for_export",
        lambda bundle_dir: f"bars:{bundle_dir.name}",
    )


def _patch_evaluation(monkeypatch: pytest.MonkeyPatch, calls: list[Any]) -> None:
    monkeypatch.setattr(seed_runtime, "_setup_rngs", lambda seed: None)
    monkeypatch.setattr(seed_runtime, "evaluation_periods_per_year", lambda cfg: 252)
    monkeypatch.setattr(seed_runtime, "account_path_metric_inputs", lambda result: {})

    def evaluate(provider: Any, **kwargs: Any) -> dict[str, Any]:
        env = kwargs["env"]
        calls.append(("evaluate", env))
        end_equity = 102500.0 if str(env).endswith("T") else 101000.0
        return {
            "equity": [100000.0, end_equity],
            "trades": [],
            "n_sessions": 1,
            "n_breach_sessions": 0,
        }

    monkeypatch.setattr(seed_runtime, "_evaluate_final_split", evaluate)
    monkeypatch.setattr(
        seed_runtime,
        "calculate_metrics",
        lambda equity, **kwargs: SimpleNamespace(
            total_return_pct=(equity[-1] / equity[0] - 1.0) * 100.0,
            n_trades=7,
            sharpe=0.5,
            max_drawdown=0.03,
            profit_factor=1.1,
        ),
    )


def test_bundle_mode_evaluates_each_stage_bundle_and_keeps_the_final_report(
    monkeypatch, tmp_path
) -> None:
    calls: list[Any] = []
    _patch_evaluation(monkeypatch, calls)
    monkeypatch.setattr(
        "simulation.environment.worker.make_bundle_env", lambda spec: f"env:{spec.name}"
    )
    _patch_bars_for_export(monkeypatch)
    runner = _runner(
        tmp_path,
        stage_specs={"validation": _spec("V", tmp_path), "testing": _spec("T", tmp_path)},
    )

    runner.evaluate_stages((VALIDATION, TESTING))

    assert [env for _, env in calls] == ["env:V", "env:T"]
    written = json.loads((tmp_path / "seed42" / "evaluations" / "stages.json").read_text())
    assert [stage["name"] for stage in written["stages"]] == ["validation", "testing"]
    assert runner.test_m.total_return_pct == pytest.approx(2.5)
    assert runner.test_result["policy_action_mode"] == "deterministic"
    assert runner.test_result["action_rng_seed"] is None


def test_frames_mode_builds_each_stage_from_its_own_test_slice(monkeypatch, tmp_path) -> None:
    calls: list[Any] = []
    _patch_evaluation(monkeypatch, calls)
    built: list[tuple[str, Any]] = []
    monkeypatch.setattr(
        seed_runtime,
        "slice_window",
        lambda frame, start, end: f"{frame}[{start}:{end}]",
    )

    def build_spec(cfg: Any, **kwargs: Any) -> SimpleNamespace:
        built.append((kwargs["bars"], kwargs["features"]))
        return _spec("built", tmp_path)

    monkeypatch.setattr("training.runner.stage_evaluation.build_stage_eval_spec", build_spec)
    monkeypatch.setattr("simulation.environment.worker.make_bundle_env", lambda spec: spec)
    _patch_bars_for_export(monkeypatch)
    runner = _runner(tmp_path, stage_specs={})

    runner.evaluate_stages((VALIDATION, TESTING))

    assert built == [
        ("bars[2026-01-02:2026-03-31]", "feat_frame[2026-01-02:2026-03-31]"),
        ("bars[2026-04-01:2026-10-16]", "feat_frame[2026-04-01:2026-10-16]"),
    ]


def test_stage_loop_refuses_to_run_without_a_provider_or_checkpoint(tmp_path) -> None:
    runner = _runner(tmp_path, stage_specs={})
    runner.provider = None
    with pytest.raises(RuntimeError, match="decision provider"):
        runner.evaluate_stages((TESTING,))

    runner = _runner(tmp_path, stage_specs={})
    runner.model_path = None
    with pytest.raises(RuntimeError, match="final checkpoint"):
        runner.evaluate_stages((TESTING,))


def test_stage_episode_evaluation_is_off_by_default_and_recorded_when_enabled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """The episode summary joins the stage payload and its frame is written only when enabled."""
    from evaluation.rollout import sampled_episodes

    _patch_bars_for_export(monkeypatch)
    _patch_evaluation(monkeypatch, [])
    specs = {
        "validation": _spec("validation", tmp_path),
        "testing": _spec("testing", tmp_path),
    }
    runner = _runner(tmp_path, stage_specs=specs)
    monkeypatch.setattr("simulation.environment.worker.make_bundle_env", lambda spec: spec.name)
    runner.evaluate_stages((VALIDATION, TESTING))
    off = json.loads((tmp_path / "seed42" / "evaluations" / "stages.json").read_text())
    assert all("episodes" not in stage for stage in off["stages"])

    cfg = runner.context.preparation.configuration.cfg
    cfg.evaluation = {"episode_eval": {"enabled": True, "n_episodes": 2, "base_seed": 5}}
    frame = __import__("pandas").DataFrame(
        {
            "episode": [0, 1],
            "reset_seed": [5, 6],
            "n_steps": [3, 3],
            "total_return_pct": [1.0, -1.0],
            "max_drawdown": [0.01, 0.02],
            "n_trades": [1, 1],
            "n_breach_events": [0, 0],
            "ended_by": ["data_end", "data_end"],
        }
    )
    calls: list[Any] = []

    def fake_episodes(provider: Any, spec: Any, **kwargs: Any) -> Any:
        calls.append((spec.name, kwargs["n_episodes"], kwargs["base_seed"]))
        return frame

    monkeypatch.setattr(sampled_episodes, "evaluate_sampled_episodes", fake_episodes)
    runner.evaluate_stages((VALIDATION, TESTING))
    on = json.loads((tmp_path / "seed42" / "evaluations" / "stages.json").read_text())

    assert calls == [("validation", 2, 5), ("testing", 2, 5)]
    assert [stage["episodes"]["n_episodes"] for stage in on["stages"]] == [2, 2]
    assert (tmp_path / "seed42" / "evaluations" / "episodes_validation.csv").exists()
    assert (tmp_path / "seed42" / "evaluations" / "episodes_testing.csv").exists()
