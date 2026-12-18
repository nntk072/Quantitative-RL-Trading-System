from __future__ import annotations

from evaluation.period_role import EvaluationStage
from training.runner.stage_evaluation import stage_payload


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
