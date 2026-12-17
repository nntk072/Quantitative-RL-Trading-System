from __future__ import annotations

import pandas as pd
import pytest

from training.callbacks.activity import (
    assess_dead_rollouts,
    assess_train_activity,
    classify_zero_trade_cause,
    dead_rollout_limit,
    merge_resumed_diagnostics,
)


def _rollouts(reward_std: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestep": [1024.0 * (index + 1) for index in range(len(reward_std))],
            "rollout/reward_std": reward_std,
        }
    )


def test_dead_rollouts_report_exact_zero_reward_std_without_a_limit() -> None:
    gate = assess_dead_rollouts(_rollouts([0.5, 1e-12, 0.0, 0.3, 0.0]), max_fraction=None)
    assert gate["ok"] is True
    assert gate["n_rollouts"] == 5
    assert gate["dead_rollout_fraction"] == pytest.approx(0.4)
    assert gate["first_dead_timestep"] == 3072
    assert gate["reason"] == ""


@pytest.mark.parametrize(("limit", "ok"), [(0.5, True), (0.49, False), (0.0, False)])
def test_dead_rollouts_fail_only_above_the_limit(limit: float, ok: bool) -> None:
    gate = assess_dead_rollouts(_rollouts([0.1, 0.0]), max_fraction=limit)
    assert gate["ok"] is ok
    assert gate["max_dead_rollout_fraction"] == limit
    assert ("dead_rollout_fraction=0.5000 exceeds" in gate["reason"]) is not ok


def test_dead_rollouts_accept_a_run_with_no_dead_rollout() -> None:
    gate = assess_dead_rollouts(_rollouts([0.1, 0.2]), max_fraction=0.0)
    assert gate["ok"] is True
    assert gate["dead_rollout_fraction"] == 0.0
    assert gate["first_dead_timestep"] is None


@pytest.mark.parametrize(
    "diagnostics", [None, pd.DataFrame(), pd.DataFrame({"timestep": [1024.0]})]
)
def test_dead_rollouts_missing_evidence_fails_only_a_configured_limit(
    diagnostics: pd.DataFrame | None,
) -> None:
    report = assess_dead_rollouts(diagnostics, max_fraction=None)
    assert report["ok"] is True
    assert report["dead_rollout_fraction"] is None
    gated = assess_dead_rollouts(diagnostics, max_fraction=0.5)
    assert gated["ok"] is False
    assert "no rollout reward diagnostics" in gated["reason"]


@pytest.mark.parametrize("limit", [-0.1, 1.1, 5, True, "0.5", float("nan")])
def test_dead_rollout_limit_rejects_values_outside_the_unit_interval(limit: object) -> None:
    with pytest.raises(ValueError, match="max_dead_rollout_fraction"):
        dead_rollout_limit(limit)


def test_dead_rollout_limit_accepts_null_and_bounds() -> None:
    assert dead_rollout_limit(None) is None
    assert dead_rollout_limit(0) == 0.0
    assert dead_rollout_limit(1) == 1.0


@pytest.mark.parametrize(
    ("n_trades", "status", "ok"),
    [
        (0, "INACTIVE", False),
        (1, "ACTIVE_SPARSE", True),
        (4, "ACTIVE_SPARSE", True),
        (5, "ACTIVE", True),
    ],
)
def test_train_activity_classification(n_trades: int, status: str, ok: bool) -> None:
    gate = assess_train_activity(n_trades)
    assert gate["n_trades"] == n_trades
    assert gate["status"] == status
    assert gate["ok"] is ok


@pytest.mark.parametrize("n_trades", [-1, True, 1.5])
def test_train_activity_rejects_invalid_trade_count(n_trades: object) -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        assess_train_activity(n_trades)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ({"entry_state_machine": True, "candidate_created": 0}, "FAIL_ENTRY_PATH"),
        (
            {"entry_state_machine": True, "candidate_created": 1, "armed_bars": 0},
            "FSM_ARMING_FAILURE",
        ),
        (
            {"entry_state_machine": True, "candidate_created": 1, "armed_bars": 2},
            "FAIL_POLICY_COLLAPSE",
        ),
        (
            {
                "entry_state_machine": True,
                "candidate_created": 1,
                "armed_bars": 2,
                "trigger_requested": 1,
                "trigger_refused": 1,
            },
            "FAIL_EXECUTION_GATE",
        ),
    ],
)
def test_zero_trade_diagnosis_uses_fsm_counters(state: dict[str, object], expected: str) -> None:
    assert classify_zero_trade_cause(0, state) == expected


def test_zero_trade_diagnosis_uses_existing_rejection_counters() -> None:
    assert classify_zero_trade_cause(0, entry_diag={"hold_risk_floor": 3}) == "RISK_COLLAPSE"
    assert classify_zero_trade_cause(0, entry_diag={"rejected_sl": 2}) == "STOP_GEOMETRY_FAILURE"
    assert classify_zero_trade_cause(0, entry_diag={"rejected_rr": 2}) == "TARGET_GEOMETRY_FAILURE"
    assert classify_zero_trade_cause(4) is None


def test_resumed_attempt_without_new_steps_is_judged_on_the_resume_lineage() -> None:
    earlier = _rollouts([0.1, 0.2, 0.3, 0.4])

    merged = merge_resumed_diagnostics(earlier, None, resumed_at=4096)

    assert merged is not None and len(merged) == 4
    assert assess_dead_rollouts(merged, max_fraction=0.05)["ok"] is True
    assert assess_dead_rollouts(None, max_fraction=0.05)["ok"] is False


def test_resumed_diagnostics_drop_rows_past_the_checkpoint_and_keep_order() -> None:
    earlier = _rollouts([0.1, 0.2, 0.3, 0.4])
    current = pd.DataFrame({"timestep": [3072.0, 4096.0], "rollout/reward_std": [0.5, 0.6]})

    merged = merge_resumed_diagnostics(earlier, current, resumed_at=2048)

    assert merged is not None
    assert merged["timestep"].tolist() == [1024.0, 2048.0, 3072.0, 4096.0]
    assert merged["rollout/reward_std"].tolist() == [0.1, 0.2, 0.5, 0.6]


def test_resumed_diagnostics_still_fail_a_dead_lineage() -> None:
    earlier = _rollouts([0.0, 0.0, 0.3, 0.4])

    merged = merge_resumed_diagnostics(earlier, None, resumed_at=4096)

    gate = assess_dead_rollouts(merged, max_fraction=0.05)
    assert gate["ok"] is False and gate["dead_rollout_fraction"] == 0.5


@pytest.mark.parametrize("previous", [None, pd.DataFrame()])
def test_resumed_diagnostics_return_none_without_any_rows(previous: pd.DataFrame | None) -> None:
    assert merge_resumed_diagnostics(previous, None, resumed_at=1024) is None
