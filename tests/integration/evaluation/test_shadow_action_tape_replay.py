from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import pytest
from research_tools.simulation.evaluation import replay_simulator_action_tape as replay

from evaluation.ledger.reconciliation import ShadowExecutionEvent, ShadowExecutionProvenance


def _provenance(
    mode: Literal["observed_shadow", "offline_replay"], *, tape_sha256: str
) -> ShadowExecutionProvenance:
    return ShadowExecutionProvenance(
        comparison_id="comparison-1",
        account_scope_sha256="b" * 64,
        venue="synthetic",
        instrument_id="US100",
        price_currency="USD",
        account_currency="USD",
        model_sha256="c" * 64,
        config_sha256="d" * 64,
        data_manifest_sha256="e" * 64,
        market_stream_sha256="f" * 64,
        tape_sha256=tape_sha256,
        policy_sha256="1" * 64,
        contract_multiplier="1",
        mode=mode,
        source_run_id=f"{mode}-run",
        source_event_id=f"{mode}-event",
        source_fill_id=f"{mode}-fill",
        source_cursor_id=f"{mode}-cursor",
    )


def _event(price: float = 100.0) -> ShadowExecutionEvent:
    return ShadowExecutionEvent(
        intent_id="intent-1",
        submission_id="submission-1",
        side="BUY",
        quantity=1.0,
        fill_quantity=1.0,
        event_time="2026-01-02T10:00:00Z",
        fill_price=price,
        tick_size=0.25,
        fee=0.5,
        pnl=1.0,
        position_after=1.0,
        fill_sequence=0,
    )


def test_exact_tape_comparison_separates_modes_and_retains_terminal_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tape_path = tmp_path / "tape.json"
    tape_bytes = b"synthetic frozen tape"
    tape_path.write_bytes(tape_bytes)
    tape_sha256 = hashlib.sha256(tape_bytes).hexdigest()

    def fake_replay(**kwargs):
        replayed_bytes = kwargs["tape_bytes"]
        assert replayed_bytes == tape_bytes
        assert kwargs["backtest_tape_bytes"] == tape_bytes
        return {
            "tape_sha256": hashlib.sha256(replayed_bytes).hexdigest(),
            "backtest_tape_sha256": hashlib.sha256(replayed_bytes).hexdigest(),
            "trace_passed": True,
        }

    monkeypatch.setattr(replay, "replay_simulator_action_tape", fake_replay)
    report = replay.replay_and_compare_shadow_action_tape(
        replay_kwargs={"tape_path": tape_path},
        observed_events=[_event()],
        observed_rows=[{"status": "no_trade"}, {"status": "refused", "reason": "risk"}],
        observed_provenance=_provenance("observed_shadow", tape_sha256=tape_sha256),
        replay_provenance=_provenance("offline_replay", tape_sha256=tape_sha256),
        replay_event_builder=lambda _result: ([_event(100.25)], [{"status": "filled"}]),
        output_root=tmp_path / "artifacts",
        minimum_matched_samples=1,
        maximum_p95_absolute_slippage_ticks=2.0,
        allowed_row_statuses=frozenset({"no_trade", "refused", "filled"}),
        seed=17,
    )

    assert report["status"] == "blocked"
    assert report["decision_type"] == "descriptive_only"
    assert "acceptance_policy_unregistered" in report["blockers"]
    assert report["metrics"]["matched_sample_count"] == 1
    assert report["observed_rows"] == [
        {"status": "no_trade"},
        {"status": "refused", "reason": "risk"},
    ]
    assert json.loads((tmp_path / "artifacts/observed_shadow/events.json").read_text())["mode"] == (
        "observed_shadow"
    )
    assert json.loads((tmp_path / "artifacts/offline_replay/replay.json").read_text())["mode"] == (
        "offline_replay"
    )
    assert (tmp_path / "artifacts/comparison/discrepancy_report.json").is_file()
    assert (tmp_path / "artifacts/offline_replay/action_tape.json").read_bytes() == tape_bytes


def test_invalid_or_incomplete_samples_block_and_unmatched_fills_remain(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tape_path = tmp_path / "tape.json"
    tape_bytes = b"synthetic frozen tape"
    tape_path.write_bytes(tape_bytes)
    tape_sha256 = hashlib.sha256(tape_bytes).hexdigest()
    monkeypatch.setattr(
        replay,
        "replay_simulator_action_tape",
        lambda **_kwargs: {
            "tape_sha256": tape_sha256,
            "backtest_tape_sha256": tape_sha256,
            "trace_passed": False,
        },
    )
    report = replay.replay_and_compare_shadow_action_tape(
        replay_kwargs={"tape_path": tape_path},
        observed_events=[_event()],
        observed_rows=[{"status": "incomplete"}, {"status": "no_trade"}],
        observed_provenance=_provenance("observed_shadow", tape_sha256=tape_sha256),
        replay_provenance=_provenance("offline_replay", tape_sha256=tape_sha256),
        replay_event_builder=lambda _result: ([], [{"status": "refused"}]),
        output_root=tmp_path / "artifacts",
        minimum_matched_samples=1,
        maximum_p95_absolute_slippage_ticks=2.0,
        allowed_row_statuses=frozenset({"no_trade", "refused", "incomplete"}),
    )

    assert report["status"] == "blocked"
    assert "exact_tape_simulator_parity_failed" in report["blockers"]
    assert "observed_shadow_contains_invalid_or_incomplete_rows" in report["blockers"]
    assert report["unmatched_observed"][0]["intent_id"] == "intent-1"
    assert report["replay_rows"] == [{"status": "refused"}]


@pytest.mark.parametrize("row", [{"status": "surprise"}, {"reason": "missing status"}])
def test_missing_or_unrecognized_row_status_blocks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, row: dict[str, str]
) -> None:
    tape_path = tmp_path / "tape.json"
    tape_bytes = b"synthetic frozen tape"
    tape_path.write_bytes(tape_bytes)
    tape_sha256 = hashlib.sha256(tape_bytes).hexdigest()
    monkeypatch.setattr(
        replay,
        "replay_simulator_action_tape",
        lambda **_kwargs: {
            "tape_sha256": tape_sha256,
            "backtest_tape_sha256": tape_sha256,
            "trace_passed": True,
        },
    )
    report = replay.replay_and_compare_shadow_action_tape(
        replay_kwargs={"tape_path": tape_path},
        observed_events=[],
        observed_rows=[row],
        observed_provenance=_provenance("observed_shadow", tape_sha256=tape_sha256),
        replay_provenance=_provenance("offline_replay", tape_sha256=tape_sha256),
        replay_event_builder=lambda _result: ([], [{"status": "no_trade"}]),
        output_root=tmp_path / "artifacts",
        minimum_matched_samples=1,
        maximum_p95_absolute_slippage_ticks=2.0,
        allowed_row_statuses=frozenset({"filled", "no_trade"}),
    )

    assert report["status"] == "blocked"
    assert "observed_shadow_row_0_has_missing_or_unknown_status" in report["blockers"]


def test_tape_mutation_during_replay_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tape_path = tmp_path / "tape.json"
    tape_bytes = b"synthetic frozen tape"
    tape_path.write_bytes(tape_bytes)
    tape_sha256 = hashlib.sha256(tape_bytes).hexdigest()

    def mutating_replay(**kwargs):
        replayed_bytes = kwargs["tape_bytes"]
        tape_path.write_bytes(b"mutated source tape")
        return {
            "tape_sha256": hashlib.sha256(replayed_bytes).hexdigest(),
            "backtest_tape_sha256": hashlib.sha256(replayed_bytes).hexdigest(),
            "trace_passed": True,
        }

    monkeypatch.setattr(replay, "replay_simulator_action_tape", mutating_replay)
    with pytest.raises(ValueError, match="changed during deterministic replay"):
        replay.replay_and_compare_shadow_action_tape(
            replay_kwargs={"tape_path": tape_path},
            observed_events=[],
            observed_rows=[{"status": "no_trade"}],
            observed_provenance=_provenance("observed_shadow", tape_sha256=tape_sha256),
            replay_provenance=_provenance("offline_replay", tape_sha256=tape_sha256),
            replay_event_builder=lambda _result: ([], [{"status": "no_trade"}]),
            output_root=tmp_path / "artifacts",
            minimum_matched_samples=1,
            maximum_p95_absolute_slippage_ticks=2.0,
            allowed_row_statuses=frozenset({"no_trade"}),
        )
