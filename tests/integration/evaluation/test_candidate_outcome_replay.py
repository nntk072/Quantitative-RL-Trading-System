from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pandas as pd
import pytest
from omegaconf import OmegaConf
from research_tools.evaluation.evaluation import run_supervised_candidate_controls as controls
from research_tools.simulation.evaluation import replay_candidate_proposal_outcomes as replay

from artifacts.blobs import BlobStore
from evaluation.candidate_outcomes import CandidateLabelCriterion, CandidateOutcomeHorizonMapping
from evaluation.candidate_proposals import CandidateProposal


def test_registered_label_criterion_uses_exact_resolved_rule(monkeypatch, tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []
    opened_blobs: list[BlobStore] = []

    def resolve(_con, **identity):
        calls.append(identity)
        return {
            "operator": "gte",
            "threshold": 0.5,
            "input_unit": "R",
        }

    class Connection:
        def close(self) -> None:
            pass

    def open_registry(_layout, blobs: BlobStore) -> Connection:
        opened_blobs.append(blobs)
        return Connection()

    monkeypatch.setattr(replay, "open_registry", open_registry)
    monkeypatch.setattr(replay, "resolve_candidate_label_contract", resolve)
    criterion = replay.resolve_registered_label_criterion(
        registry_root=tmp_path,
        study_id="study-a",
        run_id="run-a",
        dataset_id="dataset-a",
        protocol_sha256="a" * 64,
        mapping_set_id="c" * 64,
        contract_id="b" * 64,
    )

    assert criterion.criterion_id == "b" * 64
    assert criterion.evaluate(0.5) == 1
    assert criterion.evaluate(0.49) == 0
    assert len(calls) == 1
    assert isinstance(calls[0].get("blobs"), BlobStore)
    assert calls[0]["blobs"] is opened_blobs[0]
    assert {key: value for key, value in calls[0].items() if key != "blobs"} == {
        "study_id": "study-a",
        "run_id": "run-a",
        "dataset_id": "dataset-a",
        "protocol_sha256": "a" * 64,
        "mapping_set_id": "c" * 64,
        "contract_id": "b" * 64,
    }


def test_candidate_outcome_replay_uses_one_persisted_fixed_bracket(
    monkeypatch, tmp_path: Path
) -> None:
    cfg = OmegaConf.create(
        {
            "features": {"entry_ideas": {"enabled": False}},
            "data": {
                "cache_dir": "",
                "primary": "NAS100",
                "tz": "UTC",
                "split": {
                    "train_start": "2025-01-02",
                    "train_end": "2025-01-02",
                    "test_start": "2025-01-04",
                    "test_end": "2025-01-05",
                },
            },
            "evaluation": {
                "period_role": "development_validation",
                "development_start": "2025-01-03",
                "development_end": "2025-01-03",
            },
            "costs": {"commission_per_lot": 0.0, "slippage_points": 0.0},
            "account": {"contract_size": 1.0},
            "execution": {
                "max_tick_quote_wait_ms": 5000,
                "randomized_fill_latency_ms": 0.0,
                "limit_order_require_trade_through": False,
            },
        }
    )
    proposal = CandidateProposal(
        candidate_id=3,
        idea_family="ifvg_retest",
        source_timeframe="M5",
        direction=1,
        source_event_id="event-abc",
        signal_confirmed_at="2025-01-02T10:00:00Z",
        quote_observed_at="2025-01-02T10:00:59Z",
        valid_from="2025-01-02T10:01:00Z",
        expires_at="2025-01-02T11:01:00Z",
        entry_type="limit",
        proposed_entry_price=100.5,
        permissible_stop_choices=(("swing_low", 99.0), ("atr", 99.5)),
        permissible_target_choices=(("tp1", 102.0), ("tp2", 103.0)),
        price_increment=0.25,
        max_wait_seconds=3600.0,
        policy_eligibility="eligible",
        eligible_action_fill_time="2025-01-02T10:01:00Z",
        session_close_time="2025-01-02T16:00:00Z",
        selected_stop_choice=("atr", 99.5),
        selected_target_choice=("tp1", 102.0),
    )
    bar_grid = pd.date_range("2025-01-02T10:00:00Z", "2025-01-02T10:10:00Z", freq="min")
    horizon_mapping = CandidateOutcomeHorizonMapping(
        "synthetic-test-horizon-v1",
        proposal.proposal_id,
        proposal.eligible_action_fill_time or proposal.valid_from,
        "2025-01-02T10:04:00Z",
        hashlib.sha256(bar_grid.to_numpy(dtype="datetime64[ns]").view("i8").tobytes()).hexdigest(),
    )
    proposal_dir = tmp_path / "proposals"
    coverage_dir = tmp_path / "coverage"
    output_dir = tmp_path / "outcomes"
    proposal_dir.mkdir()
    coverage_dir.mkdir()
    proposal_path = proposal_dir / "candidate_proposals.parquet"
    proposal_record = proposal.to_record()
    for column in (
        "permissible_stop_choices",
        "permissible_target_choices",
        "selected_stop_choice",
        "selected_target_choice",
        "evidence_quality_flags",
        "causal_feature_availability",
    ):
        proposal_record[column] = json.dumps(proposal_record[column])
    pd.DataFrame.from_records([proposal_record]).to_parquet(proposal_path, index=False)
    resolved_config_hash = hashlib.sha256(b"{}").hexdigest()
    (proposal_dir / "proposal_ledger_manifest.json").write_text(
        json.dumps(
            {
                "resolved_config_sha256": resolved_config_hash,
                "tickbook_sha256": "tickbook-hash",
                "local_data_manifest_sha256": "data-manifest-hash",
            }
        ),
        encoding="utf-8",
    )
    (coverage_dir / "coverage_manifest.json").write_text(
        json.dumps({"coverage_rule": "synthetic-test"}), encoding="utf-8"
    )

    class _Coverage:
        def first_incomplete_minute(self, _start: Any, _end: Any) -> None:
            return None

    tickbook = SimpleNamespace(content_sha256=lambda: "tickbook-hash")
    calls: list[dict[str, Any]] = []

    def fake_replay(_proposal: CandidateProposal, _tickbook: object, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return SimpleNamespace(
            status="filled_resolved",
            proposal_id=proposal.proposal_id,
            outcome_id="synthetic-test-outcome-v1",
            exit_time="2025-01-02T10:02:00Z",
            net_r=0.5,
            to_record=lambda: {
                "proposal_id": proposal.proposal_id,
                "status": "filled_resolved",
            },
        )

    from evaluation.candidate_quote_coverage import CandidateQuoteCoverage

    monkeypatch.setattr(replay, "_verify_packet", lambda _path: None)
    monkeypatch.setattr(replay, "load_config", lambda **_kwargs: cfg)
    monkeypatch.setattr(OmegaConf, "to_yaml", lambda *_args, **_kwargs: "{}")
    monkeypatch.setattr(CandidateQuoteCoverage, "from_csv", lambda *_args, **_kwargs: _Coverage())
    monkeypatch.setattr(replay, "build_tick_books", lambda *_args, **_kwargs: {"NAS100": tickbook})
    monkeypatch.setattr(replay, "replay_candidate_proposal", fake_replay)
    monkeypatch.setattr(replay, "OUTCOME_SOURCE_FILES", ())

    manifest = replay.build_outcome_ledger(
        config_path=replay.ROOT / "config/base/default.yaml",
        proposal_dir=proposal_dir,
        coverage_dir=coverage_dir,
        output_dir=output_dir,
        label_criterion=CandidateLabelCriterion(
            "synthetic-test-positive-v1",
            "R",
            lambda value, unit: int(unit == "R" and value > 0.0),
        ),
        horizon_mapping_resolver=lambda _proposal: horizon_mapping,
        bar_grid=bar_grid,
    )

    assert len(calls) == 1
    assert (calls[0]["stop_choice"], calls[0]["target_choice"]) == ("atr", "tp1")
    assert manifest["conditional_outcome_rows"] == 1
    split_manifest_path = output_dir / "candidate_label_split_manifest.json"
    assert split_manifest_path.is_file()
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    assert split_manifest["schema_version"] == 2
    assert split_manifest["label_criterion"] == {
        "criterion_id": "synthetic-test-positive-v1",
        "input_unit": "R",
    }
    assignments = split_manifest["interval_split"]["assignments"]
    assert assignments == [
        {
            "decision_at_utc": "2025-01-02T10:01:00+00:00",
            "outcome_end_at_utc": "2025-01-02T10:02:00+00:00",
            "position": 0,
            "role": "training",
            "sample_id": proposal.proposal_id,
            "status": "included",
        }
    ]
    assert (
        manifest["candidate_label_split_manifest_sha256"]
        == hashlib.sha256(split_manifest_path.read_bytes()).hexdigest()
    )
    assert (
        manifest["output_sha256"][split_manifest_path.name]
        == hashlib.sha256(split_manifest_path.read_bytes()).hexdigest()
    )
    checksums = (output_dir / "OUTPUT_SHA256SUMS").read_text(encoding="utf-8")
    assert f"{hashlib.sha256(split_manifest_path.read_bytes()).hexdigest()}  " in checksums


def test_candidate_outcome_ledger_requires_registered_label_criterion(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="registered candidate-label criterion"):
        replay.build_outcome_ledger(
            config_path=tmp_path / "missing-config.yaml",
            proposal_dir=tmp_path / "missing-proposals",
            coverage_dir=tmp_path / "missing-coverage",
            output_dir=tmp_path / "unused-output",
        )


def test_supervised_candidate_samples_require_registered_label_criterion() -> None:
    with pytest.raises(ValueError, match="registered candidate-label criterion"):
        controls._build_candidate_samples(
            cfg=cast(Any, None),
            bars=pd.DataFrame(),
            features=pd.DataFrame(),
            tickbook=None,
            b_columns=(),
            c_columns=(),
        )
