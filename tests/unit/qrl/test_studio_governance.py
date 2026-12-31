"""Unit and HTTP security tests for QRL Studio governance adapters (A01-A32)."""

from __future__ import annotations

import hashlib
import json
import threading
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from qrl.studio.governance import (
    build_action_preview,
    compare_studio_runs,
    inspect_operations_status,
    inspect_resolved_config,
    inspect_risk_parity,
    inspect_run_governance,
    inspect_studio_preflight,
    verify_checkpoint_eligibility,
)
from qrl.studio.server import StudioState, serve_studio

from artifacts.invariants import InvariantViolationError


def test_preflight_separates_developer_checks_and_flags_empty_raw_dir(tmp_path: Path) -> None:
    """Verify developer checks stay separate and empty raw_dir never reports ready."""
    (tmp_path / "config" / "base").mkdir(parents=True)
    (tmp_path / "config" / "base" / "default.yaml").write_text(
        "data:\n  raw_dir: data\naccount:\n  initial_balance: 100000\n", encoding="utf-8"
    )
    (tmp_path / "data").mkdir()
    report = inspect_studio_preflight(tmp_path)
    assert "developer_checks" in report
    assert len(report["developer_checks"]) == 2
    raw_check = [
        c for c in report["readiness_groups"]["data"] if c["code"] == "data.raw_csv_presence"
    ][0]
    assert raw_check["status"] == "warning"
    assert report["goals"]["browse_studies"]["status"] in {"ready", "blocked"}


def test_preflight_browses_without_cuda_and_blocks_unverified_training(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from unittest.mock import patch

    (tmp_path / "config/base").mkdir(parents=True)
    (tmp_path / "config/base/default.yaml").write_text(
        "data:\n  raw_dir: data\n  datasets:\n    training:\n      m1_files:\n        US100: missing.csv\n",
        encoding="utf-8",
    )
    (tmp_path / "data").mkdir()
    checks = [
        SimpleNamespace(name="CUDA", status="fail", detail="unavailable"),
        SimpleNamespace(name="Config", status="ok", detail="fixture"),
    ]
    with (
        patch("qrl.doctor.run_checks", return_value=checks) as doctor,
        patch(
            "qrl.studio.governance._load_study_catalog_cached",
            return_value={"studies": [{"id": "fixture"}], "modules": ["fixture"]},
        ),
    ):
        report = inspect_studio_preflight(tmp_path)
    assert report["goals"]["browse_studies"]["status"] == "ready"
    assert report["readiness_groups"]["compute"][0]["status"] == "blocked"
    assert report["readiness_groups"]["data"][-1]["status"] == "warning"
    assert report["goals"]["run_backtest"]["status"] != "ready"
    doctor.assert_called_once_with(check_cuda=False)
    assert all(c["scope"] == "studies" for c in report["goal_guidance"]["browse_studies"])
    assert report["goal_guidance"]["browse_workspace"] == []
    assert any(c["scope"] == "local" for c in report["goal_guidance"]["train_rl"])
    assert all(
        c["command"] == "qrl doctor"
        for c in report["goal_guidance"]["train_rl"]
        if c["code"].startswith("doctor.")
    )


def test_resolved_config_diff_redacts_secrets_and_rejects_unknown_keys(tmp_path: Path) -> None:
    """Verify resolved config computes diff, redacts secrets, and rejects unknown overrides."""
    (tmp_path / "config" / "base").mkdir(parents=True)
    (tmp_path / "config" / "base" / "default.yaml").write_text(
        Path("config/base/default.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    res = inspect_resolved_config(tmp_path, overrides=["env.reward_mode=pnl"])
    assert res["override_count"] == 1
    assert res["diff_from_default"][0]["key"] == "env.reward_mode"
    assert res["views"]["expert"]["env"]["reward_mode"] == "pnl"
    assert "legacy" in res["reward_note"].lower()

    with pytest.raises(InvariantViolationError):
        inspect_resolved_config(tmp_path, overrides=["nonexistent.key=1"])


def _v7_document() -> dict[str, Any]:
    from artifacts.typed_manifests import RUN_DOCUMENT_FIELDS

    doc: dict[str, Any] = {}
    for key, kind in RUN_DOCUMENT_FIELDS.items():
        doc[key] = 0 if kind is int else "" if kind is str else {} if kind is dict else None
    doc.update(manifest_version=7, seed=3, completed_steps=10, feature_fit_scope="train_mask_only")
    doc["checkpoint"] = {"path": None, "sha256": None, "kind": None}
    return doc


def test_checkpoint_requires_owned_file_and_verified_runtime_receipt(tmp_path: Path) -> None:
    from zipfile import ZipFile

    from artifacts.checkpoint_resume import build_checkpoint_identity, write_checkpoint_receipt

    run = tmp_path / "outputs" / "run"
    run.mkdir(parents=True)
    ckpt = run / "model.zip"
    with ZipFile(ckpt, "w") as archive:
        archive.writestr("model", "fixture")
    runtime = Path(f"{ckpt}.runtime")
    runtime.write_bytes(b"runtime")
    identity = build_checkpoint_identity(
        campaign_id="c",
        arm="a",
        source_commit="commit",
        config_sha256="a" * 64,
        data_manifest_sha256="b" * 64,
        phase="train_seed",
        seed=3,
        fold=None,
        requested_transitions=20,
    )
    write_checkpoint_receipt(
        ckpt,
        identity=identity,
        num_timesteps=10,
        training_runtime_sha256=hashlib.sha256(runtime.read_bytes()).hexdigest(),
    )
    doc = _v7_document()
    snapshot = run / "config.yaml"
    snapshot.write_text("fixture: true\n", encoding="utf-8")
    doc["config"] = {
        "path": str(snapshot),
        "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
    }
    doc["source"] = {"head": "commit"}
    doc["checkpoint"] = {
        "path": str(ckpt),
        "sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        "kind": "full_resume",
    }
    manifest = run / "run_manifest.json"
    manifest.write_text(json.dumps(doc), encoding="utf-8")
    args = (tmp_path, "outputs/run", "outputs/run/model.zip")
    assert not verify_checkpoint_eligibility(*args)["resume_allowed"]
    assert verify_checkpoint_eligibility(*args, expected_identity=identity, maximum_timesteps=20)[
        "resume_allowed"
    ]
    assert not verify_checkpoint_eligibility(
        *args, expected_identity=identity | {"seed": 4}, maximum_timesteps=20
    )["resume_allowed"]
    runtime.write_bytes(b"changed")
    assert not verify_checkpoint_eligibility(
        *args, expected_identity=identity, maximum_timesteps=20
    )["resume_allowed"]
    other = run / "other.zip"
    other.write_bytes(ckpt.read_bytes())
    assert not verify_checkpoint_eligibility(
        tmp_path,
        "outputs/run",
        "outputs/run/other.zip",
        expected_identity=identity,
        maximum_timesteps=20,
    )["resume_allowed"]
    manifest.write_text(
        json.dumps(
            {
                "resume_kind": "full_resume",
                "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    assert not verify_checkpoint_eligibility(*args)["resume_allowed"]


def test_v7_role_from_export_and_unknown_or_corrupt_never_selectable(tmp_path: Path) -> None:
    run = tmp_path / "outputs" / "run"
    run.mkdir(parents=True)
    (run / "run_manifest.json").write_text(json.dumps(_v7_document()), encoding="utf-8")
    (run / "report_export_timing.json").write_text(
        json.dumps({"evaluation_period_role": "final_report_only"}), encoding="utf-8"
    )
    view = inspect_run_governance(tmp_path, "outputs/run")
    assert view["evidence_role"] == "final_report_only"
    assert view["selection_blocked"]
    (run / "run_manifest.json").write_text("{broken", encoding="utf-8")
    view = inspect_run_governance(tmp_path, "outputs/run")
    assert view["validity"] == "invalid"
    assert view["selection_blocked"]


def test_run_governance_preserves_missing_metrics_and_breached_outcomes(tmp_path: Path) -> None:
    """Verify missing metrics stay unavailable (never 0) and breached runs are preserved."""
    run_dir = tmp_path / "outputs" / "breached_run"
    run_dir.mkdir(parents=True)
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "run_id": "breached_run",
                "period_role": "report_only",
                "breached": True,
                "net_pnl_usd": -2500.0,
                "sharpe_ratio": None,
                "trade_count": 4,
            }
        ),
        encoding="utf-8",
    )
    view = inspect_run_governance(tmp_path, "outputs/breached_run")
    assert view["outcome"] == "breached"
    assert view["selection_blocked"] is True
    assert view["metrics"]["sharpe_ratio"]["value"] is None
    assert view["metrics"]["sharpe_ratio"]["availability"] == "unavailable"


def test_compare_runs_blocks_locked_oos_and_flags_protocol_diffs(tmp_path: Path) -> None:
    """Verify comparison blocks selection on report_only and flags mismatched cost models."""
    for name, role, cost in [
        ("run_a", "development", "cost_v1"),
        ("run_b", "report_only", "cost_v2"),
    ]:
        d = tmp_path / "outputs" / name
        d.mkdir(parents=True)
        (d / "summary.json").write_text(
            json.dumps(
                {
                    "run_id": name,
                    "period_role": role,
                    "cost_model": cost,
                    "dataset_identity": "ds1",
                    "risk_limits": "r1",
                    "action_mode": "deterministic",
                    "trade_count": 0,
                }
            ),
            encoding="utf-8",
        )
    cmp_res = compare_studio_runs(tmp_path, ["outputs/run_a", "outputs/run_b"])
    assert cmp_res["status"] == "blocked"
    assert cmp_res["selection_allowed"] is False
    assert any("cost_model" in d for d in cmp_res["differences"])
    assert all(r["outcome"] == "no_trade" for r in cmp_res["runs"])


def test_action_preview_refuses_locked_oos_and_operations_keeps_gpu_unknown(
    tmp_path: Path,
) -> None:
    """Verify launch preview never executes, blocks locked OOS, and GPU util stays unknown."""
    (tmp_path / "config" / "base").mkdir(parents=True)
    (tmp_path / "config" / "base" / "default.yaml").write_text(
        "env:\n  reward_mode: dsr\naccount:\n  initial_balance: 100000\n", encoding="utf-8"
    )
    prev_dev = build_action_preview(
        tmp_path, {"study_id": "s1", "period_role": "development", "seed": 1}
    )
    assert prev_dev["executed"] is False
    assert prev_dev["can_submit"] is False
    assert "Study is not registered." in prev_dev["blocking_reasons"]

    prev_seed2 = build_action_preview(
        tmp_path, {"study_id": "s1", "period_role": "development", "seed": 2}
    )
    assert prev_seed2["preview_id"] != prev_dev["preview_id"]

    prev_oos = build_action_preview(
        tmp_path, {"study_id": "s1", "period_role": "report_only", "seed": 1}
    )
    assert prev_oos["can_submit"] is False
    assert len(prev_oos["blocking_reasons"]) >= 1

    ops = inspect_operations_status(tmp_path, [])
    assert ops["gpu_utilization"]["status"] == "unknown"
    assert ops["gpu_utilization"]["value_pct"] is None
    assert ops["training_progress"]["monitor_label"] == "train_prefix_monitor"

    with pytest.raises(ValueError, match="explicit daily and maximum loss limits"):
        inspect_risk_parity(tmp_path)
    canonical = Path(__file__).resolve().parents[3] / "config/base/default.yaml"
    (tmp_path / "config/base/default.yaml").write_text(canonical.read_text(), encoding="utf-8")
    risk = inspect_risk_parity(tmp_path)
    assert risk["live_broker_locked"] is True


def test_http_governance_origin_guard_and_traversal_refusal(tmp_path: Path) -> None:
    """Verify foreign Origin POST returns 403 and path traversal run-detail returns 400."""
    state = StudioState(repo_root=tmp_path)
    server = serve_studio(state, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        req = urllib.request.Request(
            f"{base}/api/governance/preview-action",
            data=json.dumps({"study_id": "s1"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5)
        assert exc_info.value.code == 403

        with pytest.raises(urllib.error.HTTPError) as exc_info2:
            urllib.request.urlopen(f"{base}/api/governance/run-detail?path=../../etc", timeout=5)
        assert exc_info2.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_a14_policy_classification_labels_are_explicit(tmp_path: Path) -> None:
    """Verify random, baseline, and checkpoint runs get distinct explicit policy labels."""
    cases = [
        ("r_rand", {"policy_type": "random"}, "random_policy", "Random Policy (Sanity Only)"),
        ("r_base", {"policy_type": "rule_baseline"}, "rule_baseline", "Rule Baseline"),
        (
            "r_ckpt",
            {"checkpoint_path": "outputs/m.zip"},
            "checkpoint_evaluation",
            "Checkpoint Evaluation",
        ),
    ]
    for name, payload, exp_type, exp_label in cases:
        d = tmp_path / "outputs" / name
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps(payload), encoding="utf-8")
        view = inspect_run_governance(tmp_path, f"outputs/{name}")
        assert view["policy_type"] == exp_type
        assert view["policy_label"] == exp_label


def test_comparison_requires_explicit_matching_protocol(tmp_path: Path) -> None:
    for name in ("a", "b"):
        run = tmp_path / "outputs" / name
        run.mkdir(parents=True)
        doc = _v7_document()
        doc.update(
            datasets={"training": {"sha256": "a" * 64}},
            split={
                key: "2020-01-01"
                for key in (
                    "train_start",
                    "train_end",
                    "test_start",
                    "evaluation_start",
                    "evaluation_end",
                )
            },
            action_schema={"mode": "discrete"},
            execution_protocol={
                "costs": {"fee": 1},
                "trading_policy": {"limit": 1},
                "execution": {"mode": "bar"},
                "primary_symbol": "US100",
            },
            training_protocol={
                "study_id": "registered-study",
                "seed": 3,
                "worker_seeds": [3],
                "algorithm": "ppo",
                "requested_steps": 10,
            },
            metrics_protocol={"evaluation_period_role": "development_validation"},
        )
        (run / "run_manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    assert not compare_studio_runs(tmp_path, ["outputs/a", "outputs/b"])["selection_allowed"]
    doc["training_protocol"].pop("study_id")
    (tmp_path / "outputs/b/run_manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    assert not compare_studio_runs(tmp_path, ["outputs/a", "outputs/b"])["selection_allowed"]


def test_selection_provenance_rejects_exposed_dates_and_forged_config(tmp_path: Path) -> None:
    """A declared development role cannot override dates or the owning config hash."""
    from qrl.studio.governance import _development_selection_errors

    run = tmp_path / "outputs" / "run"
    run.mkdir(parents=True)
    config = run / "config.yaml"
    config.write_text(
        "data:\n  split:\n    train_start: '2024-01-01'\n    train_end: '2025-01-01'\n"
        "    test_start: '2027-01-01'\n    test_end: '2027-12-31'\n"
        "evaluation:\n  period_role: development_validation\n"
        "  development_start: '2026-02-01'\n  development_end: '2026-03-01'\n",
        encoding="utf-8",
    )
    import hashlib

    digest = hashlib.sha256(config.read_bytes()).hexdigest()
    manifest: dict[str, Any] = {
        "config": {"path": str(config), "sha256": digest},
        "split": {
            "train_start": "2024-01-01",
            "train_end": "2025-01-01",
            "evaluation_start": "2026-02-01",
            "evaluation_end": "2026-03-01",
            "test_start": "2027-01-01",
            "test_end": "2027-12-31",
        },
        "metrics_protocol": {
            "evaluation_period_role": "development_validation",
            "evaluation_scope": "development_validation",
            "report_only_test_evaluation": "not_applicable",
            "source_context": {
                "loaded_data_end_inclusive": "2026-03-01",
                "validation_decision_start": "2026-02-01",
                "development_validation_end": "2026-03-01",
            },
        },
    }
    assert _development_selection_errors(tmp_path, run, manifest)
    manifest["config"]["sha256"] = "0" * 64
    assert _development_selection_errors(tmp_path, run, manifest)


def test_development_selection_requires_consistent_dates_and_loaded_cap(tmp_path: Path) -> None:
    """Check inclusive boundaries, report stages and independent config identity."""
    import hashlib

    import yaml
    from qrl.studio.governance import _development_selection_errors

    run = tmp_path / "outputs" / "run"
    run.mkdir(parents=True)
    split = dict(
        train_start="2024-01-01",
        train_end="2024-12-31",
        evaluation_start="2025-01-01",
        evaluation_end="2025-12-31",
        test_start="2026-01-01",
        test_end="2026-10-16",
    )
    config = run / "config.yaml"

    def write_config() -> dict[str, Any]:
        cfg = {
            "data": {
                "split": {
                    k: split[k] for k in ("train_start", "train_end", "test_start", "test_end")
                }
            },
            "evaluation": {
                "period_role": "development_validation",
                "development_start": split["evaluation_start"],
                "development_end": split["evaluation_end"],
            },
        }
        config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return {"path": str(config), "sha256": hashlib.sha256(config.read_bytes()).hexdigest()}

    protocol: dict[str, Any] = {
        "evaluation_period_role": "development_validation",
        "evaluation_scope": "development_validation",
        "report_only_test_evaluation": "not_applicable",
        "development_validation_evaluation": "completed",
        "source_context": {
            "validation_decision_start": split["evaluation_start"],
            "development_validation_end": split["evaluation_end"],
            "loaded_data_end_inclusive": split["evaluation_end"],
        },
    }
    manifest: dict[str, Any] = {
        "config": write_config(),
        "split": split,
        "metrics_protocol": protocol,
    }
    assert not _development_selection_errors(tmp_path, run, manifest)
    protocol["report_only_test_evaluation"] = "completed"
    assert _development_selection_errors(tmp_path, run, manifest)
    protocol["report_only_test_evaluation"] = "not_applicable"
    protocol["source_context"]["loaded_data_end_inclusive"] = "2026-01-01"
    assert _development_selection_errors(tmp_path, run, manifest)
    protocol["source_context"]["loaded_data_end_inclusive"] = "2025-12-31"
    manifest["config"]["sha256"] = "0" * 64
    assert _development_selection_errors(tmp_path, run, manifest)
    split.update(
        evaluation_start="2026-02-01",
        evaluation_end="2026-03-01",
        test_start="2027-01-01",
        test_end="2027-12-31",
    )
    manifest["config"] = write_config()
    protocol["source_context"].update(
        validation_decision_start=split["evaluation_start"],
        development_validation_end=split["evaluation_end"],
        loaded_data_end_inclusive=split["evaluation_end"],
    )
    assert _development_selection_errors(tmp_path, run, manifest)


def test_operations_rejects_stale_gpu_and_evaluation_eta(tmp_path: Path) -> None:
    from qrl.studio.governance import _measured_operations

    now = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
    gpu = {"observed_at_utc": "2026-12-29T11:00:00+00:00", "value_pct": 75}
    progress = {
        "stage": "evaluating",
        "previous_steps": 10,
        "steps": 20,
        "target_steps": 100,
        "previous_at_utc": "2026-12-29T11:59:50+00:00",
        "observed_at_utc": "2026-12-29T12:00:00+00:00",
    }
    result = _measured_operations(now, gpu, progress)
    assert result["gpu_utilization"]["value_pct"] is None
    assert result["training_progress"]["eta_seconds"] is None
    gpu["observed_at_utc"] = now.isoformat()
    progress["stage"] = "training"
    result = _measured_operations(now, gpu, progress)
    assert result["gpu_utilization"]["value_pct"] == 75
    assert result["training_progress"]["eta_seconds"] == 80


def test_job_measurements_use_scoped_files_and_real_timestamps(tmp_path: Path) -> None:
    from qrl.studio.governance import _job_measurements, _measured_operations

    scope = tmp_path / "outputs" / "new"
    run = scope / "run"
    run.mkdir(parents=True)
    now = datetime.now(UTC)
    (scope / "resources.csv").write_text(
        f"timestamp_utc,gpu_utilization_pct\n{now.isoformat()},73\n", encoding="utf-8"
    )
    model = run / "model"
    model.mkdir()
    sample = {
        "schema": "training-progress-v1",
        "seed": 42,
        "stage": "training",
        "steps": 20,
        "target_steps": 100,
        "previous_steps": 10,
        "observed_at_utc": now.isoformat(),
        "previous_at_utc": (now - timedelta(seconds=10)).isoformat(),
    }
    (model / "training_progress.json").write_text(json.dumps(sample))
    job = {
        "status": "running",
        "worker_process": {"status": "running"},
        "kind": "train",
        "required_outputs": [str(scope)],
        "target_steps": 100,
        "target_seeds": [42],
    }
    gpu, progress = _job_measurements(tmp_path, [job])
    measured = _measured_operations(datetime.now(UTC), gpu, progress)
    assert measured["gpu_utilization"]["value_pct"] == 73
    assert measured["training_progress"]["eta_seconds"] == 80
    job["target_seeds"] = [42, 43]
    assert _job_measurements(tmp_path, [job])[1] is None
    job["status"] = "queued"
    assert _job_measurements(tmp_path, [job]) == (None, None)
    job["status"] = "running"
    job["worker_process"] = {"status": "unverified"}
    assert _job_measurements(tmp_path, [job]) == (None, None)
