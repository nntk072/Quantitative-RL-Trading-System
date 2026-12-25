from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from research_tools.evaluation.evaluation import run_supervised_candidate_controls as controls
from tests.integration.parity import result_registry_support as registry_support

from artifacts.blobs import BlobStore
from artifacts.identity import file_sha256
from decisioning.trade_setup import trade_setup_candidate_id
from evaluation.candidate_outcomes import (
    CandidateConditionalOutcome,
    candidate_supervised_label,
)
from evaluation.candidate_proposal import CandidateProposal
from evaluation.ledger import evaluate_episode_ledger, open_episode_ledger
from evaluation.supervised_controls import (
    LightGBMBinaryClassifier,
    PlattCalibrator,
    WeightedLogisticRegression,
    fit_chronological_meta_model,
    load_lightgbm_inference_bundle,
    load_logistic_inference_bundle,
)
from experiments.registry.projection import open_registry, rebuild_registry
from experiments.registry.publish import (
    EvaluationLedgerInput,
    attempt_with_evaluation_ledgers_rows,
    publish_candidate_horizon_mapping,
    publish_candidate_horizon_mapping_set,
    publish_candidate_label_contract,
    publish_rows,
    register_protocol_binding,
)
from experiments.registry.queries import incomplete_attempts, registered_run_identity
from experiments.registry.records import RegistryLayout
from features.context.trade_setup_candidates import trade_setup_candidate_feature_columns
from market_data.loading.ticks import TickBook

FloatArray = NDArray[np.float64]


def _capture_registered_bundle_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, tuple[FloatArray, FloatArray, FloatArray, float]]:
    expected: dict[str, tuple[FloatArray, FloatArray, FloatArray, float]] = {}

    def wrap_export(export: Any) -> Any:
        def capture(**kwargs: Any) -> Any:
            output_path = Path(kwargs["output_path"])
            arm_id = output_path.name.removesuffix(".inference.json")
            feature_count = len(kwargs["feature_columns"]) + 4
            probe: FloatArray = (
                np.linspace(-0.4, 0.4, 3 * feature_count)
                .reshape(3, feature_count)
                .astype(np.float64, copy=False)
            )
            model = kwargs["model"]
            calibrator = kwargs["calibrator"]
            threshold = float(kwargs["threshold"])
            probabilities: FloatArray = np.asarray(model.predict_proba(probe), dtype=np.float64)
            calibrated: FloatArray = np.asarray(
                calibrator.transform(probabilities), dtype=np.float64
            )
            restored, restored_calibrator, restored_threshold = export(**kwargs)
            np.testing.assert_allclose(
                restored.predict_proba(probe), probabilities, rtol=0.0, atol=1e-12
            )
            np.testing.assert_allclose(
                restored_calibrator.transform(probabilities), calibrated, rtol=0.0, atol=1e-12
            )
            assert restored_threshold == threshold
            expected[arm_id] = (probe, probabilities, calibrated, threshold)
            return restored, restored_calibrator, restored_threshold

        return capture

    monkeypatch.setattr(
        controls,
        "_export_reload_native_logistic_bundle",
        wrap_export(controls._export_reload_native_logistic_bundle),
    )
    monkeypatch.setattr(
        controls,
        "_export_reload_native_lightgbm_bundle",
        wrap_export(controls._export_reload_native_lightgbm_bundle),
    )
    return expected


def test_registered_logistic_export_roundtrips_in_fresh_process_and_rejects_reordered_features(
    tmp_path,
) -> None:
    feature_columns = ("M1_open_norm", "atr_5")
    feature_names = controls._candidate_model_feature_names(feature_columns)
    x = np.asarray(
        [
            [-1.2, 0.1, 1, 1, 0, 0],
            [-0.8, 0.4, 2, -1, 1, 2],
            [-0.3, -0.5, 3, 1, 2, 1],
            [0.2, 0.7, 4, -1, 0, 3],
            [0.6, -0.2, 5, 1, 1, 0],
            [1.1, 0.5, 6, -1, 2, 2],
            [1.4, -0.4, 7, 1, 0, 1],
            [1.8, 0.3, 8, -1, 1, 3],
        ],
        dtype=np.float64,
    )
    y = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float64)
    model = WeightedLogisticRegression(reg_lambda=0.5).fit(x, y)
    calibrator = PlattCalibrator(1.2, -0.15, False)
    threshold = 0.57

    bundle_path = tmp_path / "b_logistic.inference.json"
    restored, restored_calibrator, restored_threshold = (
        controls._export_reload_native_logistic_bundle(
            output_path=bundle_path,
            model=model,
            calibrator=calibrator,
            threshold=threshold,
            feature_columns=feature_columns,
            dataset_id="registered-dataset",
            dataset_sha256="a" * 64,
            config_sha256="b" * 64,
        )
    )

    raw_probabilities = model.predict_proba(x)
    np.testing.assert_allclose(restored.predict_proba(x), raw_probabilities, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(
        restored_calibrator.transform(restored.predict_proba(x)),
        calibrator.transform(raw_probabilities),
        rtol=0.0,
        atol=1e-14,
    )
    assert restored_threshold == threshold

    repository_root = Path(__file__).resolve().parents[3]
    child_script = """
import json
import sys
from pathlib import Path
import numpy as np
from evaluation.supervised_controls import load_logistic_inference_bundle

bundle_path, feature_names_json, matrix_json = sys.argv[1:]
model, calibrator, threshold = load_logistic_inference_bundle(
    Path(bundle_path).read_bytes(),
    feature_names=json.loads(feature_names_json),
    dataset_id="registered-dataset",
    dataset_sha256="a" * 64,
    config_sha256="b" * 64,
)
matrix = np.asarray(json.loads(matrix_json), dtype=np.float64)
probabilities = model.predict_proba(matrix)
calibrated = calibrator.transform(probabilities)
print(json.dumps({
    "probabilities": probabilities.tolist(),
    "calibrated": calibrated.tolist(),
    "threshold": threshold,
    "decisions": (calibrated >= threshold).astype(int).tolist(),
}))
"""
    child_env = dict(os.environ)
    inherited_pythonpath = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = os.pathsep.join(
        value for value in (str(repository_root), inherited_pythonpath) if value
    )
    child_result = subprocess.run(
        [
            sys.executable,
            "-c",
            child_script,
            str(bundle_path),
            json.dumps(feature_names),
            json.dumps(x.tolist()),
        ],
        check=True,
        capture_output=True,
        cwd=repository_root,
        env=child_env,
        text=True,
    )
    fresh_process = json.loads(child_result.stdout)
    np.testing.assert_allclose(
        fresh_process["probabilities"], raw_probabilities, rtol=0.0, atol=1e-14
    )
    calibrated_probabilities = calibrator.transform(raw_probabilities)
    np.testing.assert_allclose(
        fresh_process["calibrated"], calibrated_probabilities, rtol=0.0, atol=1e-14
    )
    assert fresh_process["threshold"] == threshold
    assert (
        fresh_process["decisions"] == (calibrated_probabilities >= threshold).astype(int).tolist()
    )

    with pytest.raises(ValueError, match="identity or feature order"):
        load_logistic_inference_bundle(
            bundle_path.read_bytes(),
            feature_names=tuple(reversed(feature_names)),
            dataset_id="registered-dataset",
            dataset_sha256="a" * 64,
            config_sha256="b" * 64,
        )


def test_registered_ledger_preserves_incomplete_trace_and_no_trade(tmp_path: Path) -> None:
    account_trace = pd.DataFrame(
        [
            {
                "session_id": 0,
                "equity": 101.0,
                "session_start_equity": 100.0,
                "cumulative_payouts": 0.0,
            }
        ]
    )
    payload = {
        "equity": pd.Series([100.0, 101.0]),
        "trade_fill_event_ledger": pd.DataFrame(columns=["type", "position_complete"]),
        "evaluation": {
            "initial_balance": 100.0,
            "periods_per_year": 1000,
            "n_sessions": 1,
            "n_breach_sessions": 0,
            "completed_data_split": True,
            "account_state_trace": account_trace,
            "account_state_trace_complete": False,
            "breach_events": [],
        },
    }

    manifest_path = controls._write_registered_episode_ledger(tmp_path / "ledger", payload)
    episode = open_episode_ledger(manifest_path.parent)
    result = evaluate_episode_ledger(manifest_path.parent)

    assert episode.spec.account_state_trace_complete is False
    assert episode.breach_events_recorded is True
    assert result.status == "no_trade"


def test_registered_evaluation_input_is_development_only_and_binds_arm_model(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "arm.inference.json"
    model_path.write_bytes(b"synthetic inference bundle")
    model_sha = file_sha256(model_path)
    payload = {
        "equity": pd.Series([100.0, 101.0]),
        "trade_fill_event_ledger": pd.DataFrame(columns=["type", "position_complete"]),
        "evaluation": {
            "initial_balance": 100.0,
            "periods_per_year": 1000,
            "n_sessions": 1,
            "n_breach_sessions": 0,
            "completed_data_split": True,
            "account_state_trace": pd.DataFrame(),
            "account_state_trace_complete": False,
            "breach_events": [],
        },
    }
    artifacts = {"arm-a": (model_path, model_sha)}

    dev_input = controls._registered_evaluation_input(
        "development_validation", "arm-a", tmp_path / "dev", payload, artifacts
    )
    report_input = controls._registered_evaluation_input(
        "exposed_report_only", "arm-a", tmp_path / "report", payload, artifacts
    )

    assert dev_input is not None
    assert dev_input.model_artifact_sha256 == model_sha
    assert dev_input.window == "development_validation/arm-a"
    assert not dev_input.ledger_dir.exists()
    with pytest.raises(ValueError, match="unsupported supervised evaluation split role"):
        controls._registered_evaluation_input(
            "mystery", "arm-a", tmp_path / "bad", payload, artifacts
        )
    with pytest.raises(ValueError, match="has no registered model artifact"):
        controls._registered_evaluation_input(
            "development_validation", "arm-missing", tmp_path / "missing", payload, artifacts
        )
    assert not (tmp_path / "bad" / "episode_ledger").exists()
    assert not (tmp_path / "missing" / "episode_ledger").exists()
    assert report_input is None
    assert not (tmp_path / "report" / "episode_ledger").exists()


def test_synthetic_run_publication_joins_each_dev_arm_model_and_ledger(
    tmp_path: Path,
) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    work = tmp_path / "study-work"
    work.mkdir()
    plan, _ = registry_support.publish_study(layout, work)
    blobs = BlobStore(layout.blobs)
    identity = plan.runs[0].identity
    con = open_registry(layout, blobs)
    try:
        identity = registered_run_identity(
            con, study_id=registry_support.STUDY, run_id=identity.run_id
        )
    finally:
        con.close()

    payloads = {
        "arm-a": {
            "equity": pd.Series([100.0, 101.0]),
            "trade_fill_event_ledger": pd.DataFrame(columns=["type", "position_complete"]),
            "evaluation": {
                "initial_balance": 100.0,
                "periods_per_year": 1000,
                "n_sessions": 1,
                "n_breach_sessions": 0,
                "completed_data_split": True,
                "account_state_trace": pd.DataFrame(),
                "account_state_trace_complete": True,
                "breach_events": [],
            },
        },
        "arm-b": {
            "equity": pd.Series([100.0, 99.0, 98.0]),
            "trade_fill_event_ledger": pd.DataFrame(
                [
                    {
                        "position_id": "p1",
                        "type": "open",
                        "pnl": None,
                        "net_pnl": None,
                        "position_complete": None,
                        "position_net_pnl": None,
                    },
                    {
                        "position_id": "p1",
                        "type": "close",
                        "pnl": -2.0,
                        "net_pnl": -2.0,
                        "position_complete": True,
                        "position_net_pnl": -2.0,
                    },
                ]
            ),
            "evaluation": {
                "initial_balance": 100.0,
                "periods_per_year": 1000,
                "n_sessions": 1,
                "n_breach_sessions": 0,
                "completed_data_split": True,
                "account_state_trace": pd.DataFrame(),
                "account_state_trace_complete": True,
                "breach_events": [],
            },
        },
    }
    model_artifacts: dict[str, tuple[Path, str]] = {}
    inputs: list[EvaluationLedgerInput] = []
    train_x = np.asarray(
        [
            [-1.2, 0.1],
            [-0.8, 0.4],
            [-0.3, -0.5],
            [0.2, 0.7],
            [0.6, -0.2],
            [1.1, 0.5],
            [1.4, -0.4],
            [1.8, 0.3],
        ],
        dtype=np.float64,
    )
    train_y = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float64)
    dev_x = np.asarray(
        [
            [-1.0, 0.6],
            [-0.6, -0.3],
            [-0.2, 0.8],
            [0.1, -0.7],
            [0.5, 0.2],
            [0.9, -0.4],
            [1.3, 0.9],
            [1.7, -0.1],
        ],
        dtype=np.float64,
    )
    dev_y = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float64)

    def with_candidate_meta_features(base: FloatArray) -> FloatArray:
        row_values = np.linspace(0.0, 1.0, len(base), dtype=np.float64)
        meta_features = np.column_stack(
            [
                row_values + index / 10.0
                for index in range(len(controls.CANDIDATE_META_FEATURE_NAMES))
            ]
        )
        return np.column_stack((base, meta_features))

    train_x = with_candidate_meta_features(train_x)
    dev_x = with_candidate_meta_features(dev_x)
    for arm_id in ("arm-a", "arm-b"):
        arm_y = train_y if arm_id == "arm-a" else 1.0 - train_y
        arm_dev_y = dev_y if arm_id == "arm-a" else 1.0 - dev_y
        fitted = fit_chronological_meta_model(
            model_family="logistic",
            x_train=train_x,
            y_train=arm_y,
            w_train=np.ones_like(arm_y),
            x_dev=dev_x,
            y_dev=arm_dev_y,
            r_dev=np.where(arm_dev_y == 1.0, 0.5, -0.5),
            w_dev=np.ones_like(arm_dev_y),
            seed=7,
        )
        model = fitted["model"]
        calibrator = fitted["calibrator"]
        threshold = float(fitted["threshold"])
        assert isinstance(model, WeightedLogisticRegression)
        assert isinstance(calibrator, PlattCalibrator)
        model_path = tmp_path / f"{arm_id}.inference.json"
        restored, restored_calibrator, restored_threshold = (
            controls._export_reload_native_logistic_bundle(
                output_path=model_path,
                model=model,
                calibrator=calibrator,
                threshold=threshold,
                feature_columns=("f0", "f1"),
                dataset_id="ds-synthetic",
                dataset_sha256=hashlib.sha256(b"frozen synthetic dataset").hexdigest(),
                config_sha256=hashlib.sha256(b"frozen synthetic config").hexdigest(),
            )
        )
        np.testing.assert_allclose(
            restored.predict_proba(train_x), model.predict_proba(train_x), rtol=0.0, atol=1e-14
        )
        assert restored_calibrator.fallback_identity is True
        assert restored_threshold == threshold
        model_artifacts[arm_id] = (model_path, file_sha256(model_path))
        item = controls._registered_evaluation_input(
            "development_validation", arm_id, tmp_path / arm_id, payloads[arm_id], model_artifacts
        )
        assert item is not None
        controls._stage_registered_evaluation(
            registry_blobs=blobs,
            evaluation_input=item,
            payload=payloads[arm_id],
            model_path=model_path,
            expected_model_sha256=model_artifacts[arm_id][1],
            failure_progress=None,
        )
        inputs.append(item)
    assert len({digest for _path, digest in model_artifacts.values()}) == 2
    assert (
        controls._registered_evaluation_input(
            "exposed_report_only",
            "arm-a",
            tmp_path / "report-only",
            payloads["arm-a"],
            model_artifacts,
        )
        is None
    )
    assert not (tmp_path / "report-only" / "episode_ledger").exists()

    model_refs = {arm_id: digest for arm_id, (_path, digest) in model_artifacts.items()}
    rows = attempt_with_evaluation_ledgers_rows(
        blobs,
        identity=identity,
        attempt_number=2,
        evaluations=tuple(inputs),
        config_bytes=b"synthetic config",
        code_identity=registry_support.CODE,
    )
    publish_rows(layout, "supervised-controls-caller-integration", rows)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        joined = con.execute(
            "SELECT e.metric_window, e.status, e.is_no_trade, e.is_negative, "
            "e.model_artifact_sha256, e.ledger_identity, a.run_id, a.attempt_number, "
            "a.scientific_outcome "
            "FROM evaluations e JOIN artifact_refs ar ON ar.sha256 = e.model_artifact_sha256 "
            "JOIN run_attempts a ON a.attempt_id = e.attempt_id "
            "JOIN comparison_memberships m ON m.run_id = a.run_id "
            "WHERE m.study_id = ? AND a.run_id = ? AND a.attempt_number = ? "
            "AND EXISTS (SELECT 1 FROM ledger_artifacts la "
            "WHERE la.evaluation_id = e.evaluation_id) "
            "ORDER BY e.metric_window",
            [registry_support.STUDY, identity.run_id, 2],
        ).fetchall()
    finally:
        con.close()

    assert {row[0] for row in joined} == {
        "development_validation/arm-a",
        "development_validation/arm-b",
    }
    assert len(joined) == 2
    for row, item in zip(joined, inputs, strict=True):
        arm_id = item.window.rsplit("/", 1)[-1]
        assert row[0] == item.window
        assert row[4] == model_refs[arm_id] == item.model_artifact_sha256
        assert row[5] == evaluate_episode_ledger(item.ledger_dir).ledger_identity
        assert row[6] == identity.run_id
        assert row[7] == 2
        if arm_id == "arm-a":
            assert row[1:4] == ("no_trade", True, False)
        else:
            assert row[1:4] == ("complete", False, True)
        assert row[8] == "mixed"


def test_main_retains_registered_postledger_failure_and_reraises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.configuration.variant_registry import RunIdentity

    config_path = tmp_path / "config.yaml"
    config_path.write_text("x: 1\n", encoding="utf-8")
    registry_root = tmp_path / "registry"
    output_dir = tmp_path / "output"
    ledger_path = (
        output_dir / "account_paths/development_validation/arm-a/episode_ledger/ledger.json"
    )
    ledger_path.parent.mkdir(parents=True)
    ledger_path.write_text("{}", encoding="utf-8")
    identity = RunIdentity("a" * 64, 1, "b" * 64, "c" * 64)
    recorded: dict[str, object] = {}

    class _Connection:
        def close(self) -> None:
            return None

    def fail_impl(*_args: object, **_kwargs: object) -> int:
        raise RuntimeError("synthetic fit failure")

    def capture_attempt(_blobs: object, **kwargs: object) -> dict[str, object]:
        recorded.update(kwargs)
        return {"run_attempts": [{"attempt_id": "attempt-001"}]}

    monkeypatch.setattr(controls, "_main_impl", fail_impl)
    monkeypatch.setattr(controls, "open_registry", lambda *_args, **_kwargs: _Connection())
    monkeypatch.setattr(controls, "registered_run_identity", lambda *_args, **_kwargs: identity)
    monkeypatch.setattr(controls, "attempt_rows", capture_attempt)
    monkeypatch.setattr(controls, "publish_rows", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        controls,
        "record_run_attempt_started",
        lambda *_args, **_kwargs: SimpleNamespace(
            tables={"run_attempt_events": ({"code_identity": "synthetic-code"},)}
        ),
    )
    monkeypatch.setattr(controls, "record_run_attempt_terminal", lambda *_args, **_kwargs: None)

    argv = [
        "--config",
        str(config_path),
        "--output-dir",
        str(output_dir),
        "--registry-root",
        str(registry_root),
        "--study-id",
        "study",
        "--run-id",
        identity.run_id,
        "--dataset-id",
        "dataset",
        "--protocol-sha256",
        "d" * 64,
        "--label-contract-id",
        "label",
        "--horizon-mapping-set-id",
        "e" * 64,
        "--attempt-number",
        "2",
    ]
    with pytest.raises(RuntimeError, match="synthetic fit failure"):
        controls.main(argv)

    assert recorded["identity"] == identity
    assert recorded["engineering_status"] == "failed"
    assert recorded["attempt_number"] == 2
    assert recorded["failure_reason"] == "supervised evaluation failure: RuntimeError"
    assert ledger_path.is_file()


def test_main_records_registered_success_after_implementation_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.configuration.variant_registry import RunIdentity

    config_path = tmp_path / "config.yaml"
    config_path.write_text("x: 1\n", encoding="utf-8")
    registry_root = tmp_path / "registry"
    identity = RunIdentity("a" * 64, 1, "b" * 64, "c" * 64)
    terminal: dict[str, object] = {}

    class _Connection:
        def close(self) -> None:
            return None

    monkeypatch.setattr(controls, "_main_impl", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(controls, "open_registry", lambda *_args, **_kwargs: _Connection())
    monkeypatch.setattr(controls, "registered_run_identity", lambda *_args, **_kwargs: identity)
    monkeypatch.setattr(
        controls,
        "record_run_attempt_started",
        lambda *_args, **_kwargs: SimpleNamespace(
            tables={"run_attempt_events": ({"code_identity": "synthetic-code"},)}
        ),
    )
    monkeypatch.setattr(
        controls,
        "record_run_attempt_terminal",
        lambda *_args, **kwargs: terminal.update(kwargs),
    )

    argv = [
        "--config",
        str(config_path),
        "--output-dir",
        str(tmp_path / "output"),
        "--registry-root",
        str(registry_root),
        "--study-id",
        "study",
        "--run-id",
        identity.run_id,
        "--dataset-id",
        "dataset",
        "--protocol-sha256",
        "d" * 64,
        "--label-contract-id",
        "label",
        "--horizon-mapping-set-id",
        "e" * 64,
        "--attempt-number",
        "2",
    ]

    assert controls.main(argv) == 0
    assert terminal == {
        "identity": identity,
        "attempt_number": 2,
        "engineering_status": "succeeded",
    }


def test_process_exit_leaves_registered_attempt_unresolved_for_recovery(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    work = tmp_path / "study-work"
    work.mkdir()
    plan, _effective = registry_support.publish_study(layout, work)
    identity = plan.runs[0].identity
    config_path = tmp_path / "config.yaml"
    config_path.write_text("x: 1\n", encoding="utf-8")
    argv = [
        "--config",
        str(config_path),
        "--output-dir",
        str(tmp_path / "output"),
        "--registry-root",
        str(layout.root),
        "--study-id",
        registry_support.STUDY,
        "--run-id",
        identity.run_id,
        "--dataset-id",
        "dataset",
        "--protocol-sha256",
        "d" * 64,
        "--label-contract-id",
        "label",
        "--horizon-mapping-set-id",
        "e" * 64,
        "--attempt-number",
        "2",
    ]
    child_script = """
import os
import sys
from research_tools.evaluation.evaluation import run_supervised_candidate_controls as controls
controls._main_impl = lambda *_args, **_kwargs: os._exit(23)
raise SystemExit(controls.main(sys.argv[1:]))
"""
    completed = subprocess.run(
        [sys.executable, "-c", child_script, *argv],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 23, completed.stderr

    blobs = BlobStore(layout.blobs)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        unresolved = incomplete_attempts(con).rows
    finally:
        con.close()
    attempt_id = f"{identity.resume_id}/attempt-002"
    assert tuple(row for row in unresolved if row[0] == attempt_id) == (
        (
            attempt_id,
            identity.run_id,
            "unresolved",
            "not_evaluated",
            "no terminal lifecycle event was recorded",
        ),
    )


def test_main_retains_staged_evaluation_when_a_later_arm_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    work = tmp_path / "study-work"
    work.mkdir()
    plan, _ = registry_support.publish_study(layout, work)
    identity = plan.runs[0].identity
    blobs = BlobStore(layout.blobs)
    model_path = tmp_path / "arm-a-model.json"
    model_path.write_bytes(b"first-arm-model")
    model_ref = file_sha256(model_path)
    second_model_path = tmp_path / "arm-b-model.json"
    second_model_path.write_bytes(b"second-arm-model")
    second_model_sha256 = file_sha256(second_model_path)
    ledger_dir = tmp_path / "arm-a-ledger"
    second_ledger_dir = tmp_path / "arm-b-ledger"
    evaluation_input = EvaluationLedgerInput(
        ledger_dir=ledger_dir,
        window="development_validation/arm-a",
        model_artifact_sha256=model_ref,
        model_artifact_media_type="application/json",
    )
    second_evaluation_input = EvaluationLedgerInput(
        ledger_dir=second_ledger_dir,
        window="development_validation/arm-b",
        model_artifact_sha256=second_model_sha256,
        model_artifact_media_type="application/json",
    )
    payload = {
        "equity": pd.Series([100.0, 101.0]),
        "trade_fill_event_ledger": pd.DataFrame(columns=["type", "position_complete"]),
        "evaluation": {
            "initial_balance": 100.0,
            "periods_per_year": 1000,
            "n_sessions": 1,
            "n_breach_sessions": 0,
            "completed_data_split": True,
            "account_state_trace": pd.DataFrame(),
            "account_state_trace_complete": True,
            "breach_events": [],
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text("x: 1\n", encoding="utf-8")

    write_ledger = controls._write_registered_episode_ledger

    def fail_second_ledger_write(directory: Path, item_payload: dict[str, Any]) -> Path:
        if directory == second_ledger_dir:
            raise RuntimeError("second arm ledger write failed")
        return write_ledger(directory, item_payload)

    def fail_after_one_arm(*_args: object, failure_progress: object, **_kwargs: object) -> int:
        assert isinstance(failure_progress, controls._FailureProgress)
        failure_progress.config_bytes = b"frozen registered config"
        controls._stage_registered_evaluation(
            registry_blobs=blobs,
            evaluation_input=evaluation_input,
            payload=payload,
            model_path=model_path,
            expected_model_sha256=model_ref,
            failure_progress=failure_progress,
        )
        controls._stage_registered_evaluation(
            registry_blobs=blobs,
            evaluation_input=second_evaluation_input,
            payload=payload,
            model_path=second_model_path,
            expected_model_sha256=second_model_sha256,
            failure_progress=failure_progress,
        )
        raise AssertionError("the injected second ledger failure did not occur")

    monkeypatch.setattr(controls, "_main_impl", fail_after_one_arm)
    monkeypatch.setattr(controls, "_write_registered_episode_ledger", fail_second_ledger_write)
    monkeypatch.setattr(controls, "resolve_registered_label_criterion", lambda **_kwargs: object())
    argv = [
        "--config",
        str(config_path),
        "--output-dir",
        str(tmp_path / "output"),
        "--registry-root",
        str(layout.root),
        "--study-id",
        registry_support.STUDY,
        "--run-id",
        identity.run_id,
        "--dataset-id",
        "dataset",
        "--protocol-sha256",
        "d" * 64,
        "--label-contract-id",
        "label",
        "--horizon-mapping-set-id",
        "e" * 64,
        "--attempt-number",
        "2",
    ]

    with pytest.raises(RuntimeError, match="second arm ledger write failed"):
        controls.main(argv)

    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        attempt = con.execute(
            "SELECT engineering_status, scientific_outcome, failure_reason "
            "FROM run_attempts WHERE run_id = ? AND attempt_number = 2",
            [identity.run_id],
        ).fetchone()
        evaluations = con.execute(
            "SELECT metric_window, model_artifact_sha256 FROM evaluations WHERE attempt_id = ?",
            [f"{identity.resume_id}/attempt-002"],
        ).fetchall()
    finally:
        con.close()

    assert attempt == (
        "failed",
        "no_trade",
        "supervised evaluation failure: RuntimeError",
    )
    assert evaluations == [("development_validation/arm-a", model_ref)]


def test_registered_lightgbm_export_reloads_native_candidate_bundle(tmp_path: Path) -> None:
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(31)
    x = rng.normal(size=(100, 7))
    y = (x[:, 0] + x[:, 1] * x[:, 2] > 0.0).astype(np.float64)
    feature_columns = ("f0", "f1", "f2")
    feature_names = controls._candidate_model_feature_names(feature_columns)
    model = LightGBMBinaryClassifier(
        n_estimators=20,
        max_depth=3,
        num_leaves=7,
        min_child_samples=5,
        seed=7,
    ).fit(x, y)
    path = tmp_path / "c_gbdt.inference.json"
    restored, restored_calibrator, threshold = controls._export_reload_native_lightgbm_bundle(
        output_path=path,
        model=model,
        calibrator=PlattCalibrator(1.0, 0.0, True),
        threshold=0.55,
        feature_columns=feature_columns,
        dataset_id="registered-dataset",
        dataset_sha256="a" * 64,
        config_sha256="b" * 64,
    )

    np.testing.assert_allclose(restored.predict_proba(x), model.predict_proba(x), atol=1e-12)
    assert restored_calibrator.fallback_identity is True
    assert threshold == 0.55
    assert path.is_file()
    assert json.loads(path.read_bytes())["payload"]["format"] == "qrl.supervised.lightgbm.v1"

    with pytest.raises(ValueError, match="identity or feature order"):
        load_lightgbm_inference_bundle(
            path.read_bytes(),
            feature_names=feature_names,
            dataset_id="registered-dataset",
            dataset_sha256="c" * 64,
            config_sha256="b" * 64,
        )

    with pytest.raises(ValueError, match="identity or feature order"):
        load_lightgbm_inference_bundle(
            path.read_bytes(),
            feature_names=feature_names,
            dataset_id="registered-dataset",
            dataset_sha256="a" * 64,
            config_sha256="c" * 64,
        )

    repository_root = Path(__file__).resolve().parents[3]
    child_script = """
import json
import sys
from pathlib import Path
import numpy as np
from evaluation.supervised_controls import load_lightgbm_inference_bundle

bundle_path, feature_names_json, matrix_json = sys.argv[1:]
model, calibrator, threshold = load_lightgbm_inference_bundle(
    Path(bundle_path).read_bytes(),
    feature_names=json.loads(feature_names_json),
    dataset_id="registered-dataset",
    dataset_sha256="a" * 64,
    config_sha256="b" * 64,
)
matrix = np.asarray(json.loads(matrix_json), dtype=np.float64)
probabilities = model.predict_proba(matrix)
calibrated = calibrator.transform(probabilities)
print(json.dumps({
    "probabilities": probabilities.tolist(),
    "calibrated": calibrated.tolist(),
    "threshold": threshold,
    "decisions": (calibrated >= threshold).astype(int).tolist(),
}))
"""
    child_env = dict(os.environ)
    inherited_pythonpath = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = os.pathsep.join(
        value for value in (str(repository_root), inherited_pythonpath) if value
    )
    child_result = subprocess.run(
        [
            sys.executable,
            "-c",
            child_script,
            str(path),
            json.dumps(feature_names),
            json.dumps(x.tolist()),
        ],
        check=True,
        capture_output=True,
        cwd=repository_root,
        env=child_env,
        text=True,
    )
    fresh_process = json.loads(child_result.stdout)
    np.testing.assert_allclose(fresh_process["probabilities"], model.predict_proba(x), atol=1e-12)
    expected_calibrated = restored_calibrator.transform(model.predict_proba(x))
    np.testing.assert_allclose(fresh_process["calibrated"], expected_calibrated, atol=1e-12)
    assert fresh_process["threshold"] == threshold
    assert fresh_process["decisions"] == (expected_calibrated >= threshold).astype(int).tolist()


def test_main_impl_uses_registered_candidate_context_and_publishes_dev_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("lightgbm")
    layout = RegistryLayout(tmp_path / "registry")
    work = tmp_path / "study-work"
    work.mkdir()
    plan, _ = registry_support.publish_study(layout, work)
    identity = plan.runs[0].identity
    study_id = registry_support.STUDY
    run_id = identity.run_id
    dataset_id = "ds-synthetic"
    blobs = BlobStore(layout.blobs)

    protocol_bytes = b"synthetic supervised caller protocol\n"
    protocol_sha256 = hashlib.sha256(protocol_bytes).hexdigest()
    blobs.put_bytes(protocol_bytes, media_type="application/json")
    publish_rows(
        layout,
        f"synthetic-protocol-{protocol_sha256}",
        {
            "artifact_refs": [
                {
                    "sha256": protocol_sha256,
                    "media_type": "application/json",
                    "size_bytes": len(protocol_bytes),
                }
            ]
        },
    )
    register_protocol_binding(
        layout,
        study_id=study_id,
        run_id=run_id,
        protocol_sha256=protocol_sha256,
        media_type="application/json",
    )

    train_index = pd.date_range("2025-01-06 16:30", periods=8, freq="1min", tz="Etc/GMT-3")
    dev_index = pd.date_range("2025-01-07 16:30", periods=12, freq="1min", tz="Etc/GMT-3")
    report_index = pd.date_range("2026-02-02 16:30", periods=8, freq="1min", tz="Etc/GMT-3")
    bar_index = train_index.append(dev_index).append(report_index)
    close = np.full(len(bar_index), 20_000.0)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 2.0,
            "low": close - 2.0,
            "close": close,
            "spread": 0.6,
            "session_id": 0,
            "session": "ny",
        },
        index=bar_index,
    )
    bars.loc[dev_index[3], "low"] = 19_800.0

    candidate_id = trade_setup_candidate_id("fvg_retest", "M1", 1)
    candidate_column = dict(trade_setup_candidate_feature_columns())[candidate_id]
    feature_columns = [name for _, name in trade_setup_candidate_feature_columns()]
    features = pd.DataFrame(0.0, index=bar_index, columns=feature_columns)
    features["atr_5"] = 10.0
    features["last_swing_low"] = close - 20.0
    features["last_swing_high"] = close + 40.0
    features["asian_high"] = 0.0
    features["asian_low"] = 0.0
    features["sweep_high"] = 0.0
    features["sweep_low"] = 0.0
    features["po3_manipulation_low"] = 0.0
    features["po3_manipulation_high"] = 0.0
    features["po3_manipulation_end"] = 0.0
    features["po3_distribution"] = 0.0
    features["ifvg_bull_low"] = 0.0
    features["ifvg_bull_high"] = 0.0
    features["ifvg_bear_low"] = 0.0
    features["ifvg_bear_high"] = 0.0
    features["H1_signal"] = 0.0
    features.loc[dev_index[2], candidate_column] = 1.0
    features.loc[dev_index[2], "H1_signal"] = 1.0
    features.loc[dev_index[6], candidate_column] = 1.0
    features.loc[dev_index[6], "H1_signal"] = -1.0

    bar_grid = pd.DatetimeIndex(bars.index)
    grid_utc = bar_grid.tz_convert("UTC")
    grid_ns = grid_utc.to_numpy(dtype="datetime64[ns]").view("i8")
    bar_grid_sha256 = hashlib.sha256(grid_ns.tobytes()).hexdigest()

    def make_proposal(source_id: str, grid_position: int) -> CandidateProposal:
        valid_from = bar_grid[grid_position]
        return CandidateProposal(
            candidate_id=candidate_id,
            idea_family="fvg_retest",
            source_timeframe="M1",
            direction=1,
            source_event_id=source_id,
            signal_confirmed_at=(valid_from - pd.Timedelta(minutes=1)).isoformat(),
            quote_observed_at=(valid_from - pd.Timedelta(seconds=1)).isoformat(),
            valid_from=valid_from.isoformat(),
            expires_at=(valid_from + pd.Timedelta(minutes=1)).isoformat(),
            entry_type="market",
            proposed_entry_price=20_000.0,
            permissible_stop_choices=(("synthetic_stop", 19_990.0),),
            permissible_target_choices=(("synthetic_target", 20_020.0),),
            price_increment=0.1,
            max_wait_seconds=60.0,
            selected_stop_choice=("synthetic_stop", 19_990.0),
            selected_target_choice=("synthetic_target", 20_020.0),
            current_session="ny",
        )

    proposals = [
        *(make_proposal(f"train-{row}", 2) for row in range(8)),
        make_proposal("dev-positive", 10),
        make_proposal("dev-negative", 14),
        make_proposal("report-positive", 26),
    ]
    mapping_ids: dict[str, str] = {}
    proposal_cutoffs: dict[str, str] = {}
    grid_position_by_valid_at = {
        stamp.isoformat(): position for position, stamp in enumerate(bar_grid)
    }
    for proposal in proposals:
        position = grid_position_by_valid_at[proposal.valid_from]
        cutoff_at = bar_grid[position + 1].isoformat()
        mapping_publication = publish_candidate_horizon_mapping(
            layout,
            study_id=study_id,
            run_id=run_id,
            dataset_id=dataset_id,
            protocol_sha256=protocol_sha256,
            proposal_id=proposal.proposal_id,
            anchor_at=proposal.valid_from,
            cutoff_at=cutoff_at,
            bar_grid_sha256=bar_grid_sha256,
        )
        mapping_ids[proposal.proposal_id] = str(
            mapping_publication.tables["candidate_horizon_mappings"][0]["mapping_id"]
        )
        proposal_cutoffs[proposal.proposal_id] = cutoff_at
    mapping_set_publication = publish_candidate_horizon_mapping_set(
        layout,
        study_id=study_id,
        run_id=run_id,
        dataset_id=dataset_id,
        protocol_sha256=protocol_sha256,
        bar_grid_sha256=bar_grid_sha256,
        proposal_mapping_ids=mapping_ids,
    )
    mapping_set_id = str(
        mapping_set_publication.tables["candidate_horizon_mapping_sets"][0]["mapping_set_id"]
    )
    contract_publication = publish_candidate_label_contract(
        layout,
        study_id=study_id,
        run_id=run_id,
        dataset_id=dataset_id,
        protocol_sha256=protocol_sha256,
        mapping_set_id=mapping_set_id,
        operator="gte",
        threshold=0.0,
    )
    contract_id = str(contract_publication.tables["candidate_label_contracts"][0]["contract_id"])

    config_path = tmp_path / "supervised-config.yaml"
    config_path.write_text(
        "data:\n"
        "  primary: SYNTHETIC\n"
        "  split:\n"
        '    train_start: "2025-01-06"\n'
        '    train_end: "2025-01-06"\n'
        '    test_start: "2026-02-02"\n'
        '    test_end: "2026-02-02"\n'
        "  datasets:\n"
        "    testing:\n"
        '      start_date: "2025-01-07"\n'
        "evaluation:\n"
        '  development_start: "2025-01-07"\n'
        '  development_end: "2025-01-07"\n'
        "  period_role: development_validation\n"
        "env:\n"
        "  obs_window: 1\n"
        "strategy:\n"
        "  name: baseline\n"
        "costs:\n"
        "  use_tick_execution: false\n",
        encoding="utf-8",
    )

    sample_returns = [-1.0] * 6 + [1.0, 1.0, 1.0, -1.0, 1.0]
    split_tags = ["train"] * 8 + ["dev", "dev", "report"]
    samples_by_proposal = {
        proposal.proposal_id: (split, net_r)
        for proposal, split, net_r in zip(proposals, split_tags, sample_returns, strict=True)
    }
    resolved_mapping_ids: set[str] = set()

    def build_synthetic_registered_samples(
        *,
        b_columns: tuple[str, ...],
        c_columns: tuple[str, ...],
        label_criterion: Any,
        horizon_mapping_resolver: Any,
        bar_grid: pd.DatetimeIndex,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        assert label_criterion.criterion_id == contract_id
        assert "H1_signal" not in b_columns
        assert "H1_signal" in c_columns
        assert horizon_mapping_resolver is not None
        records: list[dict[str, Any]] = []
        b_rows: list[np.ndarray[Any, Any]] = []
        c_rows: list[np.ndarray[Any, Any]] = []
        for proposal in proposals:
            mapping = horizon_mapping_resolver(proposal)
            assert mapping.mapping_id == mapping_ids[proposal.proposal_id]
            assert mapping.cutoff_at == proposal_cutoffs[proposal.proposal_id]
            resolved_mapping_ids.add(mapping.mapping_id)
            split, net_r = samples_by_proposal[proposal.proposal_id]
            outcome = CandidateConditionalOutcome(
                proposal_id=proposal.proposal_id,
                status="filled_resolved",
                evaluated_until=mapping.cutoff_at,
                order_expires_at=proposal.expires_at,
                stop_choice="synthetic_stop",
                target_choice="synthetic_target",
                fill_time=proposal.valid_from,
                fill_price=proposal.proposed_entry_price,
                exit_time=mapping.cutoff_at,
                exit_price=proposal.proposed_entry_price + net_r * 10.0,
                exit_reason="tp" if net_r > 0 else "sl",
                net_r=net_r,
                horizon_mapping_id=mapping.mapping_id,
                horizon_cutoff_at=mapping.cutoff_at,
                horizon_bar_grid_sha256=mapping.bar_grid_sha256,
            )
            label = candidate_supervised_label(proposal, outcome, label_criterion)
            assert label is not None
            records.append(
                {
                    "split_tag": split,
                    "proposal_id": proposal.proposal_id,
                    "candidate_id": candidate_id,
                    "setup_family": proposal.idea_family,
                    "source_timeframe": proposal.source_timeframe,
                    "direction": proposal.direction,
                    "source_event_id": proposal.source_event_id,
                    "decision_at": proposal.valid_from,
                    "outcome_end_at": outcome.exit_time,
                    "outcome_status": outcome.status,
                    "net_r": net_r,
                    "target": label.target,
                    "label": label,
                }
            )
            b_row = np.zeros(len(b_columns) + 4, dtype=np.float64)
            c_row = np.zeros(len(c_columns) + 4, dtype=np.float64)
            c_row[c_columns.index("H1_signal")] = -1.0 if label.target == 0 else 1.0
            meta = np.asarray([candidate_id, proposal.direction, 0.0, 0.0], dtype=np.float64)
            b_rows.append(np.concatenate((b_row[:-4], meta)))
            c_rows.append(np.concatenate((c_row[:-4], meta)))
        return {
            "records": records,
            "b_matrix": np.vstack(b_rows),
            "c_matrix": np.vstack(c_rows),
            "b_columns": b_columns,
            "c_columns": c_columns,
        }

    monkeypatch.setattr(controls, "_build_candidate_samples", build_synthetic_registered_samples)
    monkeypatch.setattr(controls, "run_pipeline", lambda _cfg: {"SYNTHETIC": {"M1": bars}})
    monkeypatch.setattr(
        controls,
        "build_tick_books",
        lambda _cfg, **_kwargs: {
            "SYNTHETIC": TickBook(
                np.asarray([], dtype=np.int64),
                np.asarray([], dtype=np.float64),
                np.asarray([], dtype=np.float64),
            )
        },
    )
    monkeypatch.setattr(
        controls,
        "attach_policy_market_context",
        lambda _bars, frame, _tickbook, **_kwargs: frame,
    )
    feature_path = tmp_path / "synthetic-features.parquet"
    feature_path.write_bytes(b"synthetic feature marker")
    monkeypatch.setattr(controls, "feature_cache_path", lambda *_args, **_kwargs: feature_path)
    # ``controls`` imports this same pandas module; patch the public binding so
    # static module re-export checks do not depend on its internal ``pd`` name.
    monkeypatch.setattr(pd, "read_parquet", lambda _path: features.copy())

    output_dir = tmp_path / "output"
    argv = [
        "--config",
        str(config_path),
        "--variant",
        "setup_m1",
        "--output-dir",
        str(output_dir),
        "--registry-root",
        str(layout.root),
        "--study-id",
        study_id,
        "--run-id",
        run_id,
        "--dataset-id",
        dataset_id,
        "--protocol-sha256",
        protocol_sha256,
        "--label-contract-id",
        contract_id,
        "--horizon-mapping-set-id",
        mapping_set_id,
        "--attempt-number",
        "2",
        "--seed",
        "7",
        "--max-samples-per-split",
        "8",
    ]
    expected_exports = _capture_registered_bundle_parity(monkeypatch)
    assert controls._main_impl(argv) == 0
    assert resolved_mapping_ids == set(mapping_ids.values())

    manifest = json.loads((output_dir / "calibration_manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset_id"] == dataset_id
    assert manifest["label_contract_id"] == contract_id
    assert manifest["horizon_mapping_set_id"] == mapping_set_id
    assert set(manifest["arms"]) == {"b_logistic", "b_gbdt", "c_logistic", "c_gbdt"}
    assert set(expected_exports) == set(manifest["arms"])
    model_refs: dict[str, str] = {}
    for arm_id in manifest["arms"]:
        bundle_path = output_dir / "model_artifacts" / f"{arm_id}.inference.json"
        model_sha = file_sha256(bundle_path)
        model_refs[arm_id] = model_sha
        bundle = json.loads(bundle_path.read_bytes())["payload"]
        assert bundle["dataset_id"] == dataset_id
        assert bundle["dataset_sha256"] == manifest["dataset_sha256"]
        assert bundle["config_sha256"] == manifest["resolved_config_sha256"]
        assert blobs.verified_path(model_sha).read_bytes() == bundle_path.read_bytes()
        loaded_model: LightGBMBinaryClassifier | WeightedLogisticRegression
        if arm_id.endswith("_gbdt"):
            loaded_model, loaded_calibrator, loaded_threshold = load_lightgbm_inference_bundle(
                bundle_path.read_bytes(),
                feature_names=tuple(bundle["feature_names"]),
                dataset_id=dataset_id,
                dataset_sha256=manifest["dataset_sha256"],
                config_sha256=manifest["resolved_config_sha256"],
            )
        else:
            loaded_model, loaded_calibrator, loaded_threshold = load_logistic_inference_bundle(
                bundle_path.read_bytes(),
                feature_names=tuple(bundle["feature_names"]),
                dataset_id=dataset_id,
                dataset_sha256=manifest["dataset_sha256"],
                config_sha256=manifest["resolved_config_sha256"],
            )
        probe, probabilities, calibrated, expected_threshold = expected_exports[arm_id]
        np.testing.assert_allclose(
            loaded_model.predict_proba(probe), probabilities, rtol=0.0, atol=1e-12
        )
        np.testing.assert_allclose(
            loaded_calibrator.transform(probabilities), calibrated, rtol=0.0, atol=1e-12
        )
        assert loaded_threshold == expected_threshold == manifest["arms"][arm_id]["threshold"]
        assert (
            manifest["arms"][arm_id]["threshold_info"]["selection_rule"]
            == "dev_weighted_mean_r_sqrt_coverage"
        )

    metrics = pd.read_csv(output_dir / "classifier_metrics.csv")
    assert set(metrics["split"]) == {"development_validation", "exposed_report_only"}
    for arm_id, arm_metrics in metrics.groupby("arm_id"):
        assert arm_metrics["threshold"].nunique() == 1
        assert arm_metrics["threshold"].iloc[0] == manifest["arms"][arm_id]["threshold"]

    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        registered_context = con.execute(
            "SELECT study_id, run_id, dataset_id, protocol_sha256, mapping_set_id, contract_id "
            "FROM candidate_label_registrations WHERE contract_id = ?",
            [contract_id],
        ).fetchone()
        evaluations = con.execute(
            "SELECT e.metric_window, e.status, e.is_no_trade, e.is_negative, "
            "e.model_artifact_sha256, a.run_id, a.attempt_number "
            "FROM evaluations e JOIN artifact_refs ar ON ar.sha256 = e.model_artifact_sha256 "
            "JOIN run_attempts a ON a.attempt_id = e.attempt_id "
            "JOIN comparison_memberships m ON m.run_id = a.run_id "
            "WHERE m.study_id = ? AND a.run_id = ? AND a.attempt_number = 2 "
            "ORDER BY e.metric_window",
            [study_id, run_id],
        ).fetchall()
    finally:
        con.close()

    assert registered_context == (
        study_id,
        run_id,
        dataset_id,
        protocol_sha256,
        mapping_set_id,
        contract_id,
    )
    assert len(evaluations) == 4
    assert {row[0] for row in evaluations} == {
        f"development_validation/{arm_id}"
        for arm_id in ("b_logistic", "b_gbdt", "c_logistic", "c_gbdt")
    }
    assert all(row[5:] == (run_id, 2) for row in evaluations)
    assert all(row[4] == model_refs[row[0].rsplit("/", 1)[-1]] for row in evaluations)
    assert any(row[1] == "no_trade" and row[2] is True for row in evaluations)
    assert any(row[3] is True for row in evaluations)
    assert not list((output_dir / "account_paths" / "exposed_report_only").glob("*/episode_ledger"))
