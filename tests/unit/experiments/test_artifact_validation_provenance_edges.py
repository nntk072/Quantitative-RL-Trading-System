"""Admission rejects incomplete or mismatched experiment attempt evidence."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.runs.artifact_validation import verify_run_artifacts


@pytest.mark.parametrize("contents", [None, "{"])
def test_artifact_admission_rejects_missing_or_invalid_provenance(
    tmp_path: Path, contents: str | None
) -> None:
    run = tmp_path / "attempt"
    run.mkdir()
    if contents is not None:
        (run / "attempt_provenance.json").write_text(contents, encoding="utf-8")

    admitted, reason = verify_run_artifacts(
        run,
        "variant__seed7",
        100,
        expected_fingerprint="a" * 64,
        expected_attempt=1,
    )

    assert admitted is False
    assert reason == "missing or invalid attempt_provenance.json"


def test_artifact_admission_rejects_provenance_identity_that_omits_the_requested_run(
    tmp_path: Path,
) -> None:
    identity = {"steps": 100, "jobs": ["other__seed7"]}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    (tmp_path / "attempt_provenance.json").write_text(
        json.dumps(
            {
                "run_key": "variant__seed7",
                "variant": "variant",
                "seed": 7,
                "requested_timesteps": 100,
                "attempt": 1,
                "experiment_run_fingerprint": fingerprint,
                "identity": identity,
            }
        ),
        encoding="utf-8",
    )

    admitted, reason = verify_run_artifacts(
        tmp_path,
        "variant__seed7",
        100,
        expected_fingerprint=fingerprint,
        expected_attempt=1,
    )

    assert admitted is False
    assert reason == "attempt provenance identity does not include the requested run"


def test_artifact_admission_skips_corrupt_logs_and_reports_missing_training_record(
    tmp_path: Path,
) -> None:
    run = tmp_path / "attempt"
    run.mkdir()
    identity = {"steps": 100, "jobs": ["variant__seed7"]}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    (run / "attempt_provenance.json").write_text(
        json.dumps(
            {
                "run_key": "variant__seed7",
                "variant": "variant",
                "seed": 7,
                "requested_timesteps": 100,
                "attempt": 1,
                "experiment_run_fingerprint": fingerprint,
                "identity": identity,
            }
        ),
        encoding="utf-8",
    )
    (run / "training_log.json").write_text("not json", encoding="utf-8")

    admitted, reason = verify_run_artifacts(
        run,
        "variant__seed7",
        100,
        expected_fingerprint=fingerprint,
        expected_attempt=1,
    )

    assert admitted is False
    assert reason == "missing valid training record/checkpoint at requested 100 steps"


def _completed_attempt(root: Path) -> tuple[str, str, Path, Path]:
    key = "variant__seed7"
    identity = {"steps": 100, "jobs": [key]}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    (root / "attempt_provenance.json").write_text(
        json.dumps(
            {
                "run_key": key,
                "variant": "variant",
                "seed": 7,
                "requested_timesteps": 100,
                "attempt": 1,
                "experiment_run_fingerprint": fingerprint,
                "identity": identity,
            }
        ),
        encoding="utf-8",
    )
    run = root / "seed"
    (run / "model").mkdir(parents=True)
    config = run / "config.yaml"
    config.write_text("env: {}\n", encoding="utf-8")
    config_hash = hashlib.sha256(config.read_bytes()).hexdigest()
    cache = root / "features.parquet"
    cache.write_bytes(b"synthetic features")
    Path(str(cache) + ".hash").write_text("a" * 16, encoding="utf-8")
    model = run / "model" / "ppo_final.zip"
    with zipfile.ZipFile(model, "w") as archive:
        archive.writestr("data", "synthetic checkpoint")
    checkpoint_hash = hashlib.sha256(model.read_bytes()).hexdigest()
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "feature_cache": {
                    "identity": "features",
                    "sha256": "a" * 16,
                    "path": str(cache),
                    "file_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
                },
                "checkpoint": {"sha256": checkpoint_hash},
                "config": {"sha256": config_hash},
            }
        ),
        encoding="utf-8",
    )
    (root / "resolved_config.json").write_text(
        json.dumps({"variant": "variant", "seed": 7, "steps": 100}), encoding="utf-8"
    )
    columns = ["close"]
    payload = {
        "seed": 7,
        "test_sharpe": 1.0,
        "test_max_dd": 0.1,
        "test_trades": 2,
        "test_return": 0.2,
        "test_survived_full_year": True,
        "train_equity_ok": True,
        "feature_cache_hash": "a" * 16,
        "feature_cache_name": "features",
        "run_manifests": ["manifest.json"],
        "feature_columns": columns,
        "feature_schema_sha256": hashlib.sha256(
            json.dumps(columns, separators=(",", ":")).encode()
        ).hexdigest(),
        "effective_config_sha256": config_hash,
        "action_space_width": 2,
        "observation_space_shapes": {"market": [3]},
        "env_flags": {},
        "timesteps": 100,
        "timesteps_completed": 100,
        "algo": "ppo",
    }
    (run / "training_log.json").write_text(json.dumps(payload), encoding="utf-8")
    return key, fingerprint, run, cache


@pytest.mark.parametrize(
    "damage",
    [
        "none",
        "cache_sidecar",
        "checkpoint",
        "schema",
        "timesteps",
        "shape",
        "config",
        "risk",
        "manifest",
        "environment",
    ],
)
def test_artifact_admission_verifies_completed_checkpoint_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    from stable_baselines3 import PPO

    import experiments.runs.artifact_validation as validation

    key, fingerprint, run, cache = _completed_attempt(tmp_path)
    if damage == "cache_sidecar":
        Path(str(cache) + ".hash").write_text("b" * 16, encoding="utf-8")
    elif damage == "checkpoint":
        (run / "model" / "ppo_final.zip").write_bytes(b"corrupt")
    elif damage == "schema":
        log = run / "training_log.json"
        payload = json.loads(log.read_text(encoding="utf-8"))
        payload["feature_schema_sha256"] = "b" * 64
        log.write_text(json.dumps(payload), encoding="utf-8")
    elif damage == "manifest":
        (run / "manifest.json").write_text("[]", encoding="utf-8")
    elif damage in {"timesteps", "shape", "config", "risk", "environment"}:
        log = run / "training_log.json"
        payload = json.loads(log.read_text(encoding="utf-8"))
        if damage == "timesteps":
            payload["timesteps_completed"] = 99
        elif damage == "shape":
            payload["observation_space_shapes"] = {"market": [4]}
        elif damage == "config":
            payload["effective_config_sha256"] = "b" * 64
        elif damage == "environment":
            payload["env_flags"] = {"unrecorded_flag": True}
        else:
            payload["train_equity_ok"] = False
        log.write_text(json.dumps(payload), encoding="utf-8")
    model = SimpleNamespace(
        num_timesteps=100,
        action_space=object(),
        observation_space=SimpleNamespace(spaces={"market": SimpleNamespace(shape=(3,))}),
    )
    monkeypatch.setattr(PPO, "load", lambda *_args, **_kwargs: model)
    monkeypatch.setattr(validation, "action_space_matches_width", lambda _space, width: width == 2)

    admitted, reason = verify_run_artifacts(
        tmp_path, key, 100, expected_fingerprint=fingerprint, expected_attempt=1
    )

    assert admitted is (damage == "none")
    expected_reason = (
        ""
        if admitted
        else "training risk-survival gate failed"
        if damage == "risk"
        else "missing valid training record/checkpoint at requested 100 steps"
    )
    assert reason == expected_reason


def test_artifact_admission_rejects_modified_identity_even_when_fingerprint_is_unchanged(
    tmp_path: Path,
) -> None:
    key, fingerprint, _run, _cache = _completed_attempt(tmp_path)
    provenance_path = tmp_path / "attempt_provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["identity"]["extra"] = "modified"
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")

    assert verify_run_artifacts(
        tmp_path, key, 100, expected_fingerprint=fingerprint, expected_attempt=1
    ) == (False, "attempt provenance identity does not match the experiment run fingerprint")
