"""Approval provenance checks for promoted expression features."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from omegaconf import DictConfig, OmegaConf

from artifacts.invariants import InvariantViolationError
from evaluation.promoted_feature_admission import _approved_source, verify_promoted_bindings


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _approved_fixture(
    root: Path, monkeypatch: pytest.MonkeyPatch, timeframe: str
) -> tuple[DictConfig, dict[str, Any], Path]:
    import configuration
    from market_data.transforms import live_bar_calendar

    cfg = OmegaConf.create(
        {
            "data": {"symbol": "US100"},
            "session": {"tz": "America/Chicago"},
            "evaluation": {"folds": 2},
            "features": {"expressions": [], "normalize": True},
            "strategy": {"name": "sample"},
            "costs": {"point_size": 0.25},
        }
    )
    config_path = root / "config" / "study.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("study: sample\n")
    config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
    evidence = {
        "schema": "studio-feature-evidence-v2",
        "causal_passed": True,
        "fit": {"scope": "train_only"},
        "column": "studio_signal" if timeframe == "M1" else f"{timeframe}_studio_signal",
        "study_id": "study-1",
        "revision": 1,
        "source_commit": "a" * 40,
        "config_sha256": config_hash,
        "expression_sha256": "b" * 64,
        "timeframe": timeframe,
        "resolved_config_sha256": _digest(OmegaConf.to_container(cfg, resolve=True)),
        "live_source": None,
    }
    evidence_hash = _digest(evidence)
    binding = {
        "name": "studio_signal",
        "study_id": "study-1",
        "evidence_sha256": evidence_hash,
        "expression_sha256": "b" * 64,
        "timeframe": timeframe,
    }
    study = {
        "study_id": "study-1",
        "name": "signal",
        "revision": 1,
        "source_commit": "a" * 40,
        "config_path": "config/study.yaml",
        "config_sha256": config_hash,
        "expression_sha256": "b" * 64,
        "timeframe": timeframe,
    }
    registry_path = root / "logs/studio/admissions.json"
    registry_path.parent.mkdir(parents=True)
    registry_path.write_text(
        json.dumps(
            {
                "schema_version": "studio-admissions-v1",
                "feature_studies": [study],
                "feature_promotions": [
                    {
                        "study_id": "study-1",
                        "name": "signal",
                        "evidence_sha256": evidence_hash,
                    }
                ],
            }
        )
    )
    evidence_path = root / "logs/studio/feature-evidence" / f"{evidence_hash}.json"
    evidence_path.parent.mkdir()
    evidence_path.write_text(json.dumps({**evidence, "evidence_sha256": evidence_hash}))
    monkeypatch.setattr(configuration, "load_config", lambda **_: cfg)
    monkeypatch.setattr(live_bar_calendar, "live_source_contract", lambda *_args, **_kwargs: None)
    return cfg, binding, evidence_path


@pytest.mark.parametrize("timeframe", ["M1", "H1"])
def test_approved_feature_checks_registered_evidence_and_resolved_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timeframe: str
) -> None:
    cfg, binding, _ = _approved_fixture(tmp_path, monkeypatch, timeframe)
    assert _approved_source(tmp_path, cfg, binding) is None
    changed = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    changed.data.symbol = "ES"
    with pytest.raises(InvariantViolationError, match="research data differs"):
        _approved_source(tmp_path, changed, binding)


def test_approved_feature_refuses_modified_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, binding, evidence_path = _approved_fixture(tmp_path, monkeypatch, "M1")
    evidence = json.loads(evidence_path.read_text())
    evidence["causal_passed"] = False
    evidence_path.write_text(json.dumps(evidence))
    with pytest.raises(InvariantViolationError, match="evidence identity differs"):
        _approved_source(tmp_path, cfg, binding)


def test_unbound_features_need_no_manifest() -> None:
    cfg = OmegaConf.create({"features": {"expressions": []}})
    verify_promoted_bindings(Path("."), cfg, manifest_path=None, manifest_sha256=None)


def test_promoted_fit_matches_approved_training_state_and_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evaluation import promoted_feature_admission as admission
    from features.expressions import _expression_sha256
    from features.promoted import feature_fit_identity

    cfg, binding, evidence_path = _approved_fixture(tmp_path, monkeypatch, "M1")
    binding["expression"] = "close"
    binding["expression_sha256"] = _expression_sha256("close")
    cfg.features.expressions = [binding]
    schedule = tmp_path / "schedule.csv"
    schedule.write_text("date,open\n2026-01-05,09:30\n")
    cfg.data.session_schedule_file = "schedule.csv"
    cfg.data.timestamp_clock = "native"
    cfg.data.tz = "America/Chicago"
    cfg.data.bar_timestamp_convention = "open"
    state: dict[str, Any] = {
        "stages": {
            "matrix": {
                "schema": "matrix-v1",
                "mode": "train",
                "window": [0, 10],
                "as_of": "2026-01-05",
                "mean": {"studio_signal": 2.0},
                "scale": {"studio_signal": 0.5},
            }
        },
        "promoted_live_source": None,
    }
    state["state_sha256"] = _digest(state)
    evidence = {
        "fit": feature_fit_identity(state, "studio_signal"),
        "clock": {
            "schedule_sha256": hashlib.sha256(schedule.read_bytes()).hexdigest(),
            "timestamp_clock": "native",
            "timezone": "America/Chicago",
            "convention": "open",
        },
    }
    evidence_path.write_text(json.dumps(evidence))
    monkeypatch.setattr(admission, "_approved_source", lambda *_args: None)

    admission.verify_promoted_fit(tmp_path, cfg, state)

    evidence["clock"]["timezone"] = "UTC"
    evidence_path.write_text(json.dumps(evidence))
    with pytest.raises(InvariantViolationError, match="source clock or schedule differs"):
        admission.verify_promoted_fit(tmp_path, cfg, state)

    evidence["clock"]["timezone"] = "America/Chicago"
    evidence["fit"]["mean"] = 99
    evidence_path.write_text(json.dumps(evidence))
    with pytest.raises(InvariantViolationError, match="feature fit differs"):
        admission.verify_promoted_fit(tmp_path, cfg, state)


def test_promoted_bindings_verify_manifest_and_ingested_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pandas as pd

    from evaluation.reporting import run_manifest
    from features.expressions import _expression_sha256
    from features.promoted import bar_window_identity
    from market_data.loading import verified_sources

    cfg, binding, evidence_path = _approved_fixture(tmp_path, monkeypatch, "M1")
    bars = pd.DataFrame(
        {
            "open": [1.0, 2.0],
            "high": [2.0, 3.0],
            "low": [0.5, 1.5],
            "close": [1.5, 2.5],
            "volume": [10.0, 20.0],
        },
        index=pd.date_range("2026-01-05", periods=2, freq="min", tz="UTC"),
    )
    manifest = {"schema": "market-inputs-v1", "files": {"data/bars.csv": "c" * 64}}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    import configuration

    cfg.data.tz = "UTC"
    research_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    monkeypatch.setattr(configuration, "load_config", lambda **_: research_cfg)
    evidence = json.loads(evidence_path.read_text())
    evidence.pop("evidence_sha256")
    evidence["resolved_config_sha256"] = _digest(OmegaConf.to_container(research_cfg, resolve=True))
    evidence.update(
        data_manifest_sha256=manifest_hash,
        source_files=manifest["files"],
        fit={"scope": "train_only", "sha256": "d" * 64},
        ic={"horizon": 5},
        development=["2026-01-01", "2026-01-05"],
        rows={"M1": bar_window_identity(bars)},
    )
    expression_hash = _expression_sha256("close")
    evidence["expression_sha256"] = expression_hash
    evidence_hash = _digest(evidence)
    evidence_path.unlink()
    evidence_path = evidence_path.with_name(evidence_hash + ".json")
    evidence_path.write_text(json.dumps({**evidence, "evidence_sha256": evidence_hash}))
    registry_path = tmp_path / "logs/studio/admissions.json"
    registry = json.loads(registry_path.read_text())
    registry["feature_studies"][0]["expression_sha256"] = expression_hash
    registry["feature_promotions"][0]["evidence_sha256"] = evidence_hash
    registry_path.write_text(json.dumps(registry))
    binding.update(
        expression="close", expression_sha256=expression_hash, evidence_sha256=evidence_hash
    )
    cfg.features.expressions = [binding]
    cfg.data.tz = "UTC"
    monkeypatch.setattr(
        run_manifest,
        "source_state",
        lambda _: {"available": True, "dirty_files": [], "head": "a" * 40},
    )
    verified: list[tuple[Path, str]] = []
    monkeypatch.setattr(
        verified_sources,
        "verify_configured_sources",
        lambda _cfg, _root, path, digest: verified.append((path, digest)),
    )

    verify_promoted_bindings(
        tmp_path,
        cfg,
        manifest_path="manifest.json",
        manifest_sha256=manifest_hash,
        bars={"M1": bars},
    )
    assert verified == [(Path("manifest.json"), manifest_hash)]

    changed = bars.copy()
    changed.at[changed.index[0], "close"] = 9.0
    with pytest.raises(InvariantViolationError, match="ingested feature source values differ"):
        verify_promoted_bindings(
            tmp_path,
            cfg,
            manifest_path="manifest.json",
            manifest_sha256=manifest_hash,
            bars={"M1": changed},
        )
