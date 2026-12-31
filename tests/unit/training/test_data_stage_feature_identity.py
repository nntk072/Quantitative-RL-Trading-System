"""Futures training binds data-stage inputs to a verified manifest."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pandas as pd
import pytest
from omegaconf import OmegaConf

from market_data.futures.rollover import FuturesFeatureIdentity
from training.cli_arguments import build_train_parser
from training.runner.data_stage import _prepare_training_data


def _futures_stage(
    *,
    dataset_path: str | None = None,
    master_path: str | None = None,
    expected_sha: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        args=SimpleNamespace(
            futures_dataset_path=None,
            expected_data_manifest_sha256=expected_sha,
            force=False,
        ),
        cfg=OmegaConf.create(
            {
                "data": {
                    "asset_class": "futures",
                    "futures_dataset_path": dataset_path,
                    "futures_instrument_master_path": master_path,
                    "primary": "ES",
                    "secondary": "NQ",
                    "timeframes": ["M1"],
                    "split": {
                        "train_end": "2025-12-31",
                        "test_start": "2026-01-01",
                        "test_end": "2026-10-16",
                    },
                },
                "evaluation": {"period_role": "final_report_only"},
                "session": {"tz": "UTC"},
            }
        ),
    )


def test_futures_data_stage_requires_pinned_manifest_before_legacy_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from training.runner import data_stage

    stage = _futures_stage()
    loader_calls: list[bool] = []

    def forbidden_load(*_args: Any, **_kwargs: Any) -> Any:
        loader_calls.append(True)
        raise AssertionError("legacy CSV loading must not start for futures")

    monkeypatch.setattr(data_stage, "run_pipeline", forbidden_load)
    monkeypatch.setattr(data_stage, "resolve_randomized_fill_latency_ms", lambda _cfg: 0.0)
    monkeypatch.setattr(data_stage, "resolve_tick_execution_required", lambda _cfg: False)

    with pytest.raises(ValueError, match="dataset path, instrument master path"):
        _prepare_training_data(cast(Any, stage))
    assert loader_calls == []


def test_futures_cli_accepts_dataset_override_and_expected_manifest_sha() -> None:
    args = build_train_parser().parse_args(
        [
            "--futures-dataset-path",
            "/data/futures/immutable",
            "--expected-data-manifest-sha256",
            "a" * 64,
        ]
    )

    assert args.futures_dataset_path == "/data/futures/immutable"
    assert args.expected_data_manifest_sha256 == "a" * 64


def test_futures_data_stage_passes_configured_manifest_to_verified_loader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from training.runner import data_stage

    dataset_path = tmp_path / "dataset"
    master_path = tmp_path / "instrument-master.yaml"
    expected_sha = "b" * 64
    stage = _futures_stage(
        dataset_path=str(dataset_path), master_path=str(master_path), expected_sha=expected_sha
    )
    loaded_master = object()
    calls: list[tuple[Path, object, str]] = []

    class StopAfterResolverCall(Exception):
        pass

    def load_master(path: Path) -> object:
        assert path == master_path
        return loaded_master

    def stop_after_loader(
        path: Path,
        *,
        instrument_master: object,
        expected_manifest_sha256: str,
    ) -> object:
        calls.append((path, instrument_master, expected_manifest_sha256))
        raise StopAfterResolverCall

    def forbidden_legacy_load(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("futures data must come from the verified manifest")

    monkeypatch.setattr(data_stage, "load_instrument_master", load_master)
    monkeypatch.setattr(data_stage, "load_verified_futures_minute_bars", stop_after_loader)
    monkeypatch.setattr(data_stage, "run_pipeline", forbidden_legacy_load)
    monkeypatch.setattr(data_stage, "resolve_randomized_fill_latency_ms", lambda _cfg: 0.0)
    monkeypatch.setattr(data_stage, "resolve_tick_execution_required", lambda _cfg: False)

    with pytest.raises(StopAfterResolverCall):
        _prepare_training_data(cast(Any, stage))

    assert calls == [(dataset_path, loaded_master, expected_sha)]


def test_futures_data_stage_forwards_verified_availability_to_feature_inputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from training.runner import data_stage

    expected_sha = "d" * 64
    stage = _futures_stage(
        dataset_path=str(tmp_path / "dataset"),
        master_path=str(tmp_path / "instrument-master.yaml"),
        expected_sha=expected_sha,
    )
    stage.cfg.data.timeframes = ["M1", "H1"]
    stage.cfg.data.derived_timeframes = {"ES": ["H1"]}
    stage.cfg.data.cache_dir = str(tmp_path / "feature-cache")
    stage.cfg.data.feature_cache_mode = "memory_only"

    index = pd.date_range("2025-01-02T09:30:00Z", periods=60, freq="min")
    bars = pd.DataFrame(
        {"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.25, "volume": 1},
        index=index,
    )
    available_at = pd.Series(index + pd.Timedelta(minutes=1), index=index, name="available_at")
    identity = FuturesFeatureIdentity("a" * 64, "b" * 64, "fixture-v1", "c" * 64, "d" * 64)
    verified = SimpleNamespace(
        manifest_sha256=expected_sha,
        dataset=SimpleNamespace(futures_feature_identity=identity),
        roll_opportunity_witnesses=(),
        bars=bars,
        available_at=available_at,
    )
    captured: dict[str, Any] = {}

    class StopAfterFeatureBuild(Exception):
        pass

    monkeypatch.setattr(data_stage, "load_instrument_master", lambda _path: object())
    monkeypatch.setattr(
        data_stage, "load_verified_futures_minute_bars", lambda *_args, **_kwargs: verified
    )
    monkeypatch.setattr(data_stage, "resolve_randomized_fill_latency_ms", lambda _cfg: 0.0)
    monkeypatch.setattr(data_stage, "resolve_tick_execution_required", lambda _cfg: False)

    def capture_cache_hash(*_args: Any, **kwargs: Any) -> str:
        captured["hash_available_at"] = kwargs.get("timeframe_available_at")
        captured["hash_source_complete"] = kwargs.get("timeframe_source_complete")
        return "f" * 64

    def capture_cache_path(*_args: Any, **kwargs: Any) -> Path:
        captured["path_available_at"] = kwargs.get("timeframe_available_at")
        captured["path_source_complete"] = kwargs.get("timeframe_source_complete")
        return tmp_path / "feature-cache"

    def stop_after_build(_primary: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        captured["builder_available_at"] = kwargs.get("timeframe_available_at")
        captured["builder_source_complete"] = kwargs.get("timeframe_source_complete")
        raise StopAfterFeatureBuild

    monkeypatch.setattr(data_stage, "feature_cache_content_hash", capture_cache_hash)
    monkeypatch.setattr(data_stage, "feature_cache_path", capture_cache_path)
    monkeypatch.setattr(data_stage, "build_features", stop_after_build)

    with pytest.raises(StopAfterFeatureBuild):
        _prepare_training_data(cast(Any, stage))

    assert captured["hash_source_complete"] is None
    assert captured["path_source_complete"] is None
    assert captured["builder_source_complete"] is None
    for key in ("hash_available_at", "path_available_at", "builder_available_at"):
        timeframe_inputs = captured[key]
        assert set(timeframe_inputs) == {"H1"}
        pd.testing.assert_series_equal(timeframe_inputs["H1"], available_at)


def test_futures_tick_execution_requirement_fails_before_legacy_tick_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from training.runner import data_stage

    stage = _futures_stage(
        dataset_path=str(tmp_path / "dataset"),
        master_path=str(tmp_path / "instrument-master.yaml"),
        expected_sha="c" * 64,
    )
    loader_calls: list[bool] = []

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        loader_calls.append(True)
        raise AssertionError("legacy data loading must not start")

    monkeypatch.setattr(data_stage, "resolve_randomized_fill_latency_ms", lambda _cfg: 0.0)
    monkeypatch.setattr(data_stage, "resolve_tick_execution_required", lambda _cfg: True)
    monkeypatch.setattr(data_stage, "load_verified_futures_minute_bars", forbidden)
    monkeypatch.setattr(data_stage, "build_tick_books", forbidden)

    with pytest.raises(ValueError, match="immutable tick dataset"):
        _prepare_training_data(cast(Any, stage))
    assert loader_calls == []


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("manifest", "differs from the expected manifest"),
        ("identity", "invalid feature identity"),
        ("witness_missing", "lacks complete roll-opportunity evidence"),
        ("witness_incomplete", "lacks complete roll-opportunity evidence"),
        ("index", "M1 bars require a DatetimeIndex"),
        ("native", "not declared as derived"),
        ("resample", "cannot be causally derived"),
        ("availability", "lacks source availability values"),
    ],
)
def test_futures_data_stage_rejects_unverified_inputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str, message: str
) -> None:
    from training.runner import data_stage

    expected_sha = "d" * 64
    stage = _futures_stage(
        dataset_path=str(tmp_path / "dataset"),
        master_path=str(tmp_path / "master.yaml"),
        expected_sha=expected_sha,
    )
    stage.cfg.data.cache_dir = str(tmp_path / "cache")
    stage.cfg.data.timeframes = ["M1", "H1"] if case in {"native", "resample"} else ["M1"]
    stage.cfg.data.require_native_timeframes = case == "native"
    index = pd.date_range("2025-01-02T09:30:00Z", periods=2, freq="min")
    bars = pd.DataFrame({"close": [100.0, 101.0]}, index=index)
    identity = FuturesFeatureIdentity("a" * 64, "b" * 64, "fixture-v1", "c" * 64, "d" * 64)
    verified = SimpleNamespace(
        manifest_sha256="e" * 64 if case == "manifest" else expected_sha,
        dataset=SimpleNamespace(futures_feature_identity=None if case == "identity" else identity),
        roll_opportunity_witnesses=(
            None
            if case == "witness_missing"
            else (SimpleNamespace(status="incomplete"),)
            if case == "witness_incomplete"
            else ()
        ),
        bars=bars.reset_index(drop=True) if case == "index" else bars,
        available_at=None
        if case == "availability"
        else pd.Series(index + pd.Timedelta(minutes=1), index=index),
    )

    def invalid_resample(*_args: Any, **_kwargs: Any) -> Any:
        raise KeyError("unsupported timeframe")

    monkeypatch.setattr(data_stage, "load_instrument_master", lambda _path: object())
    monkeypatch.setattr(
        data_stage, "load_verified_futures_minute_bars", lambda *_args, **_kwargs: verified
    )
    monkeypatch.setattr(data_stage, "resolve_randomized_fill_latency_ms", lambda _cfg: 0.0)
    monkeypatch.setattr(data_stage, "resolve_tick_execution_required", lambda _cfg: False)
    monkeypatch.setattr(
        data_stage, "evaluation_input_end", lambda _cfg: "2025-01-02" if case == "index" else None
    )
    monkeypatch.setattr(data_stage, "resample", invalid_resample)

    error = TypeError if case == "index" else ValueError
    with pytest.raises(error, match=message):
        _prepare_training_data(cast(Any, stage))
