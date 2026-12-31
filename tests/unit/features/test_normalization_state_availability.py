"""Cached normalization stages must be available within the training mask."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from features.pipeline.feature_matrix_builder import _normalization_state_respects_training_mask


@pytest.fixture
def train_mask() -> pd.Series:
    index = pd.date_range("2026-01-05", periods=4, freq="h", tz="UTC")
    return pd.Series([True, True, False, False], index=index)


@pytest.mark.parametrize(
    ("state", "valid"),
    [
        ({"stages": {"matrix": {"as_of": "2026-01-05T01:00:00Z"}}}, True),
        ({"stages": {"matrix": {"as_of": "2026-01-05T03:00:00+02:00"}}}, True),
        ({"stages": {"matrix": {"as_of": "2026-01-05T02:00:00Z"}}}, False),
        ({"stages": {"matrix": {"as_of": "2026-01-05T01:00:00"}}}, False),
        ({"stages": {"matrix": {"as_of": "invalid"}}}, False),
        ({"stages": {"matrix": {"as_of": None}}}, False),
        ({"stages": {"matrix": None}}, False),
        ({"stages": []}, False),
        ({"stages": {}}, False),
        ({}, False),
    ],
)
def test_cached_stage_availability_is_bounded_by_last_training_row(
    train_mask: pd.Series, state: dict[str, Any], valid: bool
) -> None:
    assert _normalization_state_respects_training_mask(state, train_mask) is valid


def test_cached_fit_requires_a_nonempty_training_mask(train_mask: pd.Series) -> None:
    state = {"stages": {"matrix": {"as_of": "2026-01-05T01:00:00Z"}}}
    assert not _normalization_state_respects_training_mask(state, None)
    assert not _normalization_state_respects_training_mask(state, train_mask & False)


def test_cached_matrix_fit_rejects_mismatched_run_contract() -> None:
    from features.pipeline.feature_matrix_builder import (
        _normalization_configuration_sha256,
        build_features,
    )

    bars = pd.DataFrame(
        {"open": [1.0], "high": [2.0], "low": [0.5], "close": [1.5]},
        index=pd.date_range("2026-01-05", periods=1, tz="UTC"),
    )
    mode = "legacy_masked_window"
    valid: dict[str, Any] = {
        "schema": "feature-normalization-v1",
        "configuration_sha256": _normalization_configuration_sha256(
            None, mode=mode, window=252, asset_class="non_futures"
        ),
        "mode": mode,
        "window": 252,
        "stages": {},
    }
    for changes, message in (
        ({"schema": "wrong"}, "unsupported"),
        ({"configuration_sha256": "wrong"}, "configuration"),
        ({"mode": "wrong"}, "mode differs"),
        ({"window": 10}, "window differs"),
        ({"stages": []}, "stage fits"),
        ({"stages": {"matrix": None}}, "malformed"),
        ({"stages": {"matrix": {"mode": mode, "window": 10}}}, "run fit contract"),
    ):
        with pytest.raises(ValueError, match=message):
            build_features(bars, fitted_normalization_state={**valid, **changes})


def test_feature_build_rejects_missing_required_inputs(tmp_path: Any) -> None:
    from features.pipeline.feature_matrix_builder import build_features

    bars = pd.DataFrame(
        {"open": [1.0], "high": [2.0], "low": [0.5], "close": [1.5]},
        index=pd.date_range("2026-01-05", periods=1, tz="UTC"),
    )
    with pytest.raises(ValueError, match="valid futures_identity"):
        build_features(bars, asset_class="futures")
    with pytest.raises(ValueError, match="cannot be forced"):
        build_features(bars, cache_required=True, force=True)
    with pytest.raises(FileNotFoundError, match="required feature cache"):
        build_features(bars, cache_required=True, cache_path=tmp_path / "missing.parquet")
    with pytest.raises(ValueError, match="training mask"):
        build_features(bars, fit_state_path=tmp_path / "fit.json")
    with pytest.raises(ValueError, match="mutually exclusive"):
        build_features(bars, fit_state_path=tmp_path / "fit.json", fitted_normalization_state={})


def test_expression_configuration_requires_a_list_of_mappings() -> None:
    from omegaconf import OmegaConf

    from features.pipeline.feature_matrix_builder import _expression_config_list

    assert _expression_config_list(OmegaConf.create([{"name": "signal"}])) == [{"name": "signal"}]
    with pytest.raises(ValueError, match="list of mappings"):
        _expression_config_list(OmegaConf.create({"name": "signal"}))
    with pytest.raises(ValueError, match="list of mappings"):
        _expression_config_list(OmegaConf.create(["signal"]))


def test_feature_build_rejects_invalid_asset_class() -> None:
    from typing import cast

    from features.contracts import FeatureAssetClass
    from features.pipeline.feature_matrix_builder import build_features

    bars = pd.DataFrame(index=pd.date_range("2026-01-05", periods=1, tz="UTC"))
    with pytest.raises(ValueError, match="asset_class must be"):
        build_features(bars, asset_class=cast(FeatureAssetClass, "invalid"))
