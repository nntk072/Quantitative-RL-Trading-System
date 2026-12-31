"""Causal expression evaluation and promoted feature identity contracts."""

from __future__ import annotations

import hashlib
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from artifacts.invariants import InvariantViolationError
from features.expressions import compute_expression_series, expression_warmup
from features.promoted import (
    bar_history_identity,
    bar_window_identity,
    expression_bindings,
    expression_frame,
    feature_fit_identity,
)


@pytest.fixture
def bars() -> pd.DataFrame:
    index = pd.date_range("2026-01-05", periods=40, freq="min", tz="UTC")
    close = np.arange(40, dtype=float) + 100
    return pd.DataFrame(
        {
            "open": close - 0.5,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "tickvol": close,
        },
        index=index,
    )


def _binding(expression: str) -> dict[str, Any]:
    return {
        "name": "studio_signal",
        "expression": expression,
        "timeframe": "M1",
        "study_id": "study",
        "evidence_sha256": "a" * 64,
        "expression_sha256": hashlib.sha256(expression.strip().encode()).hexdigest(),
    }


@pytest.mark.parametrize(
    ("expression", "warmup"),
    [
        ("sma(ema(close, 3), 4)", 5),
        ("diff(close, 2)", 2),
        ("atr(4)", 3),
        ("supertrend(4, 2)", 3),
        ("macd(close)", 25),
        ("causal_fvg()", 2),
        ("rolling_min(close, 3)", 2),
    ],
)
def test_expression_warmup_accounts_for_nested_history(expression: str, warmup: int) -> None:
    assert expression_warmup(expression) == warmup


@pytest.mark.parametrize(
    "expression",
    [
        "ema(close, 3)",
        "sma(close, 3)",
        "rsi(close, 3)",
        "atr(3)",
        "vwap()",
        "zscore(close, 3)",
        "roc(close, 2)",
        "rolling_std(close, 3)",
        "rolling_min(close, 3)",
        "rolling_max(close, 3)",
        "lag(close, 2)",
        "diff(close, 2)",
        "clip(close / 2, 1, 200)",
        "abs(-close)",
        "macd(close)",
        "supertrend(3, 2)",
        "wick_ratio()",
        "causal_fvg()",
    ],
)
def test_expression_is_prefix_invariant(bars: pd.DataFrame, expression: str) -> None:
    candles = cast(
        list[dict[str, Any]], bars.rename(columns={"tickvol": "volume"}).to_dict("records")
    )
    full = compute_expression_series(candles, expression)
    prefix = compute_expression_series(candles[:20], expression)
    np.testing.assert_allclose(full[:20], prefix, equal_nan=True)


@pytest.mark.parametrize(
    "expression",
    ["close ** 2", "close[0]", "lag(close, -1)", "unknown", "ema(close, period=3)", "close +"],
)
def test_expression_refuses_unsafe_or_unbounded_syntax(bars: pd.DataFrame, expression: str) -> None:
    with pytest.raises(InvariantViolationError):
        compute_expression_series(cast(list[dict[str, Any]], bars.to_dict("records")), expression)


def test_bindings_require_exact_expression_identity_and_unique_names(bars: pd.DataFrame) -> None:
    binding = _binding("sma(close, 3)")
    assert expression_bindings([binding]) == [binding]
    with pytest.raises(InvariantViolationError, match="duplicate"):
        expression_bindings([binding, binding])
    with pytest.raises(InvariantViolationError, match="digest"):
        expression_bindings([{**binding, "expression": "close"}])
    with pytest.raises(InvariantViolationError, match="identity"):
        expression_bindings([{**binding, "timeframe": "M2"}])
    result = expression_frame(bars, [binding])
    assert result.index.equals(bars.index)
    assert result.iloc[-1, 0] == pytest.approx(bars["close"].iloc[-3:].mean())
    with pytest.raises(InvariantViolationError, match="chronological"):
        expression_frame(bars.iloc[::-1], [binding])
    with pytest.raises(InvariantViolationError, match="volume"):
        expression_frame(bars.drop(columns="tickvol"), [binding])


def test_window_identity_changes_only_when_observed_bars_change(bars: pd.DataFrame) -> None:
    identity = bar_window_identity(bars)
    assert identity["rows"] == len(bars)
    changed = bars.copy()
    changed.loc[changed.index[-1], "open"] = float(bars["open"].iloc[-1]) + 1
    assert bar_window_identity(changed)["sha256"] != identity["sha256"]
    cutoff = bars.index[20]
    assert bar_history_identity(bars, "M1", cutoff)["rows"] == 20
    assert bar_history_identity(changed, "M1", cutoff) == bar_history_identity(bars, "M1", cutoff)
    with pytest.raises(InvariantViolationError, match="chronological"):
        bar_window_identity(bars.iloc[::-1])
    changed.iloc[0, 0] = np.nan
    with pytest.raises(InvariantViolationError, match="nonfinite"):
        bar_window_identity(changed)


def test_feature_fit_identity_binds_only_selected_training_column() -> None:
    state: dict[str, Any] = {
        "stages": {
            "matrix": {
                "schema": "v1",
                "mode": "train",
                "window": 20,
                "as_of": "2026-01-05",
                "mean": {"x": 1.0, "y": 2.0},
                "scale": {"x": 2.0, "y": 3.0},
            }
        }
    }
    identity = feature_fit_identity(state, "x")
    state["stages"]["matrix"]["mean"]["y"] = 9.0
    assert feature_fit_identity(state, "x") == identity
    state["stages"]["matrix"]["mean"]["x"] = 3.0
    assert feature_fit_identity(state, "x")["sha256"] != identity["sha256"]
    with pytest.raises(InvariantViolationError, match="missing"):
        feature_fit_identity(state, "z")


def test_logical_hash_binds_column_types_order_and_values(bars: pd.DataFrame) -> None:
    from features.pipeline.feature_cache_identity import (
        feature_matrix_logical_hash,
        table_logical_hash,
    )

    matrix = bars[["open", "close"]].copy()
    matrix.iloc[0, 0] = -0.0
    positive_zero = matrix.copy()
    positive_zero.iloc[0, 0] = 0.0
    assert feature_matrix_logical_hash(matrix) == feature_matrix_logical_hash(positive_zero)
    assert feature_matrix_logical_hash(matrix) != feature_matrix_logical_hash(
        matrix[["close", "open"]]
    )
    table = pd.DataFrame({"name": ["a", "b"], "value": [-0.0, 2.0]})
    equal = pd.DataFrame({"name": ["a", "b"], "value": [0.0, 2.0]})
    assert table_logical_hash(table) == table_logical_hash(equal)
    equal.loc[1, "name"] = "c"
    assert table_logical_hash(table) != table_logical_hash(equal)
    assert feature_matrix_logical_hash(
        positive_zero.reset_index(drop=True)
    ) != feature_matrix_logical_hash(positive_zero)


def test_promoted_feature_fit_binds_native_history_and_rejects_corrections(
    bars: pd.DataFrame, tmp_path: Any
) -> None:
    import json

    from configuration import load_config
    from features.pipeline.feature_matrix_builder import build_features

    cfg = load_config(config_path="config/base/default.yaml")
    cfg.features.expressions = [_binding("sma(close, 3)")]
    cfg.features.zscore_window = 5
    cfg.features.htf_timeframes = []
    mask = pd.Series(np.arange(len(bars)) < 25, index=bars.index)
    path = tmp_path / "fit.json"
    with pytest.raises(ValueError, match="training mask"):
        build_features(bars, cfg=cfg)
    fitted = build_features(bars, cfg=cfg, train_mask=mask, fit_state_path=path)
    state = json.loads(path.read_text())
    assert state["expression_history"]["M1"]["rows"] == 25
    assert "studio_signal" in fitted
    replayed = build_features(bars, cfg=cfg, fitted_normalization_state=state)
    pd.testing.assert_frame_equal(fitted.iloc[25:], replayed.iloc[25:], check_freq=False)
    corrected = bars.copy()
    corrected.loc[corrected.index[0], "close"] = 200.0
    with pytest.raises(ValueError, match="source history differs"):
        build_features(corrected, cfg=cfg, fitted_normalization_state=state)
    with pytest.raises(ValueError, match="live source differs"):
        build_features(
            bars, cfg=cfg, fitted_normalization_state={**state, "promoted_live_source": "wrong"}
        )
    with pytest.raises(ValueError, match="checksum differs"):
        build_features(bars, cfg=cfg, fitted_normalization_state={**state, "state_sha256": "wrong"})


def test_promoted_feature_requires_native_timeframe(bars: pd.DataFrame) -> None:
    from configuration import load_config
    from features.pipeline.feature_matrix_builder import build_features

    cfg = load_config(config_path="config/base/default.yaml")
    cfg.features.expressions = [{**_binding("sma(close, 3)"), "timeframe": "M5"}]
    cfg.features.zscore_window = 5
    cfg.features.htf_timeframes = []
    mask = pd.Series(np.arange(len(bars)) < 25, index=bars.index)
    with pytest.raises(ValueError, match="supplied native M5"):
        build_features(bars, cfg=cfg, train_mask=mask)
