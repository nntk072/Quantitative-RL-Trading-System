"""Cross-vendor reconciliation contracts for bars and causal tick matching."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from market_data.vendor_reconciliation import (
    ReconciliationThresholds,
    reconcile_bar_frames,
    reconcile_tick_frames,
)


def _bars() -> pd.DataFrame:
    index = pd.date_range("2026-01-05", periods=8, freq="min", tz="UTC")
    close = np.array([100, 101, 100, 102, 101, 104, 103, 105], dtype=float)
    return pd.DataFrame(
        {"open": close, "high": close + 1, "low": close - 1, "close": close}, index=index
    )


def _ticks() -> pd.DataFrame:
    index = pd.date_range("2026-01-05", periods=4, freq="s", tz="UTC")
    return pd.DataFrame({"bid": [100.0] * 4, "ask": [100.02] * 4}, index=index)


def test_bar_reconciliation_detects_missing_and_divergent_bars() -> None:
    primary = _bars()
    reference = primary.drop(primary.index[2]).copy()
    reference.iloc[3, 0] += 1
    result = reconcile_bar_frames(primary, reference, primary_source="a", reference_source="b")
    assert result.overlap_bars == 7
    assert result.missing_in_reference == 1
    assert result.missing_ratio == pytest.approx(1 / 8)
    assert result.max_diff_bps > 5
    assert not result.passed
    payload = result.to_dict()
    digest = payload.pop("report_sha256")
    assert (
        digest
        == hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    )


def test_bar_reconciliation_accepts_equal_sorted_timezone_aware_data() -> None:
    primary = _bars()
    reference = primary.iloc[::-1].copy()
    reference.index = pd.DatetimeIndex(reference.index).tz_convert("Europe/Helsinki")
    result = reconcile_bar_frames(primary, reference, primary_source="a", reference_source="b")
    assert result.passed
    assert result.estimated_clock_offset_seconds == 0
    assert result.max_diff_bps == 0


def test_tick_reconciliation_only_matches_past_quotes() -> None:
    reference = _ticks()
    primary = reference.copy()
    primary.index += pd.Timedelta(milliseconds=100)
    matched = reconcile_tick_frames(primary, reference, primary_source="a", reference_source="b")
    assert matched.matched_ticks == 4
    assert matched.passed
    primary.index = pd.DatetimeIndex(primary.index) - pd.Timedelta(milliseconds=200)
    unmatched = reconcile_tick_frames(
        primary, reference, primary_source="a", reference_source="b", tolerance_ms=50
    )
    assert unmatched.matched_ticks == 0
    assert unmatched.unmatched_primary_ratio == 1
    assert not unmatched.passed


def test_empty_feeds_and_invalid_thresholds() -> None:
    ticks = _ticks()
    result = reconcile_tick_frames(ticks, ticks.iloc[:0], primary_source="a", reference_source="b")
    assert not result.passed
    assert result.to_dict()["unmatched_primary_ratio"] == 1
    with pytest.raises(ValueError, match="tolerance"):
        reconcile_tick_frames(
            ticks, ticks, primary_source="a", reference_source="b", tolerance_ms=-1
        )
    with pytest.raises(ValueError, match="max_missing_ratio"):
        ReconciliationThresholds(max_missing_ratio=2)
    with pytest.raises(ValueError, match="required columns"):
        reconcile_tick_frames(
            ticks.drop(columns="bid"), ticks, primary_source="a", reference_source="b"
        )
