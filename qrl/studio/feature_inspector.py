"""Causal feature-matrix health, distribution, and correlation inspector for QRL Studio."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from artifacts.invariants import require

from .indicators import compute_indicator_bundle


def _feature_stats(name: str, values: Sequence[float]) -> dict[str, Any]:
    """Compute descriptive and validity statistics for one numeric feature series.

    Args:
        name: Feature column name.
        values: Numeric observations aligned with candles.

    Returns:
        Dictionary of summary stats including finite/NaN counts.
    """
    arr = np.asarray(values, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    finite = arr[finite_mask]
    nan_count = int(arr.size - finite.size)
    if finite.size == 0:
        return {
            "name": name,
            "count": int(arr.size),
            "nan_count": nan_count,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "latest": 0.0,
        }
    return {
        "name": name,
        "count": int(arr.size),
        "nan_count": nan_count,
        "mean": round(float(np.mean(finite)), 6),
        "std": round(float(np.std(finite)), 6),
        "min": round(float(np.min(finite)), 6),
        "max": round(float(np.max(finite)), 6),
        "latest": round(float(finite[-1]), 6),
    }


def _pairwise_correlations(features: Mapping[str, Sequence[float]]) -> list[dict[str, Any]]:
    """Compute Pearson correlations between key causal feature columns.

    Args:
        features: Mapping from feature names to aligned numeric series.

    Returns:
        List of correlation records sorted by absolute correlation descending.
    """
    keys = [k for k in features if len(features[k]) >= 3]
    records: list[dict[str, Any]] = []
    for i, left_k in enumerate(keys):
        left = np.asarray(features[left_k], dtype=np.float64)
        for right_k in keys[i + 1 :]:
            right = np.asarray(features[right_k], dtype=np.float64)
            mask = np.isfinite(left) & np.isfinite(right)
            if int(np.sum(mask)) < 3:
                continue
            l_std = float(np.std(left[mask]))
            r_std = float(np.std(right[mask]))
            if l_std <= 1e-12 or r_std <= 1e-12:
                continue
            corr = float(np.corrcoef(left[mask], right[mask])[0, 1])
            if math.isfinite(corr):
                records.append(
                    {
                        "left": left_k,
                        "right": right_k,
                        "corr": round(corr, 4),
                    }
                )
    records.sort(key=lambda item: -abs(float(item["corr"])))
    return records[:24]


def inspect_candle_features(candles: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build a causal feature health audit and correlation snapshot from OHLCV candles.

    Args:
        candles: Chronologically ordered OHLCV bar dictionaries.

    Returns:
        Dictionary containing ``bar_count``, ``features`` stats, ``top_correlations``,
        and overall ``all_finite`` health flag.

    Raises:
        InvariantViolationError: If ``candles`` is empty.
    """
    require(bool(candles), "candles must be non-empty for feature inspection")
    bundle = compute_indicator_bundle(candles)
    bb_width = [
        round(u - lo, 6) for u, lo in zip(bundle["bb_upper"], bundle["bb_lower"], strict=True)
    ]
    selected: dict[str, list[float]] = {
        "close": bundle["close"],
        "ema_fast": bundle["ema_fast"],
        "ema_slow": bundle["ema_slow"],
        "sma20": bundle["sma20"],
        "rsi14": bundle["rsi14"],
        "macd": bundle["macd"],
        "vwap": bundle["vwap"],
        "atr14": bundle["atr14"],
        "bb_width": bb_width,
    }
    stats = [_feature_stats(name, series) for name, series in selected.items()]
    all_finite = all(int(row["nan_count"]) == 0 for row in stats)
    return {
        "bar_count": len(candles),
        "all_finite": all_finite,
        "features": stats,
        "top_correlations": _pairwise_correlations(selected),
    }
