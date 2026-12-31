"""Multi-vendor market data reconciliation for bar and tick feeds.

Compares a primary market-data feed against an independent reference feed to
quantify missing timestamps, OHLC/quote divergence in basis points, bad-print
outliers, and clock offsets. Produces deterministic JSON-serializable reports
stamped with a SHA-256 digest for audit trails.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

_OHLC_COLUMNS = ("open", "high", "low", "close")
_TICK_COLUMNS = ("bid", "ask")


@dataclass(frozen=True, slots=True)
class ReconciliationThresholds:
    """Acceptance thresholds for cross-vendor bar and tick reconciliation."""

    max_price_diff_bps: float = 5.0
    max_missing_ratio: float = 0.01
    max_clock_offset_seconds: float = 2.0
    bad_print_zscore: float = 6.0

    def __post_init__(self) -> None:
        """Validate that reconciliation thresholds are strictly positive or non-negative."""
        if not np.isfinite(self.max_price_diff_bps) or self.max_price_diff_bps < 0.0:
            raise ValueError("max_price_diff_bps must be finite and non-negative")
        if not (0.0 <= self.max_missing_ratio <= 1.0):
            raise ValueError("max_missing_ratio must be in [0, 1]")
        if not np.isfinite(self.max_clock_offset_seconds) or self.max_clock_offset_seconds < 0.0:
            raise ValueError("max_clock_offset_seconds must be finite and non-negative")
        if not np.isfinite(self.bad_print_zscore) or self.bad_print_zscore <= 0.0:
            raise ValueError("bad_print_zscore must be finite and positive")


@dataclass(frozen=True, slots=True)
class BarReconciliationReport:
    """Summary of cross-vendor OHLC bar reconciliation."""

    primary_source: str
    reference_source: str
    overlap_bars: int
    missing_in_primary: int
    missing_in_reference: int
    missing_ratio: float
    mean_diff_bps: float
    p95_diff_bps: float
    max_diff_bps: float
    bad_print_count: int
    estimated_clock_offset_seconds: float
    passed: bool
    report_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a JSON-compatible dictionary.

        Returns:
            Dictionary containing every reconciliation metric and digest.
        """
        return {
            "primary_source": self.primary_source,
            "reference_source": self.reference_source,
            "overlap_bars": self.overlap_bars,
            "missing_in_primary": self.missing_in_primary,
            "missing_in_reference": self.missing_in_reference,
            "missing_ratio": self.missing_ratio,
            "mean_diff_bps": self.mean_diff_bps,
            "p95_diff_bps": self.p95_diff_bps,
            "max_diff_bps": self.max_diff_bps,
            "bad_print_count": self.bad_print_count,
            "estimated_clock_offset_seconds": self.estimated_clock_offset_seconds,
            "passed": self.passed,
            "report_sha256": self.report_sha256,
        }


@dataclass(frozen=True, slots=True)
class TickReconciliationReport:
    """Summary of cross-vendor top-of-book tick reconciliation."""

    primary_source: str
    reference_source: str
    primary_ticks: int
    reference_ticks: int
    matched_ticks: int
    unmatched_primary_ratio: float
    mean_mid_diff_bps: float
    p95_mid_diff_bps: float
    max_mid_diff_bps: float
    mean_spread_diff_bps: float
    passed: bool
    report_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a JSON-compatible dictionary.

        Returns:
            Dictionary containing every tick reconciliation metric and digest.
        """
        return {
            "primary_source": self.primary_source,
            "reference_source": self.reference_source,
            "primary_ticks": self.primary_ticks,
            "reference_ticks": self.reference_ticks,
            "matched_ticks": self.matched_ticks,
            "unmatched_primary_ratio": self.unmatched_primary_ratio,
            "mean_mid_diff_bps": self.mean_mid_diff_bps,
            "p95_mid_diff_bps": self.p95_mid_diff_bps,
            "max_diff_bps": self.max_mid_diff_bps,
            "mean_spread_diff_bps": self.mean_spread_diff_bps,
            "passed": self.passed,
            "report_sha256": self.report_sha256,
        }


def _digest_payload(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest for a report payload.

    Args:
        payload: JSON-serializable report dictionary without ``report_sha256``.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _normalize_datetime_frame(
    frame: pd.DataFrame, required: tuple[str, ...], name: str
) -> pd.DataFrame:
    """Validate and sort a DataFrame indexed by a unique ``DatetimeIndex``.

    Args:
        frame: Input bar or tick DataFrame.
        required: Required column names.
        name: Label included in validation error messages.

    Returns:
        Sorted copy containing only the required float64 columns.

    Raises:
        ValueError: If the index is not a ``DatetimeIndex`` or columns are missing.
    """
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"{name} must use a DatetimeIndex")
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
    cleaned = frame.loc[:, list(required)].astype(np.float64).sort_index()
    idx = cleaned.index
    if isinstance(idx, pd.DatetimeIndex) and idx.tz is not None:
        cleaned = cleaned.copy()
        cleaned.index = idx.tz_convert("UTC").tz_localize(None)
    return cleaned


def _estimate_clock_offset_seconds(
    primary: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    max_lag_bars: int = 5,
) -> float:
    """Estimate timestamp lag between two bar series via close-return cross-correlation.

    Args:
        primary: Sorted primary bar DataFrame with a ``close`` column.
        reference: Sorted reference bar DataFrame with a ``close`` column.
        max_lag_bars: Maximum lag in bar steps checked in each direction.

    Returns:
        Estimated offset in seconds (``primary - reference``). Returns ``0.0``
        when fewer than five aligned returns are available or variance is zero.
    """
    union_index = primary.index.union(reference.index).sort_values()
    if len(union_index) < 5:
        return 0.0
    deltas = union_index.to_series().diff().dropna().dt.total_seconds()
    positive_deltas = deltas[deltas > 0.0]
    if positive_deltas.empty:
        return 0.0
    bar_seconds = float(positive_deltas.median())
    p_ret = primary["close"].reindex(union_index).pct_change(fill_method=None)
    r_ret = reference["close"].reindex(union_index).pct_change(fill_method=None)

    best_lag = 0
    best_corr = -1.0
    zero_corr = -1.0
    for lag in range(-max_lag_bars, max_lag_bars + 1):
        shifted = r_ret.shift(lag)
        pair = pd.concat([p_ret, shifted], axis=1).dropna()
        if len(pair) < 4:
            continue
        left = pair.iloc[:, 0].to_numpy(dtype=np.float64)
        right = pair.iloc[:, 1].to_numpy(dtype=np.float64)
        if np.std(left) <= 1e-12 or np.std(right) <= 1e-12:
            continue
        corr = float(np.corrcoef(left, right)[0, 1])
        if not np.isfinite(corr):
            continue
        if lag == 0:
            zero_corr = corr
        if corr > best_corr:
            best_corr = corr
            best_lag = lag
    # Prefer zero offset when correlation ties within floating-point noise.
    if zero_corr >= best_corr - 1e-9:
        return 0.0
    return float(best_lag) * bar_seconds


def _count_bad_prints(diff_bps: np.ndarray[Any, Any], zscore_limit: float) -> int:
    """Count divergence outliers exceeding a robust MAD z-score threshold.

    Args:
        diff_bps: Array of per-bar maximum OHLC divergence in basis points.
        zscore_limit: Positive z-score threshold marking a bad print.

    Returns:
        Number of outlier bars detected.
    """
    if diff_bps.size == 0:
        return 0
    median = float(np.median(diff_bps))
    mad = float(np.median(np.abs(diff_bps - median)))
    if mad <= 1e-12:
        return int(np.sum(np.abs(diff_bps - median) > max(1.0, zscore_limit)))
    robust_z = 0.6744897501960817 * np.abs(diff_bps - median) / mad
    return int(np.sum(robust_z > zscore_limit))


def reconcile_bar_frames(
    primary: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    primary_source: str,
    reference_source: str,
    thresholds: ReconciliationThresholds | None = None,
) -> BarReconciliationReport:
    """Reconcile OHLC bar feeds from two independent market-data vendors.

    Args:
        primary: Primary OHLC bar DataFrame indexed by timestamp.
        reference: Reference OHLC bar DataFrame indexed by timestamp.
        primary_source: Human-readable identifier for the primary feed.
        reference_source: Human-readable identifier for the reference feed.
        thresholds: Optional acceptance thresholds.

    Returns:
        Immutable :class:`BarReconciliationReport` with a deterministic digest.
    """
    cfg = thresholds or ReconciliationThresholds()
    p_df = _normalize_datetime_frame(primary, _OHLC_COLUMNS, "primary")
    r_df = _normalize_datetime_frame(reference, _OHLC_COLUMNS, "reference")
    p_df = p_df[~p_df.index.duplicated(keep="last")]
    r_df = r_df[~r_df.index.duplicated(keep="last")]

    overlap_index = p_df.index.intersection(r_df.index)
    union_count = len(p_df.index.union(r_df.index))
    missing_in_primary = int(len(r_df.index.difference(p_df.index)))
    missing_in_reference = int(len(p_df.index.difference(r_df.index)))
    missing_ratio = (
        float(missing_in_primary + missing_in_reference) / float(union_count)
        if union_count > 0
        else 0.0
    )

    if len(overlap_index) > 0:
        p_vals = p_df.loc[overlap_index, list(_OHLC_COLUMNS)].to_numpy(dtype=np.float64)
        r_vals = r_df.loc[overlap_index, list(_OHLC_COLUMNS)].to_numpy(dtype=np.float64)
        denom = np.maximum(np.abs(r_vals), 1e-12)
        bar_bps = np.max(np.abs(p_vals - r_vals) / denom * 10_000.0, axis=1)
        mean_bps = float(np.mean(bar_bps))
        p95_bps = float(np.percentile(bar_bps, 95))
        max_bps = float(np.max(bar_bps))
        bad_prints = _count_bad_prints(bar_bps, cfg.bad_print_zscore)
    else:
        mean_bps = 0.0
        p95_bps = 0.0
        max_bps = 0.0
        bad_prints = 0

    clock_offset = _estimate_clock_offset_seconds(p_df, r_df)
    passed = (
        (len(overlap_index) > 0 or union_count == 0)
        and max_bps <= cfg.max_price_diff_bps
        and missing_ratio <= cfg.max_missing_ratio
        and abs(clock_offset) <= cfg.max_clock_offset_seconds
        and bad_prints == 0
    )

    payload: dict[str, Any] = {
        "primary_source": primary_source,
        "reference_source": reference_source,
        "overlap_bars": int(len(overlap_index)),
        "missing_in_primary": missing_in_primary,
        "missing_in_reference": missing_in_reference,
        "missing_ratio": missing_ratio,
        "mean_diff_bps": mean_bps,
        "p95_diff_bps": p95_bps,
        "max_diff_bps": max_bps,
        "bad_print_count": bad_prints,
        "estimated_clock_offset_seconds": clock_offset,
        "passed": passed,
    }
    return BarReconciliationReport(**payload, report_sha256=_digest_payload(payload))


def reconcile_tick_frames(
    primary: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    primary_source: str,
    reference_source: str,
    tolerance_ms: int = 250,
    thresholds: ReconciliationThresholds | None = None,
) -> TickReconciliationReport:
    """Reconcile top-of-book bid/ask tick feeds via causal tolerance matching.

    Each primary tick is paired with the latest reference tick at or before its
    timestamp within ``tolerance_ms``.

    Args:
        primary: Primary tick DataFrame with ``bid`` and ``ask`` columns.
        reference: Reference tick DataFrame with ``bid`` and ``ask`` columns.
        primary_source: Human-readable identifier for the primary feed.
        reference_source: Human-readable identifier for the reference feed.
        tolerance_ms: Maximum backward timestamp tolerance in milliseconds.
        thresholds: Optional acceptance thresholds.

    Returns:
        Immutable :class:`TickReconciliationReport` with a deterministic digest.

    Raises:
        ValueError: If ``tolerance_ms`` is negative.
    """
    if tolerance_ms < 0:
        raise ValueError("tolerance_ms must be non-negative")
    cfg = thresholds or ReconciliationThresholds()
    p_df = _normalize_datetime_frame(primary, _TICK_COLUMNS, "primary")
    r_df = _normalize_datetime_frame(reference, _TICK_COLUMNS, "reference")

    primary_ticks = int(len(p_df))
    reference_ticks = int(len(r_df))
    if primary_ticks == 0 or reference_ticks == 0:
        unmatched_ratio = 0.0 if primary_ticks == 0 else 1.0
        passed = unmatched_ratio <= cfg.max_missing_ratio
        payload: dict[str, Any] = {
            "primary_source": primary_source,
            "reference_source": reference_source,
            "primary_ticks": primary_ticks,
            "reference_ticks": reference_ticks,
            "matched_ticks": 0,
            "unmatched_primary_ratio": unmatched_ratio,
            "mean_mid_diff_bps": 0.0,
            "p95_mid_diff_bps": 0.0,
            "max_mid_diff_bps": 0.0,
            "mean_spread_diff_bps": 0.0,
            "passed": passed,
        }
        return TickReconciliationReport(**payload, report_sha256=_digest_payload(payload))

    left = p_df.reset_index().rename(columns={p_df.index.name or "index": "ts"})
    right = r_df.reset_index().rename(columns={r_df.index.name or "index": "ts"})
    merged = pd.merge_asof(
        left.sort_values("ts"),
        right.sort_values("ts"),
        on="ts",
        direction="backward",
        tolerance=pd.Timedelta(milliseconds=tolerance_ms),
        suffixes=("_p", "_r"),
    )
    matched = merged.dropna(subset=["bid_r", "ask_r"])
    matched_count = int(len(matched))
    unmatched_ratio = float(primary_ticks - matched_count) / float(primary_ticks)

    if matched_count > 0:
        p_mid = 0.5 * (
            matched["bid_p"].to_numpy(dtype=np.float64)
            + matched["ask_p"].to_numpy(dtype=np.float64)
        )
        r_mid = 0.5 * (
            matched["bid_r"].to_numpy(dtype=np.float64)
            + matched["ask_r"].to_numpy(dtype=np.float64)
        )
        mid_bps = np.abs(p_mid - r_mid) / np.maximum(np.abs(r_mid), 1e-12) * 10_000.0
        p_spread = matched["ask_p"].to_numpy(dtype=np.float64) - matched["bid_p"].to_numpy(
            dtype=np.float64
        )
        r_spread = matched["ask_r"].to_numpy(dtype=np.float64) - matched["bid_r"].to_numpy(
            dtype=np.float64
        )
        spread_bps = np.abs(p_spread - r_spread) / np.maximum(np.abs(r_mid), 1e-12) * 10_000.0
        mean_mid = float(np.mean(mid_bps))
        p95_mid = float(np.percentile(mid_bps, 95))
        max_mid = float(np.max(mid_bps))
        mean_spread = float(np.mean(spread_bps))
    else:
        mean_mid = 0.0
        p95_mid = 0.0
        max_mid = 0.0
        mean_spread = 0.0

    passed = unmatched_ratio <= cfg.max_missing_ratio and max_mid <= cfg.max_price_diff_bps
    payload = {
        "primary_source": primary_source,
        "reference_source": reference_source,
        "primary_ticks": primary_ticks,
        "reference_ticks": reference_ticks,
        "matched_ticks": matched_count,
        "unmatched_primary_ratio": unmatched_ratio,
        "mean_mid_diff_bps": mean_mid,
        "p95_mid_diff_bps": p95_mid,
        "max_mid_diff_bps": max_mid,
        "mean_spread_diff_bps": mean_spread,
        "passed": passed,
    }
    return TickReconciliationReport(**payload, report_sha256=_digest_payload(payload))
