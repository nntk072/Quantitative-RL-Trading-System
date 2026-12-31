"""Weighted binary classification metrics with optional sample weights."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _weighted_roc_auc(y_true: FloatArray, y_prob: FloatArray, w: FloatArray) -> float | None:
    """Compute exact weighted ROC-AUC with average rank for ties.

    Args:
        y_true: Binary target vector.
        y_prob: Predicted probabilities.
        w: Sample weights.

    Returns:
        Weighted ROC-AUC or ``None`` when one class has zero weight.
    """
    pos = y_true > 0.5
    neg = ~pos
    w_pos = float(np.sum(w[pos]))
    w_neg = float(np.sum(w[neg]))
    if w_pos <= 0.0 or w_neg <= 0.0:
        return None
    order = np.argsort(y_prob, kind="mergesort")
    probs_sorted = y_prob[order]
    y_sorted = y_true[order]
    w_sorted = w[order]
    cum_neg = 0.0
    numerator = 0.0
    i = 0
    n = len(probs_sorted)
    while i < n:
        j = i + 1
        while j < n and probs_sorted[j] == probs_sorted[i]:
            j += 1
        group_w_pos = float(np.sum(w_sorted[i:j][y_sorted[i:j] > 0.5]))
        group_w_neg = float(np.sum(w_sorted[i:j][y_sorted[i:j] <= 0.5]))
        numerator += group_w_pos * (cum_neg + 0.5 * group_w_neg)
        cum_neg += group_w_neg
        i = j
    return float(numerator / (w_pos * w_neg))


def _weighted_pr_auc(y_true: FloatArray, y_prob: FloatArray, w: FloatArray) -> float | None:
    """Compute weighted average precision (stepwise PR-AUC).

    Args:
        y_true: Binary target vector.
        y_prob: Predicted probabilities.
        w: Sample weights.

    Returns:
        Weighted PR-AUC or ``None`` when one class has zero weight.
    """
    w_pos_total = float(np.sum(w[y_true > 0.5]))
    if w_pos_total <= 0.0 or float(np.sum(w[y_true <= 0.5])) <= 0.0:
        return None
    order = np.argsort(-y_prob, kind="mergesort")
    probs_sorted = y_prob[order]
    y_sorted = y_true[order]
    w_sorted = w[order]
    tp = 0.0
    fp = 0.0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    n = len(probs_sorted)
    while i < n:
        j = i + 1
        while j < n and probs_sorted[j] == probs_sorted[i]:
            j += 1
        tp += float(np.sum(w_sorted[i:j][y_sorted[i:j] > 0.5]))
        fp += float(np.sum(w_sorted[i:j][y_sorted[i:j] <= 0.5]))
        recall = tp / w_pos_total
        precision = tp / max(tp + fp, 1e-12)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return float(ap)


def compute_binary_classification_metrics(
    y_true: NDArray[Any],
    y_prob: NDArray[Any],
    *,
    sample_weight: NDArray[Any] | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute weighted log-loss, Brier, ROC-AUC, PR-AUC, and calibration ECE.

    Args:
        y_true: Binary target vector.
        y_prob: Predicted positive-class probabilities.
        sample_weight: Optional nonnegative sample weights.
        n_bins: Number of calibration bins.

    Returns:
        Dictionary of weighted classification and calibration metrics.

    Raises:
        ValueError: If ``y_true`` and ``y_prob`` are empty or misaligned, or the sample weights sum
            to zero or less.
    """
    y_arr = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p_arr = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), 1e-6, 1.0 - 1e-6)
    if len(y_arr) != len(p_arr) or len(y_arr) == 0:
        raise ValueError("y_true and y_prob must be non-empty and aligned")
    w_arr = (
        np.ones(len(y_arr), dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64).reshape(-1)
    )
    w_sum = float(np.sum(w_arr))
    if w_sum <= 0.0:
        raise ValueError("sample_weight sum must be positive")
    w_norm = w_arr / w_sum

    brier = float(np.sum(w_norm * ((p_arr - y_arr) ** 2)))
    log_loss = float(
        -np.sum(w_norm * (y_arr * np.log(p_arr) + (1.0 - y_arr) * np.log(1.0 - p_arr)))
    )
    pos_rate = float(np.sum(w_norm * y_arr))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, Any]] = []
    for idx in range(n_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        mask = (p_arr >= lo) & (p_arr <= hi if idx == n_bins - 1 else p_arr < hi)
        if not np.any(mask):
            continue
        w_bin = float(np.sum(w_norm[mask]))
        if w_bin <= 0.0:
            continue
        mean_pred = float(np.sum(w_norm[mask] * p_arr[mask]) / w_bin)
        mean_obs = float(np.sum(w_norm[mask] * y_arr[mask]) / w_bin)
        ece += w_bin * abs(mean_pred - mean_obs)
        bins.append(
            {
                "bin_low": lo,
                "bin_high": hi,
                "count": int(np.sum(mask)),
                "weight_share": w_bin,
                "mean_pred": mean_pred,
                "mean_observed": mean_obs,
            }
        )

    return {
        "n_samples": int(len(y_arr)),
        "effective_weight_sum": w_sum,
        "positive_rate": pos_rate,
        "brier_score": brier,
        "log_loss": log_loss,
        "roc_auc": _weighted_roc_auc(y_arr, p_arr, w_arr),
        "pr_auc": _weighted_pr_auc(y_arr, p_arr, w_arr),
        "ece": float(ece),
        "calibration_bins": bins,
    }


__all__ = ["compute_binary_classification_metrics"]
