"""Unit tests for reusable weighted supervised controls and calibration."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.supervised_controls import (
    PlattCalibrator,
    TrainOnlyStandardizer,
    WeightedGBDTClassifier,
    WeightedLogisticRegression,
    compute_binary_classification_metrics,
    fit_chronological_meta_model,
)


def test_weighted_logistic_regression_learns_linear_boundary_and_respects_weights() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(240, 3))
    logits = 2.0 * x[:, 0] - 1.5 * x[:, 1]
    y = (logits > 0.0).astype(np.float64)
    weights = np.where(np.abs(logits) > 0.5, 2.0, 0.5)

    clf = WeightedLogisticRegression(reg_lambda=0.5).fit(x, y, sample_weight=weights)
    probs = clf.predict_proba(x)
    metrics = compute_binary_classification_metrics(y, probs, sample_weight=weights)

    assert metrics["roc_auc"] is not None and metrics["roc_auc"] > 0.96
    assert metrics["pr_auc"] is not None and metrics["pr_auc"] > 0.95
    assert metrics["brier_score"] < 0.08


def test_weighted_gbdt_learns_nonlinear_interaction_deterministically() -> None:
    rng = np.random.default_rng(11)
    x = rng.uniform(-1.0, 1.0, size=(300, 3))
    y = ((x[:, 0] * x[:, 1]) > 0.0).astype(np.float64)
    w = rng.uniform(0.5, 1.5, size=300)

    gbdt_a = WeightedGBDTClassifier(
        n_estimators=50,
        max_depth=3,
        learning_rate=0.1,
        min_samples_leaf=10,
        l2_reg=2.0,
        seed=42,
    ).fit(x, y, sample_weight=w)
    gbdt_b = WeightedGBDTClassifier(
        n_estimators=50,
        max_depth=3,
        learning_rate=0.1,
        min_samples_leaf=10,
        l2_reg=2.0,
        seed=42,
    ).fit(x, y, sample_weight=w)

    probs_a = gbdt_a.predict_proba(x)
    probs_b = gbdt_b.predict_proba(x)
    np.testing.assert_allclose(probs_a, probs_b)

    metrics = compute_binary_classification_metrics(y, probs_a, sample_weight=w)
    assert metrics["roc_auc"] is not None and metrics["roc_auc"] > 0.90


def test_single_class_and_small_sample_fallbacks_remain_finite() -> None:
    x = np.ones((12, 2), dtype=np.float64)
    y = np.zeros(12, dtype=np.float64)
    standardizer = TrainOnlyStandardizer.fit(x)
    assert np.all(standardizer.scale == 1.0)

    lr = WeightedLogisticRegression().fit(x, y)
    gbdt = WeightedGBDTClassifier().fit(x, y)
    p_lr = lr.predict_proba(x)
    p_gbdt = gbdt.predict_proba(x)
    assert np.all(np.isfinite(p_lr)) and np.all(p_lr < 0.01)
    assert np.all(np.isfinite(p_gbdt)) and np.all(p_gbdt < 0.01)

    metrics = compute_binary_classification_metrics(y, p_lr)
    assert metrics["roc_auc"] is None
    assert metrics["pr_auc"] is None

    cal = PlattCalibrator.fit(p_lr, y)
    assert cal.fallback_identity is True
    assert cal.transform(p_lr) == pytest.approx(np.clip(p_lr, 1e-6, 1.0 - 1e-6))


def test_fit_chronological_meta_model_produces_calibrated_frozen_controls() -> None:
    rng = np.random.default_rng(19)
    n_tr, n_dev = 200, 120
    x_tr = rng.normal(size=(n_tr, 4))
    signal_tr = 1.4 * x_tr[:, 0] - 0.8 * x_tr[:, 2]
    y_tr = (signal_tr + 0.3 * rng.normal(size=n_tr) > 0.0).astype(np.float64)
    w_tr = np.full(n_tr, 0.75)

    x_dev = rng.normal(size=(n_dev, 4))
    signal_dev = 1.4 * x_dev[:, 0] - 0.8 * x_dev[:, 2]
    r_dev = np.where(signal_dev > 0.0, 1.2, -1.0)
    y_dev = (r_dev > 0.0).astype(np.float64)
    w_dev = np.ones(n_dev)

    for family in ("logistic", "gbdt"):
        bundle = fit_chronological_meta_model(
            model_family=family,
            x_train=x_tr,
            y_train=y_tr,
            w_train=w_tr,
            x_dev=x_dev,
            y_dev=y_dev,
            r_dev=r_dev,
            w_dev=w_dev,
            seed=42,
        )
        assert 0.35 <= bundle["threshold"] <= 0.75
        assert bundle["dev_metrics_calibrated"]["roc_auc"] is not None
        assert bundle["dev_metrics_calibrated"]["roc_auc"] > 0.80
