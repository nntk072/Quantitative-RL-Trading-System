"""Unit tests for reusable weighted supervised controls and calibration."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.supervised_controls import (
    LightGBMBinaryClassifier,
    PlattCalibrator,
    TrainOnlyStandardizer,
    WeightedLogisticRegression,
    compute_binary_classification_metrics,
    export_lightgbm_inference_bundle,
    export_logistic_inference_bundle,
    fit_chronological_meta_model,
    load_lightgbm_inference_bundle,
    load_logistic_inference_bundle,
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


def test_upstream_lightgbm_learns_nonlinear_interaction_deterministically() -> None:
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(11)
    x = rng.uniform(-1.0, 1.0, size=(300, 3))
    y = ((x[:, 0] * x[:, 1]) > 0.0).astype(np.float64)
    w = rng.uniform(0.5, 1.5, size=300)

    gbdt_a = LightGBMBinaryClassifier(
        n_estimators=50,
        max_depth=3,
        num_leaves=7,
        learning_rate=0.1,
        min_child_samples=10,
        reg_lambda=2.0,
        seed=42,
    ).fit(x, y, sample_weight=w)
    gbdt_b = LightGBMBinaryClassifier(
        n_estimators=50,
        max_depth=3,
        num_leaves=7,
        learning_rate=0.1,
        min_child_samples=10,
        reg_lambda=2.0,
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
    gbdt = LightGBMBinaryClassifier().fit(x, y)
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
    pytest.importorskip("lightgbm")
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


def test_meta_model_fit_calibration_and_threshold_use_designated_slices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from evaluation import supervised_controls as module

    train_x = np.arange(48, dtype=np.float64).reshape(12, 4)
    train_y = np.tile([0.0, 1.0], 6)
    dev_x = np.arange(160, dtype=np.float64).reshape(40, 4) / 10.0
    dev_y = np.tile([0.0, 1.0], 20)
    dev_r = np.arange(40, dtype=np.float64) - 15.0
    seen: dict[str, object] = {"model_fit_calls": []}
    original_model_fit = module.WeightedLogisticRegression.fit
    original_cal_fit = module.PlattCalibrator.fit
    original_threshold = module.select_development_threshold

    def model_fit(self, x, y, sample_weight=None):
        calls = seen["model_fit_calls"]
        assert isinstance(calls, list)
        calls.append((np.asarray(x).copy(), np.asarray(y).copy()))
        return original_model_fit(self, x, y, sample_weight=sample_weight)

    def cal_fit(probabilities, labels, sample_weight=None):
        seen["cal_y"] = np.asarray(labels).copy()
        return original_cal_fit(probabilities, labels, sample_weight=sample_weight)

    def threshold_fit(probabilities, returns, sample_weight=None):
        seen["threshold_returns"] = np.asarray(returns).copy()
        return original_threshold(probabilities, returns, sample_weight=sample_weight)

    monkeypatch.setattr(module.WeightedLogisticRegression, "fit", model_fit)
    monkeypatch.setattr(module.PlattCalibrator, "fit", staticmethod(cal_fit))
    monkeypatch.setattr(module, "select_development_threshold", threshold_fit)
    module.fit_chronological_meta_model(
        model_family="logistic",
        x_train=train_x,
        y_train=train_y,
        w_train=np.ones(len(train_y)),
        x_dev=dev_x,
        y_dev=dev_y,
        r_dev=dev_r,
        w_dev=np.ones(len(dev_y)),
        seed=3,
    )

    calls = seen["model_fit_calls"]
    assert isinstance(calls, list) and len(calls) == 2
    np.testing.assert_array_equal(calls[0][0], train_x)
    np.testing.assert_array_equal(calls[0][1], train_y)
    np.testing.assert_array_equal(seen["cal_y"], dev_y[:20])
    np.testing.assert_array_equal(seen["threshold_returns"], dev_r[20:])


def test_lightgbm_native_inference_bundle_roundtrips_and_binds_feature_order() -> None:
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(23)
    x = rng.normal(size=(120, 3))
    y = (x[:, 0] - 0.7 * x[:, 1] > 0.0).astype(np.float64)
    weights = np.linspace(0.5, 1.5, len(y))
    model = LightGBMBinaryClassifier(
        n_estimators=20,
        max_depth=3,
        num_leaves=7,
        min_child_samples=5,
        seed=17,
    ).fit(x, y, sample_weight=weights)
    calibrator = PlattCalibrator(1.2, -0.1, False)
    feature_names = ("a", "b", "c")
    bundle = export_lightgbm_inference_bundle(
        model,
        calibrator,
        0.57,
        feature_names=feature_names,
        dataset_id="dataset",
        dataset_sha256="a" * 64,
        config_sha256="b" * 64,
    )
    restored, restored_calibrator, threshold = load_lightgbm_inference_bundle(
        bundle,
        feature_names=feature_names,
        dataset_id="dataset",
        dataset_sha256="a" * 64,
        config_sha256="b" * 64,
    )
    np.testing.assert_allclose(
        restored.predict_proba(x), model.predict_proba(x), rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        restored_calibrator.transform(restored.predict_proba(x)),
        calibrator.transform(model.predict_proba(x)),
        rtol=0.0,
        atol=1e-12,
    )
    assert threshold == 0.57
    with pytest.raises(ValueError, match="identity or feature order"):
        load_lightgbm_inference_bundle(
            bundle,
            feature_names=tuple(reversed(feature_names)),
            dataset_id="dataset",
            dataset_sha256="a" * 64,
            config_sha256="b" * 64,
        )


def test_logistic_inference_bundle_roundtrips_and_binds_identity() -> None:
    x = np.asarray([[-2.0, 0.0], [-1.0, 1.0], [1.0, -1.0], [2.0, 0.0]])
    y = np.asarray([0.0, 0.0, 1.0, 1.0])
    model = WeightedLogisticRegression().fit(x, y)
    cal = PlattCalibrator(1.1, -0.2, False)
    raw = export_logistic_inference_bundle(
        model,
        cal,
        0.61,
        feature_names=("a", "b"),
        dataset_id="ds-1",
        dataset_sha256="b" * 64,
        config_sha256="a" * 64,
    )
    restored, restored_cal, threshold = load_logistic_inference_bundle(
        raw,
        feature_names=("a", "b"),
        dataset_id="ds-1",
        dataset_sha256="b" * 64,
        config_sha256="a" * 64,
    )
    np.testing.assert_allclose(restored.predict_proba(x), model.predict_proba(x))
    np.testing.assert_allclose(
        restored_cal.transform(restored.predict_proba(x)), cal.transform(model.predict_proba(x))
    )
    assert threshold == pytest.approx(0.61)
    with pytest.raises(ValueError, match="identity or feature order"):
        load_logistic_inference_bundle(
            raw,
            feature_names=("b", "a"),
            dataset_id="ds-1",
            dataset_sha256="b" * 64,
            config_sha256="a" * 64,
        )
    with pytest.raises(ValueError, match="identity or feature order"):
        load_logistic_inference_bundle(
            raw,
            feature_names=("a", "b"),
            dataset_id="ds-1",
            dataset_sha256="c" * 64,
            config_sha256="a" * 64,
        )


@pytest.mark.parametrize("field,value", [("slope", "nan"), ("fallback_identity", 1)])
def test_logistic_inference_bundle_rejects_malformed_calibrator(field: str, value: object) -> None:
    import hashlib
    import json

    model = WeightedLogisticRegression().fit(np.asarray([[0.0], [1.0]]), np.asarray([0.0, 1.0]))
    raw = export_logistic_inference_bundle(
        model,
        PlattCalibrator(),
        0.5,
        feature_names=("a",),
        dataset_id="ds",
        dataset_sha256="b" * 64,
        config_sha256="a" * 64,
    )
    envelope = json.loads(raw)
    envelope["payload"]["calibrator"][field] = value
    body = json.dumps(
        envelope["payload"], sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    envelope["sha256"] = hashlib.sha256(body).hexdigest()
    with pytest.raises(ValueError):
        load_logistic_inference_bundle(
            json.dumps(envelope).encode(),
            feature_names=("a",),
            dataset_id="ds",
            dataset_sha256="b" * 64,
            config_sha256="a" * 64,
        )


def test_logistic_inference_bundle_rejects_invalid_constant_probability() -> None:
    import hashlib
    import json

    model = WeightedLogisticRegression().fit(np.asarray([[0.0], [1.0]]), np.asarray([0.0, 1.0]))
    raw = export_logistic_inference_bundle(
        model,
        PlattCalibrator(),
        0.5,
        feature_names=("a",),
        dataset_id="ds",
        dataset_sha256="b" * 64,
        config_sha256="a" * 64,
    )
    envelope = json.loads(raw)
    envelope["payload"]["constant_prob"] = 2.0
    body = json.dumps(envelope["payload"], sort_keys=True, separators=(",", ":")).encode()
    envelope["sha256"] = hashlib.sha256(body).hexdigest()
    with pytest.raises(ValueError, match="constant probability"):
        load_logistic_inference_bundle(
            json.dumps(envelope).encode(),
            feature_names=("a",),
            dataset_id="ds",
            dataset_sha256="b" * 64,
            config_sha256="a" * 64,
        )


@pytest.mark.parametrize(
    "slope,intercept,fallback",
    [(0.0, 0.0, False), (-0.5, 0.0, False), (2.0, 0.0, True), (1.0, 0.1, True)],
)
def test_logistic_inference_bundle_rejects_inconsistent_calibrator_state(
    slope: float, intercept: float, fallback: bool
) -> None:
    import hashlib
    import json

    model = WeightedLogisticRegression().fit(np.asarray([[0.0], [1.0]]), np.asarray([0.0, 1.0]))
    envelope = json.loads(
        export_logistic_inference_bundle(
            model,
            PlattCalibrator(),
            0.5,
            feature_names=("a",),
            dataset_id="ds",
            dataset_sha256="b" * 64,
            config_sha256="a" * 64,
        )
    )
    envelope["payload"]["calibrator"] = {
        "slope": slope,
        "intercept": intercept,
        "fallback_identity": fallback,
    }
    body = json.dumps(envelope["payload"], sort_keys=True, separators=(",", ":")).encode()
    envelope["sha256"] = hashlib.sha256(body).hexdigest()
    with pytest.raises(ValueError, match="calibrator"):
        load_logistic_inference_bundle(
            json.dumps(envelope).encode(),
            feature_names=("a",),
            dataset_id="ds",
            dataset_sha256="b" * 64,
            config_sha256="a" * 64,
        )
