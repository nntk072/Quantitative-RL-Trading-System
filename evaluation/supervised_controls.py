"""Reusable weighted supervised classifiers, calibration, and replay controls.

Implements deterministic, dependency-light weighted L2 Logistic Regression
and weighted Gradient-Boosted Decision Trees (GBDT) in NumPy for candidate
meta-labeling under chronological outcome-purged splits, plus their net-R
regression counterparts and a rolling top-share threshold.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from evaluation.metrics.classification import compute_binary_classification_metrics

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(slots=True)
class LightGBMBinaryClassifier:
    """Fit a weighted upstream LightGBM classifier with native model persistence."""

    n_estimators: int = 80
    learning_rate: float = 0.05
    max_depth: int = 3
    num_leaves: int = 7
    min_child_samples: int = 20
    reg_lambda: float = 10.0
    colsample_bytree: float = 0.8
    seed: int = 42
    booster_: Any = field(default=None, init=False, repr=False)
    constant_prob_: float | None = field(default=None, init=False)
    n_features_: int | None = field(default=None, init=False)

    def fit(
        self,
        x: NDArray[Any],
        y: NDArray[Any],
        sample_weight: NDArray[Any] | None = None,
    ) -> LightGBMBinaryClassifier:
        """Fit the estimator using only the supplied training rows and weights.

        Args:
            x: Finite two-dimensional training feature matrix.
            y: One binary training target for each row in ``x``.
            sample_weight: Optional finite, nonnegative row weights with positive total mass.

        Returns:
            This estimator after fitting a LightGBM booster or a constant-probability model.

        Raises:
            ValueError: If the arrays, weights, or tree parameters violate the model contract.
        """
        x_array = np.asarray(x, dtype=np.float64)
        y_array = np.asarray(y, dtype=np.float64).reshape(-1)
        if x_array.ndim != 2 or x_array.shape[0] == 0 or x_array.shape[1] == 0:
            raise ValueError("x must be a non-empty 2D array")
        if y_array.shape != (x_array.shape[0],) or not np.all(np.isin(y_array, (0.0, 1.0))):
            raise ValueError("y must contain one binary target per feature row")
        weights = (
            np.ones(x_array.shape[0], dtype=np.float64)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        )
        if (
            weights.shape != (x_array.shape[0],)
            or not np.all(np.isfinite(weights))
            or np.any(weights < 0.0)
            or float(weights.sum()) <= 0.0
        ):
            raise ValueError("sample_weight must be finite, nonnegative, and have positive mass")
        if not np.all(np.isfinite(x_array)):
            raise ValueError("x must contain finite values")
        if self.n_estimators < 1 or self.num_leaves < 2 or self.min_child_samples < 1:
            raise ValueError("invalid LightGBM tree dimensions")
        if self.max_depth < 1 or self.num_leaves > 2**self.max_depth:
            raise ValueError("num_leaves must be between 2 and 2**max_depth")
        if not 0.0 < self.learning_rate <= 1.0 or not 0.0 <= self.colsample_bytree <= 1.0:
            raise ValueError("invalid LightGBM learning or column-sampling rate")
        if not np.isfinite(self.reg_lambda) or self.reg_lambda < 0.0:
            raise ValueError("reg_lambda must be finite and nonnegative")

        self.n_features_ = int(x_array.shape[1])
        positive_rate = float(np.dot(weights, y_array) / weights.sum())
        self.booster_ = None
        if positive_rate in (0.0, 1.0):
            self.constant_prob_ = float(np.clip(positive_rate, 1e-6, 1.0 - 1e-6))
            return self
        import lightgbm

        dataset = lightgbm.Dataset(
            x_array,
            label=y_array.astype(np.int32),
            weight=weights,
            free_raw_data=True,
        )
        self.booster_ = lightgbm.train(
            {
                "objective": "binary",
                "learning_rate": self.learning_rate,
                "max_depth": self.max_depth,
                "num_leaves": self.num_leaves,
                "min_data_in_leaf": self.min_child_samples,
                "lambda_l2": self.reg_lambda,
                "feature_fraction": self.colsample_bytree,
                "num_threads": 1,
                "verbosity": -1,
                "deterministic": True,
                "force_col_wise": True,
                "seed": self.seed,
                "feature_fraction_seed": self.seed,
                "data_random_seed": self.seed,
            },
            dataset,
            num_boost_round=self.n_estimators,
        )
        self.constant_prob_ = None
        return self

    def predict_proba(self, x: NDArray[Any]) -> NDArray[np.float64]:
        """Return positive-class probabilities from the fitted estimator.

        Args:
            x: Finite two-dimensional feature matrix with the fitted feature count.

        Returns:
            One positive-class probability per input row.

        Raises:
            ValueError: If the feature matrix is malformed or the estimator is not fitted.
        """
        x_array = np.asarray(x, dtype=np.float64)
        if x_array.ndim != 2 or not np.all(np.isfinite(x_array)):
            raise ValueError("x must be a finite 2D feature matrix")
        if self.constant_prob_ is not None:
            return np.full(x_array.shape[0], self.constant_prob_, dtype=np.float64)
        if self.booster_ is None:
            raise ValueError("model must be fitted")
        return np.asarray(self.booster_.predict(x_array), dtype=np.float64).reshape(-1)

    def model_to_string(self) -> str | None:
        """Return native LightGBM model text, or ``None`` for a constant fit.

        Returns:
            Booster text for a tree model, or ``None`` when fitting produced a constant model.

        Raises:
            ValueError: If the estimator has not been fitted.
        """
        if self.constant_prob_ is not None:
            return None
        if self.booster_ is None:
            raise ValueError("model must be fitted")
        return str(self.booster_.model_to_string())

    @classmethod
    def from_model_string(
        cls, model_string: str | None, *, constant_prob: float | None = None
    ) -> LightGBMBinaryClassifier:
        """Reconstruct a model from native text or checked constant state.

        Args:
            model_string: Native LightGBM text, or ``None`` for a constant model.
            constant_prob: Constant probability required when ``model_string`` is ``None``.

        Returns:
            An estimator restored from the supplied model state.

        Raises:
            ValueError: If native text and constant state conflict or are incomplete.
        """
        model = cls()
        if model_string is None:
            if (
                constant_prob is None
                or not np.isfinite(constant_prob)
                or not 0.0 <= constant_prob <= 1.0
            ):
                raise ValueError("constant model requires a finite probability in [0, 1]")
            model.constant_prob_ = float(constant_prob)
            return model
        if constant_prob is not None or not model_string.strip():
            raise ValueError("native model string conflicts with constant model state")
        import lightgbm

        model.booster_ = lightgbm.Booster(model_str=model_string)
        model.n_features_ = int(model.booster_.num_feature())
        return model


def export_logistic_inference_bundle(
    model: WeightedLogisticRegression,
    calibrator: PlattCalibrator,
    threshold: float,
    *,
    feature_names: Sequence[str],
    dataset_id: str,
    dataset_sha256: str,
    config_sha256: str,
) -> bytes:
    """Export a deterministic, JSON-only fitted logistic inference bundle.

    The bundle intentionally supports the repository's native logistic model
    only; arbitrary estimator objects are never pickled or executed on load.

    Args:
        model: Fitted native weighted logistic regression model.
        calibrator: Frozen Platt calibrator fitted on development data.
        threshold: Frozen decision threshold in the inclusive range [0, 1].
        feature_names: Ordered names matching the fitted model's input columns.
        dataset_id: Registered identity of the source dataset.
        dataset_sha256: Lowercase SHA-256 digest of the dataset content.
        config_sha256: Lowercase SHA-256 digest of the training configuration.

    Returns:
        Deterministic UTF-8 JSON bytes containing the inference state and its
        content digest.

    Raises:
        ValueError: If model state, threshold, feature schema, or identities
            are incomplete or invalid.
    """
    if model.standardizer_ is None or model.coef_ is None:
        raise ValueError("model must be fitted")
    names = tuple(feature_names)
    if not names or len(names) != len(model.coef_) or any(not name for name in names):
        raise ValueError("feature_names must be non-empty and match fitted feature count")
    if (
        len(set(names)) != len(names)
        or any(not isinstance(n, str) or not n for n in names)
        or not dataset_id
        or not re.fullmatch(r"[0-9a-f]{64}", dataset_sha256)
        or not re.fullmatch(r"[0-9a-f]{64}", config_sha256)
    ):
        raise ValueError("bundle identities must be complete and feature names unique")
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be finite and in [0, 1]")
    payload = {
        "format": "qrl.supervised.logistic.v1",
        "feature_names": names,
        "dataset_id": dataset_id,
        "dataset_sha256": dataset_sha256,
        "config_sha256": config_sha256,
        "mean": model.standardizer_.mean.tolist(),
        "scale": model.standardizer_.scale.tolist(),
        "coef": model.coef_.tolist(),
        "intercept": model.intercept_,
        "constant_prob": model.constant_prob_,
        "calibrator": {
            "slope": calibrator.slope,
            "intercept": calibrator.intercept,
            "fallback_identity": calibrator.fallback_identity,
        },
        "threshold": threshold,
    }
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    envelope = {"payload": payload, "sha256": hashlib.sha256(body).hexdigest()}
    return json.dumps(envelope, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def load_logistic_inference_bundle(
    data: bytes,
    *,
    feature_names: Sequence[str],
    dataset_id: str,
    dataset_sha256: str,
    config_sha256: str,
) -> tuple[WeightedLogisticRegression, PlattCalibrator, float]:
    """Validate and load an exported native logistic inference bundle.

    Args:
        data: UTF-8 JSON bytes produced by :func:`export_logistic_inference_bundle`.
        feature_names: Expected ordered feature names for the caller's input.
        dataset_id: Expected registered identity of the source dataset.
        dataset_sha256: Expected lowercase SHA-256 digest of dataset content.
        config_sha256: Expected lowercase SHA-256 digest of the training config.

    Returns:
        A tuple of the reconstructed fitted logistic model, Platt calibrator,
        and frozen probability threshold.

    Raises:
        ValueError: If the digest, schema, feature order, dataset/config
            identity, or fitted state is invalid.
    """
    try:
        envelope = json.loads(data)
        if set(envelope) != {"payload", "sha256"}:
            raise ValueError("invalid bundle envelope fields")
        payload = envelope["payload"]
        expected = {
            "format",
            "feature_names",
            "dataset_id",
            "dataset_sha256",
            "config_sha256",
            "mean",
            "scale",
            "coef",
            "intercept",
            "constant_prob",
            "calibrator",
            "threshold",
        }
        if not isinstance(payload, dict) or set(payload) != expected:
            raise ValueError("invalid bundle payload fields")
        body = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if envelope["sha256"] != hashlib.sha256(body).hexdigest():
            raise ValueError("bundle content hash mismatch")
        if payload["format"] != "qrl.supervised.logistic.v1":
            raise ValueError("unsupported supervised bundle format")
        if (
            not isinstance(payload["feature_names"], list)
            or any(not isinstance(n, str) or not n for n in payload["feature_names"])
            or tuple(payload["feature_names"]) != tuple(feature_names)
            or payload["dataset_id"] != dataset_id
            or payload["dataset_sha256"] != dataset_sha256
            or payload["config_sha256"] != config_sha256
            or not re.fullmatch(r"[0-9a-f]{64}", payload["dataset_sha256"])
            or not re.fullmatch(r"[0-9a-f]{64}", payload["config_sha256"])
        ):
            raise ValueError("supervised bundle identity or feature order mismatch")
        mean = np.asarray(payload["mean"], dtype=np.float64)
        scale = np.asarray(payload["scale"], dtype=np.float64)
        coef = np.asarray(payload["coef"], dtype=np.float64)
        if mean.ndim != 1 or scale.shape != mean.shape or coef.shape != mean.shape:
            raise ValueError("invalid fitted feature dimensions")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError("invalid fitted standardizer")
        if not np.all(np.isfinite(coef)) or not math.isfinite(payload["intercept"]):
            raise ValueError("invalid fitted model values")
        cal_data = payload["calibrator"]
        if set(cal_data) != {"slope", "intercept", "fallback_identity"}:
            raise ValueError("invalid calibrator fields")
        if (
            type(cal_data["fallback_identity"]) is not bool
            or not math.isfinite(cal_data["slope"])
            or not math.isfinite(cal_data["intercept"])
        ):
            raise ValueError("invalid calibrator values")
        if cal_data["fallback_identity"]:
            if cal_data["slope"] != 1.0 or cal_data["intercept"] != 0.0:
                raise ValueError("identity fallback calibrator must use identity parameters")
        elif cal_data["slope"] <= 0.0:
            raise ValueError("non-fallback calibrator slope must be positive")
        constant_prob = payload["constant_prob"]
        if constant_prob is not None and (
            not math.isfinite(constant_prob) or not 0.0 <= constant_prob <= 1.0
        ):
            raise ValueError("invalid constant probability")
        cal = PlattCalibrator(
            float(cal_data["slope"]), float(cal_data["intercept"]), cal_data["fallback_identity"]
        )
        threshold = float(payload["threshold"])
        if not 0.0 <= threshold <= 1.0 or not math.isfinite(threshold):
            raise ValueError("invalid frozen threshold")
        model = WeightedLogisticRegression()
        model.standardizer_ = TrainOnlyStandardizer(mean, scale)
        model.coef_ = coef
        model.intercept_ = float(payload["intercept"])
        model.constant_prob_ = constant_prob
        return model, cal, threshold
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid supervised inference bundle") from exc


def export_lightgbm_inference_bundle(
    model: LightGBMBinaryClassifier,
    calibrator: PlattCalibrator,
    threshold: float,
    *,
    feature_names: Sequence[str],
    dataset_id: str,
    dataset_sha256: str,
    config_sha256: str,
) -> bytes:
    """Export native LightGBM model text and frozen inference metadata as JSON.

    Args:
        model: Fitted LightGBM classifier, including its constant-model state if applicable.
        calibrator: Development-fitted probability calibrator.
        threshold: Frozen development decision threshold in ``[0, 1]``.
        feature_names: Unique ordered names corresponding to the model's training columns.
        dataset_id: Registered dataset identity.
        dataset_sha256: Content digest for the dataset used to fit the model.
        config_sha256: Content digest for the resolved model configuration.

    Returns:
        Deterministically encoded JSON bytes with an envelope content digest.

    Raises:
        ValueError: If the model, feature list, identity digests, or threshold is invalid.
    """
    names = tuple(feature_names)
    if model.n_features_ is None or len(names) != model.n_features_:
        raise ValueError("feature_names must match fitted LightGBM feature count")
    if (
        not names
        or len(set(names)) != len(names)
        or any(not isinstance(name, str) or not name for name in names)
        or not dataset_id
        or not re.fullmatch(r"[0-9a-f]{64}", dataset_sha256)
        or not re.fullmatch(r"[0-9a-f]{64}", config_sha256)
    ):
        raise ValueError("bundle identities must be complete and feature names unique")
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be finite and in [0, 1]")
    payload = {
        "format": "qrl.supervised.lightgbm.v1",
        "feature_names": names,
        "dataset_id": dataset_id,
        "dataset_sha256": dataset_sha256,
        "config_sha256": config_sha256,
        "model_string": model.model_to_string(),
        "constant_prob": model.constant_prob_,
        "calibrator": {
            "slope": calibrator.slope,
            "intercept": calibrator.intercept,
            "fallback_identity": calibrator.fallback_identity,
        },
        "threshold": threshold,
    }
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    envelope = {"payload": payload, "sha256": hashlib.sha256(body).hexdigest()}
    return json.dumps(envelope, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def load_lightgbm_inference_bundle(
    data: bytes,
    *,
    feature_names: Sequence[str],
    dataset_id: str,
    dataset_sha256: str,
    config_sha256: str,
) -> tuple[LightGBMBinaryClassifier, PlattCalibrator, float]:
    """Validate and load a safe native-LightGBM inference bundle.

    Args:
        data: Serialized JSON bytes produced by ``export_lightgbm_inference_bundle``.
        feature_names: Expected ordered feature names for this inference caller.
        dataset_id: Expected registered dataset identity.
        dataset_sha256: Expected dataset content digest.
        config_sha256: Expected resolved model-configuration digest.

    Returns:
        The restored estimator, calibrator, and frozen decision threshold.

    Raises:
        ValueError: If the bundle is malformed, has a bad digest, or fails identity checks.
    """
    try:
        envelope = json.loads(data)
        if not isinstance(envelope, dict) or set(envelope) != {"payload", "sha256"}:
            raise ValueError("invalid bundle envelope fields")
        payload = envelope["payload"]
        expected = {
            "format",
            "feature_names",
            "dataset_id",
            "dataset_sha256",
            "config_sha256",
            "model_string",
            "constant_prob",
            "calibrator",
            "threshold",
        }
        if not isinstance(payload, dict) or set(payload) != expected:
            raise ValueError("invalid bundle payload fields")
        body = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if envelope["sha256"] != hashlib.sha256(body).hexdigest():
            raise ValueError("bundle content hash mismatch")
        names = payload["feature_names"]
        if (
            payload["format"] != "qrl.supervised.lightgbm.v1"
            or not isinstance(names, list)
            or tuple(names) != tuple(feature_names)
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)
            or payload["dataset_id"] != dataset_id
            or payload["dataset_sha256"] != dataset_sha256
            or payload["config_sha256"] != config_sha256
            or not re.fullmatch(r"[0-9a-f]{64}", payload["dataset_sha256"])
            or not re.fullmatch(r"[0-9a-f]{64}", payload["config_sha256"])
        ):
            raise ValueError("supervised bundle identity or feature order mismatch")
        cal_data = payload["calibrator"]
        if not isinstance(cal_data, dict) or set(cal_data) != {
            "slope",
            "intercept",
            "fallback_identity",
        }:
            raise ValueError("invalid calibrator fields")
        slope = float(cal_data["slope"])
        intercept = float(cal_data["intercept"])
        if (
            type(cal_data["fallback_identity"]) is not bool
            or not math.isfinite(slope)
            or not math.isfinite(intercept)
            or (cal_data["fallback_identity"] and (slope != 1.0 or intercept != 0.0))
            or (not cal_data["fallback_identity"] and slope <= 0.0)
        ):
            raise ValueError("invalid calibrator values")
        threshold = float(payload["threshold"])
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("invalid frozen threshold")
        model_string = payload["model_string"]
        constant_prob = payload["constant_prob"]
        if model_string is not None and not isinstance(model_string, str):
            raise ValueError("invalid native model string")
        model = LightGBMBinaryClassifier.from_model_string(
            model_string,
            constant_prob=None if constant_prob is None else float(constant_prob),
        )
        if model_string is None:
            model.n_features_ = len(names)
        if model.n_features_ != len(names):
            raise ValueError("native model feature count mismatch")
        calibrator = PlattCalibrator(slope, intercept, cal_data["fallback_identity"])
        return model, calibrator, threshold
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid LightGBM inference bundle") from exc


def _sigmoid(logits: FloatArray) -> FloatArray:
    """Numerically stable logistic sigmoid.

    Args:
        logits: Input log-odds array.

    Returns:
        Probability array in ``(0, 1)``.
    """
    clipped = np.clip(logits, -35.0, 35.0)
    return np.asarray(1.0 / (1.0 + np.exp(-clipped)), dtype=np.float64)


def _logit(probs: FloatArray, eps: float = 1e-6) -> FloatArray:
    """Numerically safe logit transform.

    Args:
        probs: Input probability array.
        eps: Clipping floor/ceiling margin.

    Returns:
        Log-odds array.
    """
    p = np.clip(probs, eps, 1.0 - eps)
    return np.asarray(np.log(p / (1.0 - p)), dtype=np.float64)


def _validate_xyw(
    x: NDArray[Any],
    y: NDArray[Any],
    sample_weight: NDArray[Any] | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Validate and coerce feature matrix, binary targets, and nonnegative weights.

    Args:
        x: Feature matrix of shape ``(n_samples, n_features)``.
        y: Binary target vector of ``0`` and ``1``.
        sample_weight: Optional nonnegative sample weights.

    Returns:
        Tuple of ``(x_arr, y_arr, w_arr)`` float64 arrays.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 2 or x_arr.shape[0] == 0:
        raise ValueError("x must be a non-empty 2D array")
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    if y_arr.shape[0] != x_arr.shape[0]:
        raise ValueError("y length must match x rows")
    if not np.all(np.isin(y_arr, (0.0, 1.0))):
        raise ValueError("y must contain binary values 0 and 1")
    if sample_weight is None:
        w_arr = np.ones(x_arr.shape[0], dtype=np.float64)
    else:
        w_arr = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        if w_arr.shape[0] != x_arr.shape[0]:
            raise ValueError("sample_weight length must match x rows")
        if np.any(~np.isfinite(w_arr)) or np.any(w_arr < 0.0):
            raise ValueError("sample_weight must be finite and nonnegative")
    if float(np.sum(w_arr)) <= 0.0:
        raise ValueError("sample_weight sum must be positive")
    x_clean = np.nan_to_num(x_arr, nan=0.0, posinf=0.0, neginf=0.0)
    return x_clean, y_arr, w_arr


@dataclass(frozen=True, slots=True)
class TrainOnlyStandardizer:
    """Train-only feature standardizer with zero-scale and NaN protection."""

    mean: FloatArray
    scale: FloatArray

    @classmethod
    def fit(
        cls, x: NDArray[Any], sample_weight: NDArray[Any] | None = None
    ) -> TrainOnlyStandardizer:
        """Fit mean and standard deviation exclusively on training features.

        Args:
            x: Training feature matrix.
            sample_weight: Optional nonnegative sample weights.

        Returns:
            Fitted ``TrainOnlyStandardizer`` instance.

        Raises:
            ValueError: If ``x`` is empty or not two-dimensional, or the sample weights sum to zero
                or less.
        """
        x_arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if x_arr.ndim != 2 or x_arr.shape[0] == 0:
            raise ValueError("x must be a non-empty 2D array")
        if sample_weight is None:
            mean = np.mean(x_arr, axis=0)
            var = np.var(x_arr, axis=0)
        else:
            w = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
            w_sum = float(np.sum(w))
            if w_sum <= 0.0:
                raise ValueError("sample_weight sum must be positive")
            w_norm = w / w_sum
            mean = np.sum(x_arr * w_norm[:, None], axis=0)
            var = np.sum(((x_arr - mean[None, :]) ** 2) * w_norm[:, None], axis=0)
        scale = np.sqrt(np.maximum(var, 0.0))
        scale = np.where((~np.isfinite(scale)) | (scale < 1e-8), 1.0, scale)
        mean = np.where(~np.isfinite(mean), 0.0, mean)
        return cls(
            mean=np.asarray(mean, dtype=np.float64), scale=np.asarray(scale, dtype=np.float64)
        )

    def transform(self, x: NDArray[Any]) -> FloatArray:
        """Apply frozen training statistics to features.

        Args:
            x: Feature matrix to standardize.

        Returns:
            Clipped standardized feature matrix.
        """
        x_arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        return np.asarray(
            np.clip((x_arr - self.mean[None, :]) / self.scale[None, :], -10.0, 10.0),
            dtype=np.float64,
        )


@dataclass(slots=True)
class WeightedLogisticRegression:
    """Weighted L2-regularized binary logistic regression trained by damped Newton-IRLS."""

    reg_lambda: float = 1.0
    max_iter: int = 100
    tol: float = 1e-7
    standardizer_: TrainOnlyStandardizer | None = field(default=None, init=False)
    coef_: FloatArray | None = field(default=None, init=False)
    intercept_: float = field(default=0.0, init=False)
    constant_prob_: float | None = field(default=None, init=False)

    def fit(
        self,
        x: NDArray[Any],
        y: NDArray[Any],
        sample_weight: NDArray[Any] | None = None,
    ) -> WeightedLogisticRegression:
        """Fit model weights using training rows only.

        Args:
            x: Training feature matrix.
            y: Binary training target vector.
            sample_weight: Optional nonnegative sample weights.

        Returns:
            Fitted ``WeightedLogisticRegression`` instance.

        Raises:
            ValueError: If ``reg_lambda`` is not finite and positive.
        """
        x_arr, y_arr, w_arr = _validate_xyw(x, y, sample_weight)
        if self.reg_lambda <= 0.0 or not math.isfinite(self.reg_lambda):
            raise ValueError("reg_lambda must be finite and positive")
        self.standardizer_ = TrainOnlyStandardizer.fit(x_arr, w_arr)
        z = self.standardizer_.transform(x_arr)
        w_sum = float(np.sum(w_arr))
        w_norm = w_arr / w_sum

        pos_rate = float(np.sum(w_norm * y_arr))
        if pos_rate <= 1e-9 or pos_rate >= 1.0 - 1e-9:
            self.constant_prob_ = float(np.clip(pos_rate, 1e-6, 1.0 - 1e-6))
            self.coef_ = np.zeros(z.shape[1], dtype=np.float64)
            self.intercept_ = float(math.log(self.constant_prob_ / (1.0 - self.constant_prob_)))
            return self

        self.constant_prob_ = None
        n_samples, n_features = z.shape
        design = np.column_stack([np.ones(n_samples, dtype=np.float64), z])
        theta = np.zeros(n_features + 1, dtype=np.float64)
        theta[0] = math.log(pos_rate / (1.0 - pos_rate))
        penalty_diag = np.zeros(n_features + 1, dtype=np.float64)
        penalty_diag[1:] = float(self.reg_lambda) / float(n_samples)
        eye = np.eye(n_features + 1, dtype=np.float64)

        for _ in range(self.max_iter):
            logits = design @ theta
            probs = _sigmoid(logits)
            grad = design.T @ (w_norm * (probs - y_arr)) + penalty_diag * theta
            hess_weights = w_norm * np.maximum(probs * (1.0 - probs), 1e-7)
            hess = (design * hess_weights[:, None]).T @ design + np.diag(penalty_diag) + 1e-8 * eye
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(hess, grad, rcond=None)[0]
            step_arr = np.asarray(step, dtype=np.float64)
            theta -= step_arr
            if float(np.max(np.abs(step_arr))) < self.tol:
                break

        self.intercept_ = float(theta[0])
        self.coef_ = np.asarray(theta[1:], dtype=np.float64)
        return self

    def predict_proba(self, x: NDArray[Any]) -> FloatArray:
        """Predict positive-class probability for each row.

        Args:
            x: Input feature matrix.

        Returns:
            Predicted positive-class probabilities.

        Raises:
            RuntimeError: If the model has not been fitted.
        """
        if self.standardizer_ is None or self.coef_ is None:
            raise RuntimeError("WeightedLogisticRegression must be fitted before predict_proba")
        if self.constant_prob_ is not None:
            return np.full(np.asarray(x).shape[0], self.constant_prob_, dtype=np.float64)
        z = self.standardizer_.transform(x)
        logits = self.intercept_ + z @ self.coef_
        return _sigmoid(logits)


@dataclass(slots=True)
class _TreeNode:
    """Binary regression tree node for GBDT additive log-odds steps."""

    value: float
    feature_idx: int = -1
    threshold: float = 0.0
    left: _TreeNode | None = None
    right: _TreeNode | None = None

    def predict_row(self, row: FloatArray) -> float:
        """Traverse tree for a single feature vector.

        Args:
            row: Feature vector for one sample.

        Returns:
            Leaf prediction value.
        """
        node: _TreeNode = self
        while node.feature_idx >= 0 and node.left is not None and node.right is not None:
            next_node = node.left if row[node.feature_idx] <= node.threshold else node.right
            assert next_node is not None
            node = next_node
        return node.value

    def predict_batch(self, x: FloatArray) -> FloatArray:
        """Predict leaf values for a feature matrix.

        Args:
            x: Input feature matrix.

        Returns:
            Array of leaf prediction values.
        """
        if self.feature_idx < 0 or self.left is None or self.right is None:
            return np.full(x.shape[0], self.value, dtype=np.float64)
        mask = x[:, self.feature_idx] <= self.threshold
        out = np.empty(x.shape[0], dtype=np.float64)
        if np.any(mask):
            out[mask] = self.left.predict_batch(x[mask])
        if np.any(~mask):
            out[~mask] = self.right.predict_batch(x[~mask])
        return out


@dataclass(slots=True)
class WeightedGBDTClassifier:
    """Weighted Gradient-Boosted Decision Trees for binary log-loss."""

    n_estimators: int = 60
    learning_rate: float = 0.08
    max_depth: int = 3
    min_samples_leaf: int = 20
    l2_reg: float = 5.0
    subsample: float = 0.8
    colsample: float = 0.8
    max_bins: int = 64
    seed: int = 42
    base_score_: float = field(default=0.0, init=False)
    trees_: list[_TreeNode] = field(default_factory=list, init=False)
    constant_prob_: float | None = field(default=None, init=False)

    def _fit_tree(
        self,
        x: FloatArray,
        grad: FloatArray,
        hess: FloatArray,
        thresholds: list[FloatArray],
        feature_subset: IntArray,
        indices: IntArray,
        depth: int,
    ) -> _TreeNode:
        """Recursively fit a single gradient-boosted decision tree node.

        Args:
            x: Training feature matrix.
            grad: First-order loss gradients.
            hess: Second-order loss Hessians.
            thresholds: Candidate split thresholds per feature.
            feature_subset: Feature indices eligible for splitting.
            indices: Row indices reaching this node.
            depth: Current tree depth.

        Returns:
            Fitted ``_TreeNode``.
        """
        g_sum = float(np.sum(grad[indices]))
        h_sum = float(np.sum(hess[indices]))
        leaf_value = -g_sum / (h_sum + self.l2_reg) if h_sum + self.l2_reg > 0.0 else 0.0
        if depth >= self.max_depth or len(indices) < 2 * self.min_samples_leaf:
            return _TreeNode(value=leaf_value)

        parent_gain = (g_sum * g_sum) / (h_sum + self.l2_reg) if h_sum + self.l2_reg > 0.0 else 0.0
        best_gain = 1e-9
        best_feat = -1
        best_thresh = 0.0

        for feat_idx in feature_subset:
            cands = thresholds[int(feat_idx)]
            if len(cands) == 0:
                continue
            vals = x[indices, int(feat_idx)]
            g_vals = grad[indices]
            h_vals = hess[indices]
            bin_ids = np.searchsorted(cands, vals, side="right")
            n_bins = len(cands) + 1
            bin_g = np.bincount(bin_ids, weights=g_vals, minlength=n_bins)
            bin_h = np.bincount(bin_ids, weights=h_vals, minlength=n_bins)
            bin_c = np.bincount(bin_ids, minlength=n_bins)

            cum_g = np.cumsum(bin_g[:-1])
            cum_h = np.cumsum(bin_h[:-1])
            cum_c = np.cumsum(bin_c[:-1])
            right_g = g_sum - cum_g
            right_h = h_sum - cum_h
            right_c = len(indices) - cum_c

            valid = (cum_c >= self.min_samples_leaf) & (right_c >= self.min_samples_leaf)
            if not np.any(valid):
                continue
            gain = (
                (cum_g**2) / (cum_h + self.l2_reg)
                + (right_g**2) / (right_h + self.l2_reg)
                - parent_gain
            )
            gain = np.where(valid, gain, -1.0)
            local_best = int(np.argmax(gain))
            if gain[local_best] > best_gain:
                best_gain = float(gain[local_best])
                best_feat = int(feat_idx)
                best_thresh = float(cands[local_best])

        if best_feat < 0:
            return _TreeNode(value=leaf_value)

        left_mask = x[indices, best_feat] <= best_thresh
        left_idx = indices[left_mask]
        right_idx = indices[~left_mask]
        if len(left_idx) < self.min_samples_leaf or len(right_idx) < self.min_samples_leaf:
            return _TreeNode(value=leaf_value)
        return _TreeNode(
            value=leaf_value,
            feature_idx=best_feat,
            threshold=best_thresh,
            left=self._fit_tree(x, grad, hess, thresholds, feature_subset, left_idx, depth + 1),
            right=self._fit_tree(x, grad, hess, thresholds, feature_subset, right_idx, depth + 1),
        )

    def fit(
        self,
        x: NDArray[Any],
        y: NDArray[Any],
        sample_weight: NDArray[Any] | None = None,
    ) -> WeightedGBDTClassifier:
        """Fit weighted GBDT trees strictly on training rows.

        Args:
            x: Training feature matrix.
            y: Binary training target vector.
            sample_weight: Optional nonnegative sample weights.

        Returns:
            Fitted ``WeightedGBDTClassifier`` instance.
        """
        x_arr, y_arr, w_arr = _validate_xyw(x, y, sample_weight)
        n_samples, n_features = x_arr.shape
        pos_rate = float(np.sum(w_arr * y_arr) / np.sum(w_arr))
        if pos_rate <= 1e-9 or pos_rate >= 1.0 - 1e-9:
            self.constant_prob_ = float(np.clip(pos_rate, 1e-6, 1.0 - 1e-6))
            self.base_score_ = float(math.log(self.constant_prob_ / (1.0 - self.constant_prob_)))
            self.trees_ = []
            return self

        self.constant_prob_ = None
        self.base_score_ = float(math.log(pos_rate / (1.0 - pos_rate)))
        self.trees_ = []

        def _log_loss_steps(scores: FloatArray, w_scaled: FloatArray) -> tuple[Any, Any]:
            """Return the gradient and Hessian of the weighted log loss.

            Args:
                scores: Current logits.
                w_scaled: Sample weights with mean 1.

            Returns:
                Gradient and Hessian of each row.
            """
            probs = _sigmoid(scores)
            return w_scaled * (probs - y_arr), w_scaled * np.maximum(probs * (1.0 - probs), 1e-6)

        self._boost(x_arr, w_arr, _log_loss_steps)
        return self

    def _boost(
        self,
        x_arr: FloatArray,
        w_arr: FloatArray,
        steps: Callable[[FloatArray, FloatArray], tuple[FloatArray, FloatArray]],
    ) -> None:
        """Add trees to ``base_score_``.

        Args:
            x_arr: Training feature matrix.
            w_arr: Sample weights.
            steps: Returns the gradient and Hessian for the current scores and scaled weights.
        """
        n_samples, n_features = x_arr.shape
        # Normalize average weight to 1.0 for stable regularization scale.
        w_scaled = w_arr * (float(n_samples) / float(np.sum(w_arr)))
        quantile_grid = np.linspace(0.02, 0.98, max(2, min(self.max_bins, n_samples)))
        thresholds: list[FloatArray] = []
        for j in range(n_features):
            col = x_arr[:, j]
            qs = np.unique(np.quantile(col, quantile_grid))
            if len(qs) > 1:
                mids = 0.5 * (qs[:-1] + qs[1:])
                thresholds.append(np.asarray(np.unique(mids), dtype=np.float64))
            else:
                thresholds.append(np.asarray([], dtype=np.float64))

        rng = np.random.default_rng(self.seed)
        logits = np.full(n_samples, self.base_score_, dtype=np.float64)
        row_count = max(1, min(n_samples, int(round(self.subsample * n_samples))))
        col_count = max(1, min(n_features, int(round(self.colsample * n_features))))
        all_indices = np.arange(n_samples, dtype=np.int64)
        all_features = np.arange(n_features, dtype=np.int64)

        for _ in range(self.n_estimators):
            grad, hess = steps(logits, w_scaled)
            sub_rows = (
                all_indices
                if row_count == n_samples
                else np.sort(rng.choice(all_indices, size=row_count, replace=False))
            )
            sub_cols = (
                all_features
                if col_count == n_features
                else np.sort(rng.choice(all_features, size=col_count, replace=False))
            )
            tree = self._fit_tree(x_arr, grad, hess, thresholds, sub_cols, sub_rows, depth=0)
            self.trees_.append(tree)
            logits += self.learning_rate * tree.predict_batch(x_arr)

    def predict_proba(self, x: NDArray[Any]) -> FloatArray:
        """Predict positive-class probability for each row.

        Args:
            x: Input feature matrix.

        Returns:
            Predicted positive-class probabilities.
        """
        x_arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if self.constant_prob_ is not None:
            return np.full(x_arr.shape[0], self.constant_prob_, dtype=np.float64)
        logits = np.full(x_arr.shape[0], self.base_score_, dtype=np.float64)
        for tree in self.trees_:
            logits += self.learning_rate * tree.predict_batch(x_arr)
        return _sigmoid(logits)


@dataclass(slots=True)
class WeightedMLPClassifier:
    """Weighted feed-forward binary classifier on train-only standardized features."""

    hidden: tuple[int, ...] = (64, 64)
    weight_decay: float = 1e-3
    learning_rate: float = 1e-3
    epochs: int = 10
    batch_size: int = 512
    seed: int = 42
    standardizer_: TrainOnlyStandardizer | None = field(default=None, init=False)
    network_: Any = field(default=None, init=False)
    constant_prob_: float | None = field(default=None, init=False)

    def fit(
        self,
        x: NDArray[Any],
        y: NDArray[Any],
        sample_weight: NDArray[Any] | None = None,
    ) -> WeightedMLPClassifier:
        """Fit the network strictly on training rows.

        Args:
            x: Training feature matrix.
            y: Binary targets.
            sample_weight: Optional nonnegative sample weights.

        Returns:
            The fitted classifier. A single-class target gives a constant probability.
        """
        import torch

        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        w_arr = (
            np.ones_like(y_arr)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        )
        self.standardizer_ = TrainOnlyStandardizer.fit(x, sample_weight=w_arr)
        if len(np.unique(y_arr)) < 2:
            self.constant_prob_ = float(y_arr[0])
            return self
        self.constant_prob_ = None
        inputs = torch.as_tensor(self.standardizer_.transform(x), dtype=torch.float32)
        targets = torch.as_tensor(y_arr, dtype=torch.float32)
        weights = torch.as_tensor(w_arr / w_arr.mean(), dtype=torch.float32)
        self._train(inputs, targets, weights, torch.nn.BCEWithLogitsLoss(reduction="none"))
        return self

    def _train(self, inputs: Any, targets: Any, weights: Any, loss_fn: Any) -> None:
        """Train ``network_`` with AdamW on weighted mini-batches.

        Args:
            inputs: Standardized feature tensor.
            targets: Target tensor.
            weights: Sample weights with mean 1.
            loss_fn: Unreduced torch loss.
        """
        import torch

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            layers: list[Any] = []
            width = int(inputs.shape[1])
            for units in self.hidden:
                layers += [torch.nn.Linear(width, units), torch.nn.ReLU()]
                width = units
            network = torch.nn.Sequential(*layers, torch.nn.Linear(width, 1))
            optimizer = torch.optim.AdamW(
                network.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
            )
            for _ in range(self.epochs):
                order = torch.randperm(len(targets))
                for start in range(0, len(targets), self.batch_size):
                    batch = order[start : start + self.batch_size]
                    optimizer.zero_grad()
                    loss = loss_fn(network(inputs[batch]).squeeze(1), targets[batch])
                    (loss * weights[batch]).mean().backward()
                    optimizer.step()
        self.network_ = network.eval()

    def predict_proba(self, x: NDArray[Any]) -> FloatArray:
        """Return the probability of the positive class for each row.

        Args:
            x: Feature matrix.

        Returns:
            One probability per row.

        Raises:
            ValueError: If the classifier has not been fitted.
        """
        if self.standardizer_ is None:
            raise ValueError("classifier is not fitted")
        if self.constant_prob_ is not None:
            return np.full(len(x), self.constant_prob_, dtype=np.float64)
        import torch

        inputs = torch.as_tensor(self.standardizer_.transform(x), dtype=torch.float32)
        with torch.no_grad():
            logits = self.network_(inputs).squeeze(1)
        return np.asarray(torch.sigmoid(logits).numpy(), dtype=np.float64)


SupervisedClassifier = (
    WeightedLogisticRegression
    | WeightedGBDTClassifier
    | WeightedMLPClassifier
    | LightGBMBinaryClassifier
)


def _clipped_targets(y: NDArray[Any]) -> FloatArray:
    """Clip a heavy-tailed target to its 1st and 99th percentile.

    Args:
        y: Continuous target values.

    Returns:
        The clipped values as a flat array.
    """
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    low, high = np.quantile(y_arr, [0.01, 0.99])
    return np.asarray(np.clip(y_arr, low, high), dtype=np.float64)


@dataclass(slots=True)
class WeightedRidgeRegression:
    """Weighted L2-regularized least squares on train-only standardized features."""

    reg_lambda: float = 1.0
    standardizer_: TrainOnlyStandardizer | None = field(default=None, init=False)
    coef_: FloatArray | None = field(default=None, init=False)
    intercept_: float = field(default=0.0, init=False)

    def fit(
        self, x: NDArray[Any], y: NDArray[Any], sample_weight: NDArray[Any]
    ) -> WeightedRidgeRegression:
        """Solve the penalized normal equations on training rows only.

        Args:
            x: Training feature matrix.
            y: Continuous target, clipped to its 1st and 99th percentile before fitting.
            sample_weight: Nonnegative sample weights.

        Returns:
            The fitted regressor.
        """
        w = np.asarray(sample_weight, dtype=np.float64)
        w = w / w.sum()
        self.standardizer_ = TrainOnlyStandardizer.fit(x, w)
        z = self.standardizer_.transform(x)
        target = _clipped_targets(y)
        # Standardized columns have weighted mean zero, so the intercept is the target mean.
        self.intercept_ = float(w @ target)
        gram = (z * w[:, None]).T @ z
        gram[np.diag_indices_from(gram)] += self.reg_lambda / len(target)
        self.coef_ = np.linalg.solve(gram, z.T @ (w * (target - self.intercept_)))
        return self

    def predict(self, x: NDArray[Any]) -> FloatArray:
        """Predict the expected target for each row.

        Args:
            x: Feature matrix.

        Returns:
            One prediction per row.
        """
        if self.standardizer_ is None or self.coef_ is None:
            raise ValueError("regressor is not fitted")
        return np.asarray(
            self.intercept_ + self.standardizer_.transform(x) @ self.coef_, dtype=np.float64
        )


@dataclass(slots=True)
class WeightedGBDTRegressor(WeightedGBDTClassifier):
    """Weighted gradient-boosted trees for squared error."""

    def fit(
        self, x: NDArray[Any], y: NDArray[Any], sample_weight: NDArray[Any] | None = None
    ) -> WeightedGBDTRegressor:
        """Fit trees to the clipped target on training rows only.

        Args:
            x: Training feature matrix.
            y: Continuous target, clipped to its 1st and 99th percentile before fitting.
            sample_weight: Nonnegative sample weights; ``None`` weights all rows equally.

        Returns:
            The fitted regressor.
        """
        x_arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        target = _clipped_targets(y)
        w_arr = (
            np.ones_like(target)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float64)
        )
        self.base_score_ = float(np.average(target, weights=w_arr))
        self.trees_ = []
        self._boost(x_arr, w_arr, lambda scores, w: (w * (scores - target), w))
        return self

    def predict(self, x: NDArray[Any]) -> FloatArray:
        """Predict the expected target for each row.

        Args:
            x: Feature matrix.

        Returns:
            One prediction per row.
        """
        x_arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        out = np.full(x_arr.shape[0], self.base_score_, dtype=np.float64)
        for tree in self.trees_:
            out += self.learning_rate * tree.predict_batch(x_arr)
        return out


@dataclass(slots=True)
class WeightedMLPRegressor(WeightedMLPClassifier):
    """Weighted feed-forward regressor with squared error."""

    def fit(
        self, x: NDArray[Any], y: NDArray[Any], sample_weight: NDArray[Any] | None = None
    ) -> WeightedMLPRegressor:
        """Fit the network to the clipped target on training rows only.

        Args:
            x: Training feature matrix.
            y: Continuous target, clipped to its 1st and 99th percentile before fitting.
            sample_weight: Nonnegative sample weights; ``None`` weights all rows equally.

        Returns:
            The fitted regressor.
        """
        import torch

        target = _clipped_targets(y)
        w_arr = (
            np.ones_like(target)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float64)
        )
        self.standardizer_ = TrainOnlyStandardizer.fit(x, sample_weight=w_arr)
        self._train(
            torch.as_tensor(self.standardizer_.transform(x), dtype=torch.float32),
            torch.as_tensor(target, dtype=torch.float32),
            torch.as_tensor(w_arr / w_arr.mean(), dtype=torch.float32),
            torch.nn.MSELoss(reduction="none"),
        )
        return self

    def predict(self, x: NDArray[Any]) -> FloatArray:
        """Predict the expected target for each row.

        Args:
            x: Feature matrix.

        Returns:
            One prediction per row.
        """
        if self.standardizer_ is None:
            raise ValueError("regressor is not fitted")
        import torch

        inputs = torch.as_tensor(self.standardizer_.transform(x), dtype=torch.float32)
        with torch.no_grad():
            return np.asarray(self.network_(inputs).squeeze(1).numpy(), dtype=np.float64)


SupervisedRegressor = WeightedRidgeRegression | WeightedGBDTRegressor | WeightedMLPRegressor


@dataclass(frozen=True, slots=True)
class LinearCalibrator:
    """Map a raw regression output to expected net R; slope zero means no usable signal."""

    slope: float
    intercept: float

    @classmethod
    def fit(
        cls, pred: NDArray[Any], y: NDArray[Any], sample_weight: NDArray[Any]
    ) -> LinearCalibrator:
        """Weighted least squares of ``y`` on ``pred``, or the constant mean if not positive.

        Args:
            pred: Raw model predictions.
            y: Realized target of each prediction.
            sample_weight: Nonnegative sample weights.

        Returns:
            The fitted calibrator.
        """
        p = np.asarray(pred, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        w = np.asarray(sample_weight, dtype=np.float64)
        w = w / w.sum()
        p_mean, y_mean = float(w @ p), float(w @ y_arr)
        var = float(w @ (p - p_mean) ** 2)
        slope = float(w @ ((p - p_mean) * (y_arr - y_mean))) / var if var > 1e-12 else 0.0
        if not math.isfinite(slope) or slope <= 0.0:
            return cls(slope=0.0, intercept=y_mean)
        return cls(slope=slope, intercept=y_mean - slope * p_mean)

    def transform(self, pred: NDArray[Any]) -> FloatArray:
        """Return the expected net R for raw predictions.

        Args:
            pred: Raw model predictions.

        Returns:
            The calibrated expected net R.
        """
        return np.asarray(
            self.intercept + self.slope * np.asarray(pred, dtype=np.float64), dtype=np.float64
        )


def rolling_share_threshold(
    scores: NDArray[Any], days: NDArray[Any], share: float, window: int
) -> dict[Any, float]:
    """Give each day the score that the top ``share`` of the previous ``window`` days exceeded.

    Args:
        scores: One model score per candidate.
        days: Sortable day key of each candidate.
        share: Fraction of past candidates above the threshold.
        window: Number of previous days that form the history.

    Returns:
        Threshold per day. The first day has no history and gets infinity, so nothing trades.
    """
    s = np.asarray(scores, dtype=np.float64)
    d = np.asarray(days)
    unique = np.unique(d)
    out: dict[Any, float] = {}
    for i, day in enumerate(unique):
        past = s[np.isin(d, unique[max(0, i - window) : i])]
        out[day.item()] = float(np.quantile(past, 1.0 - share)) if past.size else float("inf")
    return out


@dataclass(frozen=True, slots=True)
class PlattCalibrator:
    """Two-parameter sigmoid probability calibration fitted on development data only."""

    slope: float = 1.0
    intercept: float = 0.0
    fallback_identity: bool = True

    @classmethod
    def fit(
        cls,
        raw_probs: NDArray[Any],
        y: NDArray[Any],
        sample_weight: NDArray[Any] | None = None,
    ) -> PlattCalibrator:
        """Fit Platt sigmoid on development probabilities with safe identity fallback.

        Args:
            raw_probs: Raw model probabilities for chronological development rows.
            y: Binary development labels aligned with ``raw_probs``.
            sample_weight: Optional nonnegative weights aligned with both arrays.

        Returns:
            Fitted sigmoid parameters, or an identity calibrator when data are insufficient.
        """
        p = np.asarray(raw_probs, dtype=np.float64).reshape(-1)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        if len(p) < 20 or len(np.unique(y_arr)) < 2:
            return cls(slope=1.0, intercept=0.0, fallback_identity=True)
        logits_in = _logit(p).reshape(-1, 1)
        lr = WeightedLogisticRegression(reg_lambda=0.05, max_iter=60)
        lr.fit(logits_in, y_arr, sample_weight=sample_weight)
        assert lr.standardizer_ is not None and lr.coef_ is not None
        slope = float(lr.coef_[0] / lr.standardizer_.scale[0])
        intercept = float(lr.intercept_ - slope * lr.standardizer_.mean[0])
        if not math.isfinite(slope) or not math.isfinite(intercept) or slope <= 0.0:
            return cls(slope=1.0, intercept=0.0, fallback_identity=True)
        return cls(slope=slope, intercept=intercept, fallback_identity=False)

    def transform(self, raw_probs: NDArray[Any]) -> FloatArray:
        """Map raw probabilities through the fitted Platt sigmoid.

        Args:
            raw_probs: Raw positive-class probabilities to calibrate.

        Returns:
            Calibrated probabilities clipped away from the endpoints.
        """
        p = np.asarray(raw_probs, dtype=np.float64).reshape(-1)
        if self.fallback_identity:
            return np.asarray(np.clip(p, 1e-6, 1.0 - 1e-6), dtype=np.float64)
        return _sigmoid(self.slope * _logit(p) + self.intercept)


def select_development_threshold(
    y_prob: NDArray[Any],
    net_r: NDArray[Any],
    *,
    sample_weight: NDArray[Any] | None = None,
    min_coverage_frac: float = 0.05,
    min_selected_count: int = 10,
) -> dict[str, Any]:
    """Choose a decision threshold using development outcomes only.

    Args:
        y_prob: Development probabilities aligned to the candidate rows.
        net_r: Realized net-R values for those rows.
        sample_weight: Optional nonnegative row weights used in mean-return scoring.
        min_coverage_frac: Minimum share of all rows eligible for threshold scoring.
        min_selected_count: Minimum number of selected rows eligible for threshold scoring.

    Returns:
        Frozen threshold, selection rule, feasibility flag, and required row count.

    Raises:
        ValueError: If probabilities and returns are empty or have different lengths.
    """
    probabilities = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    returns = np.asarray(net_r, dtype=np.float64).reshape(-1)
    if len(probabilities) != len(returns) or len(probabilities) == 0:
        raise ValueError("y_prob and net_r must be non-empty and aligned")
    weights = (
        np.ones(len(probabilities), dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64).reshape(-1)
    )
    required = min(
        len(probabilities),
        max(1, min_selected_count, int(math.ceil(min_coverage_frac * len(probabilities)))),
    )
    candidates = sorted({round(float(value), 4) for value in np.linspace(0.35, 0.75, 41)})
    best_threshold = 0.5
    best_score = -float("inf")
    found = False
    for threshold in candidates:
        selected = probabilities >= threshold
        count = int(np.sum(selected))
        selected_weight = float(np.sum(weights[selected]))
        if count < required or selected_weight <= 0.0:
            continue
        mean_return = float(np.sum(weights[selected] * returns[selected]) / selected_weight)
        score = mean_return * math.sqrt(float(count) / float(len(probabilities)))
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
            found = True
    return {
        "threshold": best_threshold,
        "selection_rule": "dev_weighted_mean_r_sqrt_coverage",
        "feasible_candidate_found": found,
        "min_required_count": required,
    }


GBDT_GRID: tuple[dict[str, Any], ...] = (
    {
        "n_estimators": 40,
        "max_depth": 2,
        "learning_rate": 0.08,
        "l2_reg": 5.0,
        "min_samples_leaf": 20,
    },
    {
        "n_estimators": 60,
        "max_depth": 3,
        "learning_rate": 0.06,
        "l2_reg": 5.0,
        "min_samples_leaf": 20,
    },
    {
        "n_estimators": 80,
        "max_depth": 3,
        "learning_rate": 0.05,
        "l2_reg": 10.0,
        "min_samples_leaf": 30,
    },
    {
        "n_estimators": 60,
        "max_depth": 4,
        "learning_rate": 0.05,
        "l2_reg": 10.0,
        "min_samples_leaf": 30,
    },
    {
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.04,
        "l2_reg": 15.0,
        "min_samples_leaf": 40,
    },
    {
        "n_estimators": 40,
        "max_depth": 2,
        "learning_rate": 0.1,
        "l2_reg": 2.0,
        "min_samples_leaf": 15,
    },
)
MLP_GRID: tuple[dict[str, Any], ...] = (
    {"hidden": [32], "weight_decay": 1e-2},
    {"hidden": [64, 64], "weight_decay": 1e-3},
    {"hidden": [64, 64], "weight_decay": 1e-2},
    {"hidden": [128, 64], "weight_decay": 1e-2},
)
RIDGE_GRID: tuple[dict[str, Any], ...] = tuple(
    {"reg_lambda": val} for val in (1.0, 10.0, 100.0, 1e3, 1e4, 1e5)
)


def _search_hyperparameters(
    *,
    model_family: str,
    x_train: NDArray[Any],
    y_train: NDArray[Any],
    w_train: NDArray[Any],
    seed: int,
    inner_val_fraction: float,
    use_lightgbm: bool = False,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    Callable[[dict[str, Any]], SupervisedClassifier],
]:
    """Pick hyperparameters on a chronological tail of the training rows.

    Args:
        model_family: Classifier family (``"logistic"``, ``"gbdt"`` or ``"mlp"``).
        x_train: Training feature matrix in chronological order.
        y_train: Binary training targets.
        w_train: Training sample weights.
        seed: Random seed for model fitting.
        inner_val_fraction: Tail fraction of training rows used for inner tuning.
        use_lightgbm: When True, use ``LightGBMBinaryClassifier`` for ``"gbdt"``;
            otherwise use the pure-NumPy ``WeightedGBDTClassifier``.

    Returns:
        The chosen hyperparameters, the inner trial log, and a builder for unfitted classifiers.

    Raises:
        ValueError: If ``model_family`` is not supported.
    """
    n_train = len(y_train)
    split_idx = max(1, min(n_train - 1, int(round((1.0 - inner_val_fraction) * n_train))))
    use_inner_split = (
        n_train >= 40
        and len(np.unique(y_train[:split_idx])) >= 2
        and len(np.unique(y_train[split_idx:])) >= 2
    )

    if model_family == "logistic":
        param_grid: Sequence[dict[str, Any]] = [
            {"reg_lambda": val} for val in (0.1, 0.5, 1.0, 5.0, 20.0, 50.0)
        ]
    elif model_family == "gbdt" and use_lightgbm:
        param_grid = [
            {
                "n_estimators": 40,
                "max_depth": 2,
                "learning_rate": 0.08,
                "reg_lambda": 5.0,
                "min_child_samples": 20,
                "num_leaves": 4,
            },
            {
                "n_estimators": 60,
                "max_depth": 3,
                "learning_rate": 0.06,
                "reg_lambda": 5.0,
                "min_child_samples": 20,
                "num_leaves": 7,
            },
            {
                "n_estimators": 80,
                "max_depth": 3,
                "learning_rate": 0.05,
                "reg_lambda": 10.0,
                "min_child_samples": 30,
                "num_leaves": 7,
            },
            {
                "n_estimators": 60,
                "max_depth": 4,
                "learning_rate": 0.05,
                "reg_lambda": 10.0,
                "min_child_samples": 30,
                "num_leaves": 15,
            },
            {
                "n_estimators": 100,
                "max_depth": 3,
                "learning_rate": 0.04,
                "reg_lambda": 15.0,
                "min_child_samples": 40,
                "num_leaves": 7,
            },
            {
                "n_estimators": 40,
                "max_depth": 2,
                "learning_rate": 0.10,
                "reg_lambda": 2.0,
                "min_child_samples": 15,
                "num_leaves": 4,
            },
        ]
    elif model_family == "gbdt":
        param_grid = GBDT_GRID
    elif model_family == "mlp":
        param_grid = MLP_GRID
    else:
        raise ValueError(f"unsupported model_family: {model_family}")

    def _build(params: dict[str, Any]) -> SupervisedClassifier:
        """Instantiate a supervised classifier from hyperparameter dictionary.

        Args:
            params: Hyperparameter dictionary.

        Returns:
            Unfitted classifier instance.
        """
        if model_family == "logistic":
            return WeightedLogisticRegression(reg_lambda=float(params["reg_lambda"]))
        if model_family == "mlp":
            return WeightedMLPClassifier(
                hidden=tuple(int(units) for units in params["hidden"]),
                weight_decay=float(params["weight_decay"]),
                seed=seed,
            )
        if use_lightgbm:
            return LightGBMBinaryClassifier(
                n_estimators=int(params["n_estimators"]),
                max_depth=int(params["max_depth"]),
                learning_rate=float(params["learning_rate"]),
                reg_lambda=float(params["reg_lambda"]),
                min_child_samples=int(params["min_child_samples"]),
                num_leaves=int(params["num_leaves"]),
                seed=seed,
            )
        return WeightedGBDTClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            learning_rate=float(params["learning_rate"]),
            l2_reg=float(params["l2_reg"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            seed=seed,
        )

    best_params = dict(param_grid[0])
    inner_trials: list[dict[str, Any]] = []
    if use_inner_split:
        best_loss = float("inf")
        x_in_tr, y_in_tr, w_in_tr = x_train[:split_idx], y_train[:split_idx], w_train[:split_idx]
        x_in_va, y_in_va, w_in_va = x_train[split_idx:], y_train[split_idx:], w_train[split_idx:]
        for params in param_grid:
            clf = _build(params).fit(x_in_tr, y_in_tr, sample_weight=w_in_tr)
            p_va = clf.predict_proba(x_in_va)
            metrics_va = compute_binary_classification_metrics(y_in_va, p_va, sample_weight=w_in_va)
            trial_loss = float(metrics_va["log_loss"])
            inner_trials.append({"params": dict(params), "inner_val_log_loss": trial_loss})
            if trial_loss < best_loss:
                best_loss = trial_loss
                best_params = dict(params)
    else:
        inner_trials.append(
            {"params": best_params, "inner_val_log_loss": None, "note": "single_fit_fallback"}
        )
    return best_params, inner_trials, _build


def fit_chronological_meta_model(
    *,
    model_family: str,
    x_train: NDArray[Any],
    y_train: NDArray[Any],
    w_train: NDArray[Any],
    x_dev: NDArray[Any],
    y_dev: NDArray[Any],
    r_dev: NDArray[Any],
    w_dev: NDArray[Any],
    seed: int = 42,
    inner_val_fraction: float = 0.2,
) -> dict[str, Any]:
    """Run bounded chronological inner search, Platt calibration, and dev threshold freeze.

    Never touches any exposed/report slice. All hyperparameters, model weights,
    Platt calibration parameters, and decision threshold are frozen before return.

    Args:
        model_family: Classifier family (``"logistic"``, ``"gbdt"`` or ``"mlp"``).
        x_train: Training feature matrix.
        y_train: Binary training targets.
        w_train: Training sample weights.
        x_dev: Development feature matrix.
        y_dev: Binary development targets.
        r_dev: Realized development net-R values.
        w_dev: Development sample weights.
        seed: Random seed for model fitting.
        inner_val_fraction: Tail fraction of training rows used for inner tuning.

    Returns:
        Dictionary with fitted model, calibrator, chosen threshold, and metrics.

    Raises:
        ValueError: If ``model_family`` is not supported.
    """
    best_params, inner_trials, _build = _search_hyperparameters(
        model_family=model_family,
        x_train=x_train,
        y_train=y_train,
        w_train=w_train,
        seed=seed,
        inner_val_fraction=inner_val_fraction,
        use_lightgbm=True,
    )
    final_model = _build(best_params).fit(x_train, y_train, sample_weight=w_train)
    dev_raw_probs = final_model.predict_proba(x_dev)

    # Nested chronological calibration on first half of dev, threshold selection on second half
    n_dev = len(y_dev)
    dev_mid = max(1, min(n_dev - 1, n_dev // 2))
    if n_dev >= 40 and len(np.unique(y_dev[:dev_mid])) >= 2:
        calibrator = PlattCalibrator.fit(
            dev_raw_probs[:dev_mid], y_dev[:dev_mid], sample_weight=w_dev[:dev_mid]
        )
        dev_cal_probs = calibrator.transform(dev_raw_probs)
        thresh_info = select_development_threshold(
            dev_cal_probs[dev_mid:],
            r_dev[dev_mid:],
            sample_weight=w_dev[dev_mid:],
        )
    else:
        calibrator = PlattCalibrator.fit(dev_raw_probs, y_dev, sample_weight=w_dev)
        dev_cal_probs = calibrator.transform(dev_raw_probs)
        thresh_info = select_development_threshold(dev_cal_probs, r_dev, sample_weight=w_dev)

    return {
        "model_family": model_family,
        "best_params": best_params,
        "inner_trials": inner_trials,
        "model": final_model,
        "calibrator": calibrator,
        "threshold": float(thresh_info["threshold"]),
        "threshold_info": thresh_info,
        "dev_metrics_uncalibrated": compute_binary_classification_metrics(
            y_dev, dev_raw_probs, sample_weight=w_dev
        ),
        "dev_metrics_calibrated": compute_binary_classification_metrics(
            y_dev, dev_cal_probs, sample_weight=w_dev
        ),
    }


def purged_cv_out_of_fold(
    *,
    model_family: str,
    best_params: dict[str, Any],
    x_train: NDArray[Any],
    y_train: NDArray[Any],
    w_train: NDArray[Any],
    decision_at_ns: NDArray[Any],
    outcome_end_ns: NDArray[Any],
    n_folds: int,
    embargo_ns: int,
    seed: int,
    build: Callable[[dict[str, Any]], Any],
    method: str = "predict_proba",
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Predict every row from a model fitted only on rows that ended before its fold began.

    Rows are cut into ``n_folds`` contiguous blocks by decision time. Block ``k`` is predicted by a
    model fitted on earlier rows whose outcome ended before the block start minus the embargo, so
    no label horizon crosses the boundary. The first block has no earlier data and is never
    predicted. A fold with fewer than 40 training rows or a single class is skipped.

    Args:
        model_family: Classifier family, used only to name the build context.
        best_params: Hyperparameters chosen before the folds are cut.
        x_train: Feature matrix sorted by decision time.
        y_train: Binary targets.
        w_train: Sample weights.
        decision_at_ns: Decision time of each row in nanoseconds, non-decreasing.
        outcome_end_ns: Time each row's outcome ended, in nanoseconds.
        n_folds: Number of contiguous decision-time blocks, at least 3.
        embargo_ns: Extra gap before each block start, in nanoseconds.
        seed: Unused by the fit itself; builders receive it through ``build``.
        build: Builder of an unfitted model from hyperparameters.
        method: Name of the model's prediction method.

    Returns:
        The out-of-fold probabilities and a boolean mask of the rows that were predicted.

    Raises:
        ValueError: If ``n_folds`` is below 3 or the inputs differ in length.
    """
    del model_family, seed
    n_rows = len(y_train)
    if n_folds < 3:
        raise ValueError("n_folds must be at least 3")
    if not (len(decision_at_ns) == len(outcome_end_ns) == len(w_train) == len(x_train) == n_rows):
        raise ValueError("training inputs must have the same length")
    edges = np.linspace(0, n_rows, n_folds + 1).astype(int)
    oof = np.full(n_rows, np.nan, dtype=np.float64)
    for fold in range(1, n_folds):
        lo, hi = int(edges[fold]), int(edges[fold + 1])
        if hi <= lo:
            continue
        block_start = int(decision_at_ns[lo]) - int(embargo_ns)
        train_mask = (np.arange(n_rows) < lo) & (outcome_end_ns < block_start)
        if int(train_mask.sum()) < 40 or len(np.unique(y_train[train_mask])) < 2:
            continue
        clf = build(best_params).fit(
            x_train[train_mask], y_train[train_mask], sample_weight=w_train[train_mask]
        )
        oof[lo:hi] = getattr(clf, method)(x_train[lo:hi])
    return oof, np.isfinite(oof)


def fit_purged_cv_meta_model(
    *,
    model_family: str,
    x_train: NDArray[Any],
    y_train: NDArray[Any],
    r_train: NDArray[Any],
    w_train: NDArray[Any],
    decision_at_ns: NDArray[Any],
    outcome_end_ns: NDArray[Any],
    n_folds: int = 5,
    embargo_ns: int = 0,
    seed: int = 42,
    inner_val_fraction: float = 0.2,
) -> dict[str, Any]:
    """Fit on every training row and freeze calibration and threshold from purged CV.

    The final model uses all training rows. The Platt calibrator and the decision threshold come
    from out-of-fold predictions made inside the training interval, so no later interval is read.
    Calibration uses the earlier half of the out-of-fold rows and the threshold the later half.

    Args:
        model_family: Classifier family (``"logistic"``, ``"gbdt"`` or ``"mlp"``).
        x_train: Training feature matrix sorted by decision time.
        y_train: Binary training targets.
        r_train: Realized net-R of each training row.
        w_train: Training sample weights.
        decision_at_ns: Decision time of each row in nanoseconds.
        outcome_end_ns: Outcome end time of each row in nanoseconds.
        n_folds: Number of contiguous decision-time blocks for the cross-validation.
        embargo_ns: Extra gap before each block start, in nanoseconds.
        seed: Random seed for model fitting.
        inner_val_fraction: Tail fraction of training rows used for hyperparameter tuning.

    Returns:
        The same keys as :func:`fit_chronological_meta_model`, with the ``dev_metrics_*`` entries
        computed on the out-of-fold rows and ``oof_rows`` giving their count.

    Raises:
        ValueError: If fewer than 40 rows receive an out-of-fold prediction.
    """
    best_params, inner_trials, build = _search_hyperparameters(
        model_family=model_family,
        x_train=x_train,
        y_train=y_train,
        w_train=w_train,
        seed=seed,
        inner_val_fraction=inner_val_fraction,
    )
    oof, mask = purged_cv_out_of_fold(
        model_family=model_family,
        best_params=best_params,
        x_train=x_train,
        y_train=y_train,
        w_train=w_train,
        decision_at_ns=decision_at_ns,
        outcome_end_ns=outcome_end_ns,
        n_folds=n_folds,
        embargo_ns=embargo_ns,
        seed=seed,
        build=build,
    )
    if int(mask.sum()) < 40:
        raise ValueError("purged cross-validation produced fewer than 40 out-of-fold rows")
    p_oof, y_oof, r_oof, w_oof = oof[mask], y_train[mask], r_train[mask], w_train[mask]
    mid = max(1, min(len(y_oof) - 1, len(y_oof) // 2))
    if len(np.unique(y_oof[:mid])) >= 2:
        calibrator = PlattCalibrator.fit(p_oof[:mid], y_oof[:mid], sample_weight=w_oof[:mid])
        cal = calibrator.transform(p_oof)
        thresh_info = select_development_threshold(
            cal[mid:], r_oof[mid:], sample_weight=w_oof[mid:]
        )
    else:
        calibrator = PlattCalibrator.fit(p_oof, y_oof, sample_weight=w_oof)
        cal = calibrator.transform(p_oof)
        thresh_info = select_development_threshold(cal, r_oof, sample_weight=w_oof)
    final_model = build(best_params).fit(x_train, y_train, sample_weight=w_train)
    return {
        "model_family": model_family,
        "best_params": best_params,
        "inner_trials": inner_trials,
        "model": final_model,
        "calibrator": calibrator,
        "threshold": float(thresh_info["threshold"]),
        "threshold_info": {**thresh_info, "selection_rows": "purged_cv_out_of_fold"},
        "oof_rows": int(mask.sum()),
        "dev_metrics_uncalibrated": compute_binary_classification_metrics(
            y_oof, p_oof, sample_weight=w_oof
        ),
        "dev_metrics_calibrated": compute_binary_classification_metrics(
            y_oof, cal, sample_weight=w_oof
        ),
    }


def fit_expected_r_model(
    *,
    model_family: str,
    x_train: NDArray[Any],
    r_train: NDArray[Any],
    w_train: NDArray[Any],
    decision_at_ns: NDArray[Any],
    outcome_end_ns: NDArray[Any],
    n_folds: int = 5,
    embargo_ns: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit a net-R regressor using training rows only.

    Every hyperparameter setting is predicted out of fold. The earlier half of those rows picks the
    setting with the lowest weighted squared error and fits the linear calibration. The later half
    only reports skill against the constant mean.

    Args:
        model_family: ``"ridge"``, ``"gbdt"`` or ``"mlp"``.
        x_train: Training feature matrix sorted by decision time.
        r_train: Realized net R of each training row.
        w_train: Training sample weights.
        decision_at_ns: Decision time of each row in nanoseconds.
        outcome_end_ns: Outcome end time of each row in nanoseconds.
        n_folds: Number of contiguous decision-time blocks.
        embargo_ns: Extra gap before each block start, in nanoseconds.
        seed: Random seed for model fitting.

    Returns:
        The final model, calibrator, chosen parameters, trial log, and later-half diagnostics.

    Raises:
        ValueError: If ``model_family`` is unsupported or fewer than 40 rows are predicted.
    """
    grids = {"ridge": RIDGE_GRID, "gbdt": GBDT_GRID, "mlp": MLP_GRID}
    if model_family not in grids:
        raise ValueError(f"unsupported model_family: {model_family}")

    def _build(params: dict[str, Any]) -> SupervisedRegressor:
        """Return an unfitted regressor of ``model_family``.

        Args:
            params: Hyperparameters of one grid setting.

        Returns:
            The unfitted regressor.
        """
        if model_family == "ridge":
            return WeightedRidgeRegression(**params)
        if model_family == "mlp":
            return WeightedMLPRegressor(
                hidden=tuple(params["hidden"]), weight_decay=params["weight_decay"], seed=seed
            )
        return WeightedGBDTRegressor(**params, seed=seed)

    best: tuple[float, dict[str, Any], NDArray[Any], NDArray[Any]] | None = None
    trials: list[dict[str, Any]] = []
    for params in grids[model_family]:
        oof, mask = purged_cv_out_of_fold(
            model_family=model_family,
            best_params=dict(params),
            x_train=x_train,
            y_train=r_train,
            w_train=w_train,
            decision_at_ns=decision_at_ns,
            outcome_end_ns=outcome_end_ns,
            n_folds=n_folds,
            embargo_ns=embargo_ns,
            seed=seed,
            build=_build,
            method="predict",
        )
        rows = np.flatnonzero(mask)
        if len(rows) < 40:
            raise ValueError("purged cross-validation produced fewer than 40 out-of-fold rows")
        first = rows[: len(rows) // 2]
        loss = float(
            np.average((oof[first] - _clipped_targets(r_train[first])) ** 2, weights=w_train[first])
        )
        trials.append({"params": dict(params), "oof_first_half_mse": loss})
        if best is None or loss < best[0]:
            best = (loss, dict(params), oof, rows)
    assert best is not None
    _, best_params, oof, rows = best
    first, later = rows[: len(rows) // 2], rows[len(rows) // 2 :]
    calibrator = LinearCalibrator.fit(oof[first], r_train[first], w_train[first])
    target, w = _clipped_targets(r_train[later]), w_train[later]
    constant = float(np.average(r_train[first], weights=w_train[first]))
    cov = np.cov(oof[first], r_train[first], aweights=w_train[first])
    scale = float(np.sqrt(cov[0, 0] * cov[1, 1]))
    first_half_corr = float(cov[0, 1] / scale) if scale > 0.0 else 0.0
    expected = calibrator.transform(oof[later])
    skill = 1.0 - float(
        np.average((expected - target) ** 2, weights=w)
        / np.average((constant - target) ** 2, weights=w)
    )
    positive = expected > 0.0
    return {
        "model_family": model_family,
        "best_params": best_params,
        "inner_trials": trials,
        "model": _build(best_params).fit(x_train, r_train, sample_weight=w_train),
        "calibrator": calibrator,
        "first_half_corr": first_half_corr,
        "later_half": {
            "rows": int(len(later)),
            "mse_skill": skill,
            "share_expected_positive": float(positive.mean()),
            "mean_r_expected_positive": float(r_train[later][positive].mean())
            if positive.any()
            else None,
            "mean_r_all": float(r_train[later].mean()),
        },
    }


__all__ = [
    "export_logistic_inference_bundle",
    "export_lightgbm_inference_bundle",
    "load_logistic_inference_bundle",
    "load_lightgbm_inference_bundle",
    "LightGBMBinaryClassifier",
    "PlattCalibrator",
    "TrainOnlyStandardizer",
    "LinearCalibrator",
    "WeightedGBDTClassifier",
    "WeightedGBDTRegressor",
    "WeightedLogisticRegression",
    "WeightedMLPClassifier",
    "WeightedMLPRegressor",
    "WeightedRidgeRegression",
    "compute_binary_classification_metrics",
    "fit_chronological_meta_model",
    "fit_expected_r_model",
    "fit_purged_cv_meta_model",
    "purged_cv_out_of_fold",
    "rolling_share_threshold",
    "select_development_threshold",
]
