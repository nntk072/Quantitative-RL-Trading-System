# Evaluation · `metrics.classification`

This page contains 1 public callable records owned by `evaluation.metrics.classification`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `compute_binary_classification_metrics`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.metrics.classification`

**Purpose:** Compute weighted log-loss, Brier, ROC-AUC, PR-AUC, and calibration ECE.

**Exact API:** {py:obj}`evaluation.metrics.classification.compute_binary_classification_metrics` · **Source:** [evaluation/metrics/classification.py:88](../../../../evaluation/metrics/classification.py#L88)

**Inputs and outputs:**

- **Args:**

  ```text
  y_true: Binary target vector.
  y_prob: Predicted positive-class probabilities.
  sample_weight: Optional nonnegative sample weights.
  n_bins: Number of calibration bins.
  ```

- **Returns:**

  ```text
  Dictionary of weighted classification and calibration metrics.
  ```

- **Raises:**

  ```text
  ValueError: If ``y_true`` and ``y_prob`` are empty or misaligned, or the sample weights sum
      to zero or less.
  ```

**Observed usage:**

1. [production caller: `_search_hyperparameters`](../../../../evaluation/supervised_controls.py#L1678)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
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
# … caller assertions omitted …
```

2. [production caller: `fit_chronological_meta_model`](../../../../evaluation/supervised_controls.py#L1765)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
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
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
