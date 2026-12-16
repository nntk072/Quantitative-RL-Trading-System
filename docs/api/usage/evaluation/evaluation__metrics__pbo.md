# Evaluation · `metrics.pbo`

This page contains 2 public callable records owned by `evaluation.metrics.pbo`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `PBOResult`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.metrics.pbo`

**Purpose:** Summary of CSCV Probability of Backtest Overfitting across balanced splits.

**Exact API:** {py:obj}`evaluation.metrics.pbo.PBOResult` · **Source:** [evaluation/metrics/pbo.py:20](../../../../evaluation/metrics/pbo.py#L20)

**Observed usage:**

1. [production caller: `probability_of_backtest_overfitting`](../../../../evaluation/metrics/pbo.py#L103)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            below_median += 1
        logits.append(float(np.log(omega / (1.0 - omega))))

    n_combinations = len(logits)
    pbo = float(below_median / n_combinations)
    return PBOResult(
        pbo=pbo,
        logits=tuple(logits),
        n_combinations=n_combinations,
        n_submatrices=n_submatrices,
        n_trials=n_trials,
        is_overfit=pbo > overfit_threshold,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `probability_of_backtest_overfitting`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.metrics.pbo`

**Purpose:** Compute CSCV Probability of Backtest Overfitting (PBO) for a trial return matrix.

**Exact API:** {py:obj}`evaluation.metrics.pbo.probability_of_backtest_overfitting` · **Source:** [evaluation/metrics/pbo.py:45](../../../../evaluation/metrics/pbo.py#L45)

**Inputs and outputs:**

- **Args:**

  ```text
  returns_matrix: Two-dimensional array of shape ``(n_bars, n_trials)`` with finite returns.
  n_submatrices: Even number of chronological submatrices ``S >= 4``.
  overfit_threshold: PBO threshold above which ``is_overfit`` is set.
  ```

- **Returns:**

  ```text
  ``PBOResult`` with ``pbo`` in ``[0, 1]`` and per-split logits.
  ```

- **Raises:**

  ```text
  ValueError: If ``returns_matrix`` is not 2D, contains non-finite values, has fewer than
      2 trials, ``n_submatrices`` is odd or below 4, or ``n_bars < n_submatrices * 2``.
  ```

**Observed usage:**

1. [test fixture: `test_pbo_is_low_when_one_trial_has_consistent_alpha`](../../../../tests/unit/evaluation/test_pbo.py#L14)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_pbo_is_low_when_one_trial_has_consistent_alpha() -> None:
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.01, size=(240, 6))
    alpha = rng.normal(0.005, 0.004, size=(240, 1))
    matrix = np.hstack([alpha, noise])
    result = probability_of_backtest_overfitting(matrix, n_submatrices=8)
    assert result.n_combinations == 70
    assert result.pbo < 0.25
    assert not result.is_overfit
```

2. [test fixture: `test_pbo_is_high_for_pure_zero_mean_noise_trials`](../../../../tests/unit/evaluation/test_pbo.py#L27)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_pbo_is_high_for_pure_zero_mean_noise_trials() -> None:
    rng = np.random.default_rng(0)
    # Alternating submatrix regimes + noise guarantee half-sample winners reverse OOS.
    regime = np.repeat([0.02, -0.02, 0.02, -0.02, 0.02, -0.02, 0.02, -0.02], 20)
    a = regime + rng.normal(0.0, 0.005, size=160)
    b = -regime + rng.normal(0.0, 0.005, size=160)
    matrix = np.column_stack([a, b])
    result = probability_of_backtest_overfitting(matrix, n_submatrices=8)
    assert result.n_combinations == 70
    assert result.pbo >= 0.5
    assert result.is_overfit
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
