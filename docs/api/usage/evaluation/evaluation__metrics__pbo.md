# Evaluation · `metrics.pbo`

This page contains 3 public callable records owned by `evaluation.metrics.pbo`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `PBOResult`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.metrics.pbo`

**Purpose:** Summary of CSCV Probability of Backtest Overfitting across balanced splits.

**Exact API:** {py:obj}`evaluation.metrics.pbo.PBOResult` · **Source:** [evaluation/metrics/pbo.py:28](../../../../evaluation/metrics/pbo.py#L28)

**Observed usage:**

1. [production caller: `probability_of_backtest_overfitting`](../../../../evaluation/metrics/pbo.py#L111)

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

## `build_statistical_gate`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.metrics.pbo`

**Purpose:** Evaluate Deflated Sharpe Ratio and optional CSCV PBO into a promotion gate.

**Exact API:** {py:obj}`evaluation.metrics.pbo.build_statistical_gate` · **Source:** [evaluation/metrics/pbo.py:121](../../../../evaluation/metrics/pbo.py#L121)

**Inputs and outputs:**

- **Args:**

  ```text
  returns: One-dimensional return series for the selected candidate strategy.
  n_trials: Number of configurations evaluated during selection.
  sharpe_std: Cross-trial standard deviation of candidate Sharpe ratios.
  returns_matrix: Optional ``(n_bars, n_trials)`` return matrix for CSCV PBO.
  n_submatrices: Even number of submatrices passed to PBO when
      ``returns_matrix`` is supplied.
  seed_count: Number of independent training seeds supporting the candidate.
  min_dsr: Minimum required Deflated Sharpe Ratio probability.
  max_pbo: Maximum permitted Probability of Backtest Overfitting.
  min_seeds: Minimum required number of independent seeds.
  validate: When true, validate the constructed gate and raise on threshold failure.
  ```

- **Returns:**

  ```text
  Populated ``StatisticalGate`` suitable for ``BaselineValidation``.
  ```

**Observed usage:**

1. [test fixture: `test_build_statistical_gate_wires_dsr_and_pbo`](../../../../tests/unit/evaluation/test_pbo.py#L48)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_build_statistical_gate_wires_dsr_and_pbo() -> None:
    rng = np.random.default_rng(11)
    alpha = rng.normal(0.008, 0.003, size=240)
    noise = rng.normal(0.0, 0.01, size=(240, 4))
    matrix = np.hstack([alpha[:, None], noise])
    gate = build_statistical_gate(
        alpha,
        n_trials=5,
        sharpe_std=0.25,
        returns_matrix=matrix,
        n_submatrices=8,
        seed_count=6,
        min_dsr=0.95,
        max_pbo=0.50,
        min_seeds=5,
    )
    assert isinstance(gate, StatisticalGate)
    assert gate.deflated_sharpe_prob >= 0.95
    assert gate.pbo is not None and gate.pbo < 0.50
    assert gate.seed_count == 6

# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `probability_of_backtest_overfitting`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.metrics.pbo`

**Purpose:** Compute CSCV Probability of Backtest Overfitting (PBO) for a trial return matrix.

**Exact API:** {py:obj}`evaluation.metrics.pbo.probability_of_backtest_overfitting` · **Source:** [evaluation/metrics/pbo.py:53](../../../../evaluation/metrics/pbo.py#L53)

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

1. [test fixture: `test_pbo_is_low_when_one_trial_has_consistent_alpha`](../../../../tests/unit/evaluation/test_pbo.py#L15)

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

2. [test fixture: `test_pbo_is_high_for_pure_zero_mean_noise_trials`](../../../../tests/unit/evaluation/test_pbo.py#L28)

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
