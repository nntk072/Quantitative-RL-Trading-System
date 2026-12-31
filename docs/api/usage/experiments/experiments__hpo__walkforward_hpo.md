# Experiments · `hpo.walkforward_hpo`

This page contains 4 public callable records owned by `experiments.hpo.walkforward_hpo`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `HpoTrialResult`

**Kind:** class · **Status:** stable · **Owner:** `experiments.hpo.walkforward_hpo`

**Purpose:** Immutable result for one hyperparameter evaluation trial.

**Exact API:** {py:obj}`experiments.hpo.walkforward_hpo.HpoTrialResult` · **Source:** [experiments/hpo/walkforward_hpo.py:42](../../../../experiments/hpo/walkforward_hpo.py#L42)

**Observed usage:**

1. [production caller: `run_purged_walkforward_hpo`](../../../../experiments/hpo/walkforward_hpo.py#L136)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        params = {spec.name: _sample_param(rng, spec) for spec in param_space}
        score = float(objective_fn(params))
        if not math.isfinite(score):
            raise ValueError(f"objective returned non-finite score {score!r} on trial {idx}")
        evaluated.append(
            HpoTrialResult(
                trial_index=idx,
                params=params,
                score=score,
                period_role=period_role,
            )
        )

    ranked = tuple(sorted(evaluated, key=lambda item: (-item.score, item.trial_index)))
    payload = {
        "seed": seed,
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `SearchParamSpec`

**Kind:** class · **Status:** stable · **Owner:** `experiments.hpo.walkforward_hpo`

**Purpose:** One hyperparameter dimension in a bounded search space.

**Exact API:** {py:obj}`experiments.hpo.walkforward_hpo.SearchParamSpec` · **Source:** [experiments/hpo/walkforward_hpo.py:15](../../../../experiments/hpo/walkforward_hpo.py#L15)

**Observed usage:**

1. [test fixture: `test_fold_trials_retain_failures_and_never_select_report`](../../../../tests/unit/qrl/test_studio_research_workspace.py#L163)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            n_trials=12,
            seed=42,
            period_role="development_validation",
        )
        result = run_purged_walkforward_trials(
            [SearchParamSpec("x", "int", 0, 3)], objective, **args
        )
        self.assertTrue(any(t["status"] == "failed" for t in result["trials"]))
        self.assertTrue(any(t["status"] == "complete" for t in result["trials"]))
        for a, b in zip(result["folds"], result["folds"][1:], strict=False):
            self.assertLess(a["test_end"], b["test_start"])
# … caller assertions omitted …
```

2. [production caller: `run_development_hpo`](../../../../qrl/studio/development_hpo.py#L78)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    objective = record.get("objective")
    require(
        objective in {"net_pnl_usd", "max_drawdown_pct", "sharpe_ratio"},
        "unsupported HPO objective",
    )
    params = [SearchParamSpec(**p) for p in record["param_space"]]
    require(
        all(p.name in {"stop_atr_mult", "rr_ratio", "risk_per_trade_pct"} for p in params),
        "unsupported strategy parameter",
    )
    require(
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `WalkForwardHpoSummary`

**Kind:** class · **Status:** stable · **Owner:** `experiments.hpo.walkforward_hpo`

**Purpose:** Provenance-stamped summary of a completed purged walk-forward HPO study.

**Exact API:** {py:obj}`experiments.hpo.walkforward_hpo.WalkForwardHpoSummary` · **Source:** [experiments/hpo/walkforward_hpo.py:52](../../../../experiments/hpo/walkforward_hpo.py#L52)

**Observed usage:**

1. [production caller: `run_purged_walkforward_hpo`](../../../../experiments/hpo/walkforward_hpo.py#L156)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        ],
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return WalkForwardHpoSummary(
        seed=seed,
        n_trials=n_trials,
        best_trial=ranked[0],
        trials=ranked,
        provenance_sha256=digest,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `run_purged_walkforward_hpo`

**Kind:** function · **Status:** stable · **Owner:** `experiments.hpo.walkforward_hpo`

**Purpose:** Run deterministic hyperparameter search strictly on non-locked folds.

**Exact API:** {py:obj}`experiments.hpo.walkforward_hpo.run_purged_walkforward_hpo` · **Source:** [experiments/hpo/walkforward_hpo.py:83](../../../../experiments/hpo/walkforward_hpo.py#L83)

**Inputs and outputs:**

- **Args:**

  ```text
  param_space: Non-empty sequence of unique parameter specifications.
  objective_fn: Higher-is-better objective returning a finite float score.
  n_trials: Positive number of trials to evaluate.
  seed: Random seed ensuring exact reproducibility.
  period_role: Role of the evaluation interval (must not be locked/report
      when ``locked_oos_guard=True``).
  locked_oos_guard: When ``True``, fail closed if ``period_role`` refers
      to a locked, holdout, or report interval.
  ```

- **Returns:**

  ```text
  Immutable :class:`WalkForwardHpoSummary` ranked best-first with a
  SHA-256 provenance digest.
  ```

- **Raises:**

  ```text
  ValueError: If parameters are invalid, a locked OOS period is requested,
      or the objective returns a non-finite score.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = run_purged_walkforward_hpo(param_space=..., objective_fn=..., n_trials=..., seed=..., period_role=..., locked_oos_guard=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`
