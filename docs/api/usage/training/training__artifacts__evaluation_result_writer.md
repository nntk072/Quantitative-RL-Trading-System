# Training · `artifacts.evaluation_result_writer`

This page contains 1 public callable records owned by `training.artifacts.evaluation_result_writer`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `write_evaluation_artifacts`

**Kind:** function · **Status:** stable · **Owner:** `training.artifacts.evaluation_result_writer`

**Purpose:** Write the train and test evaluation report, with each split labelled by its role.

**Exact API:** {py:obj}`training.artifacts.evaluation_result_writer.write_evaluation_artifacts` · **Source:** [training/artifacts/evaluation_result_writer.py:16](../../../../training/artifacts/evaluation_result_writer.py#L16)

**Inputs and outputs:**

- **Args:**

  ```text
  run_dir: Run directory that receives the report.
  seed: Seed of the run.
  completed_timesteps: Training timesteps actually completed.
  train_result: Training-split result mapping.
  test_result: Report-only test result, or ``None`` when not evaluated.
  train_metrics: Training-split metrics.
  test_metrics: Test metrics, or ``None`` when not evaluated.
  train_gate: Training gate result mapping.
  train_activity_gate: Training activity gate result mapping.
  account_currency: Currency code of the account, used in the Markdown report.
  survival_objective: Whether this evaluation is part of survival qualification.
  training_phase: Registered training phase recorded in the run manifest.
  development_only: Whether the report-only split was intentionally excluded.
  evaluation_period_role: Registered role of the evaluated validation or report period.
  training_completed: Whether learner fitting reached its requested endpoint.
  training_incomplete_reason: Reason recorded when fitting stopped early.
  ```

- **Raises:**

  ```text
  ValueError: When the test result and test metrics are not both present or both absent, or a development-only run
      tries to write report-only test artifacts.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = write_evaluation_artifacts(run_dir=..., seed=..., completed_timesteps=..., train_result=..., test_result=..., train_metrics=..., test_metrics=..., train_gate=..., train_activity_gate=..., account_currency=..., survival_objective=..., training_phase=..., development_only=..., evaluation_period_role=..., training_completed=..., training_incomplete_reason=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/training/index`
