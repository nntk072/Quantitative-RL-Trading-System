# Experiments · `tracking.optuna_adapter`

This page contains 7 public callable records owned by `experiments.tracking.optuna_adapter`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `OptunaDesign`

**Kind:** class · **Status:** stable · **Owner:** `experiments.tracking.optuna_adapter`

**Purpose:** Registered study settings supplied by the caller.

**Exact API:** {py:obj}`experiments.tracking.optuna_adapter.OptunaDesign` · **Source:** [experiments/tracking/optuna_adapter.py:25](../../../../experiments/tracking/optuna_adapter.py#L25)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = OptunaDesign(...)
```

**Lifecycle context:** Registered study settings supplied by the caller.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `OptunaStudyClient`

**Kind:** class · **Status:** stable · **Owner:** `experiments.tracking.optuna_adapter`

**Purpose:** Binding for a pinned backend that can reconcile a frozen study record.

**Exact API:** {py:obj}`experiments.tracking.optuna_adapter.OptunaStudyClient` · **Source:** [experiments/tracking/optuna_adapter.py:236](../../../../experiments/tracking/optuna_adapter.py#L236)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = OptunaStudyClient(...)
```

**Lifecycle context:** Binding for a pinned backend that can reconcile a frozen study record.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `OptunaStudyProjection`

**Kind:** class · **Status:** stable · **Owner:** `experiments.tracking.optuna_adapter`

**Purpose:** Immutable search metadata for the dataset ordered by UTC partition date.

**Exact API:** {py:obj}`experiments.tracking.optuna_adapter.OptunaStudyProjection` · **Source:** [experiments/tracking/optuna_adapter.py:45](../../../../experiments/tracking/optuna_adapter.py#L45)

**Observed usage:**

1. [production caller: `_prepare_study`](../../../../experiments/tracking/optuna_adapter.py#L321)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        )
    )
    if not folds or folds[0][1] < first_validation:
        raise TrackingError("Optuna dataset cannot supply the requested purged development folds")
    verify_dataset(dataset)
    return OptunaStudyProjection(design, dataset.identity, start, end, folds)
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `OptunaTrialResult`

**Kind:** class · **Status:** stable · **Owner:** `experiments.tracking.optuna_adapter`

**Purpose:** One immutable terminal trial result, including failures and rejections.

**Exact API:** {py:obj}`experiments.tracking.optuna_adapter.OptunaTrialResult` · **Source:** [experiments/tracking/optuna_adapter.py:60](../../../../experiments/tracking/optuna_adapter.py#L60)

**Inputs and outputs:**

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = OptunaTrialResult(...)
```

**Lifecycle context:** One immutable terminal trial result, including failures and rejections.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `project_development_study`

**Kind:** function · **Status:** stable · **Owner:** `experiments.tracking.optuna_adapter`

**Purpose:** Publish study metadata after verifying the objective and development folds.

**Exact API:** {py:obj}`experiments.tracking.optuna_adapter.project_development_study` · **Source:** [experiments/tracking/optuna_adapter.py:324](../../../../experiments/tracking/optuna_adapter.py#L324)

**Inputs and outputs:**

- **Args:**

  ```text
  client: Optional binding that never executes objective code.
  dataset_root: Immutable normalized dataset containing only development rows.
  cfg: Resolved configuration defining development and report date boundaries.
  design: Stable study ID, objective identity, and predeclared search controls.
  objective: Exact bytes of the registered objective and search specification.
  ```

- **Returns:**

  ```text
  The stored study metadata if it matches all frozen inputs.
  ```

- **Raises:**

  ```text
  TrackingError: If the design, data scope, or stored identity is unacceptable,
      or if the tracking operation fails.
  ValueError: If the local evaluation period or dataset fails its own contract.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = project_development_study(client=..., dataset_root=..., cfg=..., design=..., objective=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `publish_optuna_trial`

**Kind:** function · **Status:** stable · **Owner:** `experiments.tracking.optuna_adapter`

**Purpose:** Revalidate frozen development inputs, then publish one terminal trial outcome.

**Exact API:** {py:obj}`experiments.tracking.optuna_adapter.publish_optuna_trial` · **Source:** [experiments/tracking/optuna_adapter.py:78](../../../../experiments/tracking/optuna_adapter.py#L78)

**Inputs and outputs:**

- **Args:**

  ```text
  layout: Local registry layout.
  dataset_root: Immutable normalized dataset containing only development rows.
  cfg: Resolved configuration defining development and report period boundaries.
  objective: Exact registered objective/search specification bytes.
  study: Development-only study projection with frozen dataset, objective and seed.
  result: Terminal trial result, including failed, pruned, or rejected outcomes.
  ```

- **Returns:**

  ```text
  SHA-256 digest of the immutable publication; exact replay is a no-op.
  ```

- **Raises:**

  ```text
  TrackingError: If trial state/value/reason or parameter encoding is invalid.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = publish_optuna_trial(layout=..., dataset_root=..., cfg=..., objective=..., study=..., result=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `OptunaStudyClient.project_once`

**Kind:** method · **Status:** stable · **Owner:** `experiments.tracking.optuna_adapter`

**Purpose:** Create the projection if absent, or return the existing immutable record.

**Exact API:** {py:obj}`experiments.tracking.optuna_adapter.OptunaStudyClient.project_once` · **Source:** [experiments/tracking/optuna_adapter.py:239](../../../../experiments/tracking/optuna_adapter.py#L239)

**Inputs and outputs:**

- **Args:**

  ```text
  projection: Metadata keyed by the registered ``design.study_id``.
  ```

- **Returns:**

  ```text
  Stored study metadata for that identifier.
  ```

**Observed usage:**

1. [production caller: `project_development_study`](../../../../experiments/tracking/optuna_adapter.py#L351)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def project_development_study(
    client: OptunaStudyClient,
    dataset_root: Path,
    cfg: object,
    design: OptunaDesign,
    objective: bytes,
) -> OptunaStudyProjection:
    _validate_design(design, objective)
    projection = _prepare_study(dataset_root, cfg, design)
    try:
        stored = client.project_once(projection)
    except Exception:
        raise TrackingError("Optuna study projection failed") from None
    if stored != projection:
        raise TrackingError("Optuna study identity mismatch")
    return stored
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`
