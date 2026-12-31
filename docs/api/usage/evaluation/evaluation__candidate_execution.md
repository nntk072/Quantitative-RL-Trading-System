# Evaluation · `candidate_execution`

This page contains 2 public callable records owned by `evaluation.candidate_execution`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `RegisteredHorizonMapping`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.candidate_execution`

**Purpose:** Caller-supplied deterministic rule for resolving a proposal cutoff.

**Exact API:** {py:obj}`evaluation.candidate_execution.RegisteredHorizonMapping` · **Source:** [evaluation/candidate_execution.py:68](../../../../evaluation/candidate_execution.py#L68)

**Inputs and outputs:**

- **Args:**

  ```text
  mapping_id: Caller-supplied identity for this mapping definition.
  parameters: JSON-like resolver inputs. Values are copied and frozen at construction.
  bar_grid_sha256: Lowercase SHA-256 digest of the expected complete M1 grid.
  cutoff_resolver: Function returning the proposal's timezone-aware cutoff.
  ```

- **Raises:**

  ```text
  ValueError: If the identity, parameters, digest, or resolver is invalid.
  ```

**Observed usage:**

1. [test fixture: `_registered_mapping`](../../../../tests/unit/evaluation/test_candidate_execution.py#L38)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _registered_mapping(
    parameters: dict[str, Any] | None = None,
    *,
    grid: pd.DatetimeIndex | None = None,
) -> RegisteredHorizonMapping:
    grid = _bar_grid() if grid is None else grid
    return RegisteredHorizonMapping(
        mapping_id="synthetic-fixture-map-v1",
        parameters=parameters or {"fixture_cutoff": "2025-01-02T10:03:00Z"},
        bar_grid_sha256=hashlib.sha256(
            grid.to_numpy(dtype="datetime64[ns]").view("i8").tobytes()
        ).hexdigest(),
        cutoff_resolver=lambda _proposal, _grid, params: params["fixture_cutoff"],
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `RegisteredHorizonMapping.resolve`

**Kind:** method · **Status:** stable · **Owner:** `evaluation.candidate_execution`

**Purpose:** Resolve and validate a timezone-aware cutoff against proposal and grid.

**Exact API:** {py:obj}`evaluation.candidate_execution.RegisteredHorizonMapping.resolve` · **Source:** [evaluation/candidate_execution.py:115](../../../../evaluation/candidate_execution.py#L115)

**Inputs and outputs:**

- **Args:**

  ```text
  proposal: Candidate proposal whose actionable time anchors the cutoff.
  bar_grid: Complete UTC M1 grid whose digest is bound to this mapping.
  ```

- **Returns:**

  ```text
  Resolved cutoff as a UTC timestamp.
  ```

- **Raises:**

  ```text
  ValueError: If the grid is malformed or mismatched, the resolver returns
      a naive/off-grid cutoff, or the cutoff precedes actionable proposal time.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = RegisteredHorizonMapping(...)
result = instance.resolve(proposal=..., bar_grid=...)
```

**Lifecycle context:** This callable participates in `RegisteredHorizonMapping`: Caller-supplied deterministic rule for resolving a proposal cutoff. Related public lifecycle methods: {py:obj}`evaluation.candidate_execution.RegisteredHorizonMapping.resolve`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
