# Artifacts · `promotion`

This page contains 3 public callable records owned by `artifacts.promotion`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `BaselineValidation`

**Kind:** class · **Status:** stable · **Owner:** `artifacts.promotion`

**Purpose:** Validation evidence returned only after every promotion check passes.

**Exact API:** {py:obj}`artifacts.promotion.BaselineValidation` · **Source:** [artifacts/promotion.py:66](../../../../artifacts/promotion.py#L66)

**Observed usage:**

1. [test fixture: `test_statistical_gate_rejects_below_dsr_above_pbo_and_insufficient_seeds`](../../../../tests/unit/artifacts/test_artifact_promotion_statistical_gate.py#L14)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    with pytest.raises(ValueError, match="deflated_sharpe_prob"):
        StatisticalGate(deflated_sharpe_prob=1.5).validate()
    with pytest.raises(ValueError, match="pbo must be within"):
        StatisticalGate(deflated_sharpe_prob=0.98, pbo=-0.1).validate()
    with pytest.raises(ValueError, match="DSR"):
        BaselineValidation(
            command="check",
            checks=("parity",),
            statistical_gate=StatisticalGate(deflated_sharpe_prob=0.80, min_dsr=0.95),
        )
    with pytest.raises(ValueError, match="PBO"):
        BaselineValidation(
            command="check",
            checks=("parity",),
            statistical_gate=StatisticalGate(deflated_sharpe_prob=0.97, pbo=0.65, max_pbo=0.50),
# … caller assertions omitted …
```

2. [test fixture: `test_statistical_gate_serializes_when_all_thresholds_pass`](../../../../tests/unit/artifacts/test_artifact_promotion_statistical_gate.py#L36)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_statistical_gate_serializes_when_all_thresholds_pass() -> None:
    validation = BaselineValidation(
        command="check",
        checks=("parity",),
        statistical_gate=StatisticalGate(
            deflated_sharpe_prob=0.98, pbo=0.15, seed_count=5, min_seeds=5
        ),
    )
    payload = validation.to_dict()
    assert payload["accepted"] is True
    gate = payload["statistical_gate"]
    assert isinstance(gate, dict)
    assert gate["deflated_sharpe_prob"] == 0.98
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `promote_to_baseline`

**Kind:** function · **Status:** stable · **Owner:** `artifacts.promotion`

**Purpose:** Validate and atomically publish an artifact as a baseline directory.

**Exact API:** {py:obj}`artifacts.promotion.promote_to_baseline` · **Source:** [artifacts/promotion.py:164](../../../../artifacts/promotion.py#L164)

**Inputs and outputs:**

- **Args:**

  ```text
  source: File or directory to promote.
  destination: New baseline directory; it must not exist yet.
  manifest: Provenance record; must be baseline-promotable, list a parent,
      and carry ``provenance["source_revision"]``.
  validate: Callback run on the staged payload copy that returns ``BaselineValidation``
      only when every check passed.
  ```

- **Returns:**

  ```text
  The resolved ``destination`` directory.
  ```

- **Raises:**

  ```text
  ValueError: If the manifest is not baseline-promotable, lacks a parent or
      source revision, the source is not a regular file or directory, or
      the validator modifies the staged payload.
  FileNotFoundError: If ``source`` does not exist.
  FileExistsError: If ``destination`` already exists.
  TypeError: If the validator does not return ``BaselineValidation``.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = promote_to_baseline(source=..., destination=..., manifest=..., validate=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `BaselineValidation.to_dict`

**Kind:** method · **Status:** stable · **Owner:** `artifacts.promotion`

**Purpose:** Return validation results as a JSON-compatible mapping.

**Exact API:** {py:obj}`artifacts.promotion.BaselineValidation.to_dict` · **Source:** [artifacts/promotion.py:86](../../../../artifacts/promotion.py#L86)

**Inputs and outputs:**

- **Returns:**

  ```text
  Mapping with ``accepted`` set to ``True``, the command, and the checks list.
  ```

**Observed usage:**

1. [test fixture: `test_statistical_gate_serializes_when_all_thresholds_pass`](../../../../tests/unit/artifacts/test_artifact_promotion_statistical_gate.py#L43)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_statistical_gate_serializes_when_all_thresholds_pass() -> None:
    validation = BaselineValidation(
        command="check",
        checks=("parity",),
        statistical_gate=StatisticalGate(
            deflated_sharpe_prob=0.98, pbo=0.15, seed_count=5, min_seeds=5
        ),
    )
    payload = validation.to_dict()
    assert payload["accepted"] is True
    gate = payload["statistical_gate"]
    assert isinstance(gate, dict)
    assert gate["deflated_sharpe_prob"] == 0.98
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`
