# Artifacts · `promotion`

This page contains 4 public callable records owned by `artifacts.promotion`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `BaselineValidation`

**Kind:** class · **Status:** stable · **Owner:** `artifacts.promotion`

**Purpose:** Validation evidence returned only after every promotion check passes.

**Exact API:** {py:obj}`artifacts.promotion.BaselineValidation` · **Source:** [artifacts/promotion.py:66](../../../../artifacts/promotion.py#L66)

**Observed usage:**

1. [test fixture: `_valid_baseline_validation`](../../../../tests/integration/parity/test_result_registry_registered_promotion_caller.py#L22)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _valid_baseline_validation(_path: Path) -> BaselineValidation:
    return BaselineValidation("synthetic-validation", ("fixture-check",), StatisticalGate(1.0))
```

2. [test fixture: `validate`](../../../../tests/unit/experiments/test_baseline_promotion_publication.py#L98)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def validate(_: Path) -> BaselineValidation:
    return BaselineValidation("validate", ("integrity",), StatisticalGate(0.99))
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `payload_sha256`

**Kind:** function · **Status:** stable · **Owner:** `artifacts.promotion`

**Purpose:** Hash a staged file or directory tree, including names and symlink targets.

**Exact API:** {py:obj}`artifacts.promotion.payload_sha256` · **Source:** [artifacts/promotion.py:105](../../../../artifacts/promotion.py#L105)

**Inputs and outputs:**

- **Args:**

  ```text
  path: Regular file or directory tree to hash; symlinks are not followed.
  ```

- **Returns:**

  ```text
  Lowercase SHA-256 hex digest over entry names, kinds, sizes, symlink targets, and file bytes.
  ```

- **Raises:**

  ```text
  ValueError: If ``path`` or a tree entry is not a regular file, directory, or symlink.
  ```

**Observed usage:**

1. [production caller: `_source_sha256`](../../../../artifacts/promotion.py#L179)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _source_sha256(path: Path) -> str:
    if path.is_file():
        digest = hashlib.sha256()
        with path.open("rb") as payload:
            for chunk in iter(lambda: payload.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    return payload_sha256(path)
```

2. [production caller: `promote_to_baseline`](../../../../artifacts/promotion.py#L263)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        staged_source_sha256 = _source_sha256(payload)
        if expected_source_sha256 is not None and staged_source_sha256 != expected_source_sha256:
            raise ValueError("staged payload does not match expected source SHA-256")

        # Validate the staged copy, not the source, so a concurrent source update cannot change the baseline after approval.
        payload_digest = payload_sha256(payload)
        validation = validate(payload)
        if not isinstance(validation, BaselineValidation):
            raise TypeError("baseline validator must return BaselineValidation")
        if require_statistical_gate and validation.statistical_gate is None:
            raise ValueError("baseline promotion requires validated statistical_gate evidence")
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `promote_to_baseline`

**Kind:** function · **Status:** stable · **Owner:** `artifacts.promotion`

**Purpose:** Validate and atomically publish an artifact as a baseline directory.

**Exact API:** {py:obj}`artifacts.promotion.promote_to_baseline` · **Source:** [artifacts/promotion.py:182](../../../../artifacts/promotion.py#L182)

**Inputs and outputs:**

- **Args:**

  ```text
  source: File or directory to promote.
  destination: New baseline directory; it must not exist yet.
  manifest: Provenance record; must be baseline-promotable, list a parent,
      and carry ``provenance["source_revision"]``.
  validate: Callback run on the staged payload copy that returns ``BaselineValidation``
      only when every check passed.
  require_statistical_gate: When true, require ``validation.statistical_gate`` to
      be populated and validated before publishing.
  expected_source_sha256: Optional digest bound to the registered source. Files use
      SHA-256 of their bytes; directory sources use the payload tree digest.
  ```

- **Returns:**

  ```text
  The resolved ``destination`` directory.
  ```

- **Raises:**

  ```text
  ValueError: If the manifest is not baseline-promotable, lacks a parent or
      source revision, the source is not a regular file or directory,
      ``require_statistical_gate`` is set without gate evidence, or
      the validator modifies the staged payload, or the staged source digest
      differs from ``expected_source_sha256``.
  FileNotFoundError: If ``source`` does not exist.
  FileExistsError: If ``destination`` already exists.
  TypeError: If the validator does not return ``BaselineValidation``.
  ```

**Observed usage:**

1. [test fixture: `test_existing_destination_revalidates_and_rejects_forged_stored_gate_evidence`](../../../../tests/unit/experiments/test_baseline_promotion_publication.py#L171)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )

    def validate(_: Path) -> BaselineValidation:
        return BaselineValidation("validate", ("integrity",), StatisticalGate(0.99))

    promote_to_baseline(
        source,
        destination,
        manifest,
        validate=validate,
        require_statistical_gate=True,
    )
    manifest_path = destination / "manifest.json"
    stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    evidence = stored["provenance"]["promotion"]["validation"]
    evidence["checks"] = ["forged check"]
    evidence["statistical_gate"]["deflated_sharpe_prob"] = 1.0
# … caller assertions omitted …
```

2. [test fixture: `test_tracking_metadata_cannot_promote_an_artifact`](../../../../tests/unit/experiments/test_tracking_adapters.py#L228)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        kind="config", artifact_id=projection.artifact_sha256[0], parents=(projection.run_id,)
    )
    destination = tmp_path / "baseline"

    with pytest.raises(ValueError, match="artifact is not baseline-promotable"):
        promote_to_baseline(
            blob,
            destination,
            manifest,
            validate=lambda _: BaselineValidation("test", ("passed",)),
        )
    assert not destination.exists()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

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

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = BaselineValidation(...)
result = instance.to_dict()
```

**Lifecycle context:** This callable participates in `BaselineValidation`: Validation evidence returned only after every promotion check passes. Related public lifecycle methods: {py:obj}`artifacts.promotion.BaselineValidation.to_dict`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`
