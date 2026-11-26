# Artifacts · `mirror`

This page contains 1 public callable records owned by `artifacts.mirror`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `mirror_verified_tree`

**Kind:** function · **Status:** stable · **Owner:** `artifacts.mirror`

**Purpose:** Copy a directory tree to ``destination`` and verify the durable copy before publishing.

**Exact API:** {py:obj}`artifacts.mirror.mirror_verified_tree` · **Source:** [artifacts/mirror.py:22](../../../../artifacts/mirror.py#L22)

**Inputs and outputs:**

- **Args:**

  ```text
  source: Local directory tree to mirror.
  destination: Path that must not exist yet; its parent must be writable.
  ```

- **Returns:**

  ```text
  The resolved destination path.
  ```

- **Raises:**

  ```text
  ValueError: The source is not a directory.
  FileExistsError: The destination already exists or was published concurrently.
  ArtifactIntegrityError: The source holds symbolic links or unsafe entries.
  ArtifactChecksumError: The copy does not match the recorded source digests.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = mirror_verified_tree(source=..., destination=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`
