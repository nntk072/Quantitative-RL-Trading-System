# Experiments · `tracking.dvc_adapter`

This page contains 4 public callable records owned by `experiments.tracking.dvc_adapter`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `DvcManifestClient`

**Kind:** class · **Status:** stable · **Owner:** `experiments.tracking.dvc_adapter`

**Purpose:** Read the canonical manifest digest at a pinned DVC version.

**Exact API:** {py:obj}`experiments.tracking.dvc_adapter.DvcManifestClient` · **Source:** [experiments/tracking/dvc_adapter.py:21](../../../../experiments/tracking/dvc_adapter.py#L21)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = DvcManifestClient(...)
```

**Lifecycle context:** Read the canonical manifest digest at a pinned DVC version.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `DvcVersion`

**Kind:** class · **Status:** stable · **Owner:** `experiments.tracking.dvc_adapter`

**Purpose:** Provider remote name and full immutable Git revision for the manifest.

**Exact API:** {py:obj}`experiments.tracking.dvc_adapter.DvcVersion` · **Source:** [experiments/tracking/dvc_adapter.py:14](../../../../experiments/tracking/dvc_adapter.py#L14)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = DvcVersion(...)
```

**Lifecycle context:** Provider remote name and full immutable Git revision for the manifest.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `verify_dataset_version`

**Kind:** function · **Status:** stable · **Owner:** `experiments.tracking.dvc_adapter`

**Purpose:** Require the local dataset identity to match a pinned remote manifest.

**Exact API:** {py:obj}`experiments.tracking.dvc_adapter.verify_dataset_version` · **Source:** [experiments/tracking/dvc_adapter.py:37](../../../../experiments/tracking/dvc_adapter.py#L37)

**Inputs and outputs:**

- **Args:**

  ```text
  client: Optional read-only binding without an upload operation.
  dataset_root: Repository-published dataset directory named by its manifest hash.
  version: Approved named remote and full 40- or 64-digit Git revision.
  approved_remotes: Remote names from the caller's data authorization policy.
  ```

- **Returns:**

  ```text
  The shared manifest SHA-256.
  ```

- **Raises:**

  ```text
  TrackingError: If authorization, either identity, or tracking fails.
  OSError: If the local manifest cannot be read.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = verify_dataset_version(client=..., dataset_root=..., version=..., approved_remotes=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `DvcManifestClient.manifest_sha256`

**Kind:** method · **Status:** stable · **Owner:** `experiments.tracking.dvc_adapter`

**Purpose:** Read and hash only the manifest for the repository dataset ID.

**Exact API:** {py:obj}`experiments.tracking.dvc_adapter.DvcManifestClient.manifest_sha256` · **Source:** [experiments/tracking/dvc_adapter.py:24](../../../../experiments/tracking/dvc_adapter.py#L24)

**Inputs and outputs:**

- **Args:**

  ```text
  version: Approved remote name and full Git revision.
  dataset_id: SHA-256 naming the local dataset manifest.
  ```

- **Returns:**

  ```text
  SHA-256 of the remotely tracked manifest bytes at that revision.
  ```

**Observed usage:**

1. [production caller: `verify_dataset_version`](../../../../experiments/tracking/dvc_adapter.py#L70)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        raise TrackingError("DVC requires an immutable Git revision")
    digest = file_sha256(dataset_root / MANIFEST_NAME)
    if digest != dataset_root.name:
        raise TrackingError("DVC local manifest identity mismatch")
    try:
        remote_digest = client.manifest_sha256(version, digest)
    except Exception:
        raise TrackingError("DVC manifest lookup failed") from None
    if remote_digest != digest:
        raise TrackingError("DVC remote manifest identity mismatch")
    return digest
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`
