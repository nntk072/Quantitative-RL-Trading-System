# Artifacts · `manifest`

This page contains 3 public callable records owned by `artifacts.manifest`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `ArtifactManifest`

**Kind:** class · **Status:** stable · **Owner:** `artifacts.manifest`

**Purpose:** Provenance and retention metadata associated with a stored artifact.

**Exact API:** {py:obj}`artifacts.manifest.ArtifactManifest` · **Source:** [artifacts/manifest.py:14](../../../../artifacts/manifest.py#L14)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `test_manifest_rejects_invalid_identity_fields`](../../../../tests/unit/artifacts/test_artifact_lifecycle.py#L225)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_manifest_rejects_invalid_identity_fields(values, message) -> None:
    with pytest.raises(ValueError, match=message):
        ArtifactManifest(**values)
```

2. [test fixture: `test_manifest_rejects_invalid_metadata_shapes`](../../../../tests/unit/artifacts/test_artifact_lifecycle.py#L280)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_manifest_rejects_invalid_metadata_shapes(changes, message: str) -> None:
    values = {
        "kind": "run",
        "artifact_id": "run:1",
        "created_at": "2026-11-26T00:00:00+00:00",
        "retention": RetentionClass.RUN_RETAINED,
        "parents": (),
        "provenance": {},
    }
    values.update(changes)

    with pytest.raises(ValueError, match=message):
        ArtifactManifest(**values)  # type: ignore[arg-type]
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `ArtifactManifest.read`

**Kind:** method · **Status:** stable · **Owner:** `artifacts.manifest`

**Purpose:** Read and validate a manifest from disk.

**Exact API:** {py:obj}`artifacts.manifest.ArtifactManifest.read` · **Source:** [artifacts/manifest.py:65](../../../../artifacts/manifest.py#L65)

**Inputs and outputs:**

- **Args:**

  ```text
  path: Manifest file to parse.
  ```

- **Returns:**

  ```text
  Parsed artifact manifest.
  ```

- **Raises:**

  ```text
  ValueError: If the file is not a manifest mapping or has invalid retention,
      parents, or fields.
  ```

**Observed usage:**

1. [test fixture: `test_manifest_read_requires_a_mapping_root`](../../../../tests/unit/artifacts/test_artifact_lifecycle.py#L233)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_manifest_read_requires_a_mapping_root(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="root must be a mapping"):
        ArtifactManifest.read(path)
```

2. [test fixture: `test_manifest_read_rejects_unknown_fields`](../../../../tests/unit/artifacts/test_artifact_lifecycle.py#L244)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_manifest_read_rejects_unknown_fields(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps({"kind": "run", "artifact_id": "run:1", "unowned_field": True}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="fields are invalid"):
        ArtifactManifest.read(path)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `ArtifactManifest.to_dict`

**Kind:** method · **Status:** stable · **Owner:** `artifacts.manifest`

**Purpose:** Return the manifest as a JSON-compatible mapping.

**Exact API:** {py:obj}`artifacts.manifest.ArtifactManifest.to_dict` · **Source:** [artifacts/manifest.py:54](../../../../artifacts/manifest.py#L54)

**Inputs and outputs:**

- **Returns:**

  ```text
  Field mapping with ``retention`` rendered as its string value.
  ```

**Observed usage:**

1. [production caller: `promote_and_publish_baseline`](../../../../experiments/registry/baseline_promotion.py#L223)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    promoted_path = Path(destination).resolve()
    if promoted_path.exists():
        stored_manifest = ArtifactManifest.read(promoted_path / "manifest.json")
        stored_data = stored_manifest.to_dict()
        requested_data = manifest.to_dict()
        stored_promotion = stored_data["provenance"].pop("promotion", None)
        if (
            stored_data != requested_data
            or not isinstance(stored_promotion, dict)
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`
