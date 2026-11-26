# Artifacts · `inventory`

This page contains 6 public callable records owned by `artifacts.inventory`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `InventoryEntry`

**Kind:** class · **Status:** stable · **Owner:** `artifacts.inventory`

**Purpose:** Observed state of one file, directory, or symbolic link under an inventoried root.

**Exact API:** {py:obj}`artifacts.inventory.InventoryEntry` · **Source:** [artifacts/inventory.py:30](../../../../artifacts/inventory.py#L30)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `_describe`](../../../../artifacts/inventory.py#L196)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        if verify:
            sha256 = file_sha256(path)
    elif kind == "directory":
        index_state = _index_state(path, verify=verify)
        manifest_state, retention = _manifest_state(path)
    return InventoryEntry(
        path=relative,
        kind=kind,
        owner_uid=info.st_uid,
        owner_gid=info.st_gid,
        size=size,
        sha256=sha256,
        symlink_target=target,
        dangling=dangling,
        escapes_root=escapes,
        index_state=index_state,
        manifest_state=manifest_state,
        retention=retention,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `RetentionInventory`

**Kind:** class · **Status:** stable · **Owner:** `artifacts.inventory`

**Purpose:** Inventory of every entry under one root, sorted by relative path.

**Exact API:** {py:obj}`artifacts.inventory.RetentionInventory` · **Source:** [artifacts/inventory.py:76](../../../../artifacts/inventory.py#L76)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `inventory_tree`](../../../../artifacts/inventory.py#L240)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def inventory_tree(root: str | Path, *, verify: bool = True) -> RetentionInventory:
    base = Path(root).resolve()
    if not base.is_dir():
        raise NotADirectoryError(str(base))
    entries = [_describe(base, ".", base, verify=verify)]
    for current, dirnames, filenames in os.walk(base, followlinks=False):
        current_path = Path(current)
        for name in (*dirnames, *filenames):
            child = current_path / name
            relative = child.relative_to(base).as_posix()
            entries.append(_describe(child, relative, base, verify=verify))
    entries.sort(key=lambda entry: entry.path)
    return RetentionInventory(root=str(base), entries=tuple(entries))
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `inventory_tree`

**Kind:** function · **Status:** stable · **Owner:** `artifacts.inventory`

**Purpose:** Inventory every entry below ``root`` without changing anything on disk.

**Exact API:** {py:obj}`artifacts.inventory.inventory_tree` · **Source:** [artifacts/inventory.py:212](../../../../artifacts/inventory.py#L212)

**Inputs and outputs:**

- **Args:**

  ```text
  root: Directory to inventory. It is resolved before the scan.
  verify: Whether to hash regular files and re-verify file indexes.
  ```

- **Returns:**

  ```text
  Inventory of the root and every entry below it.
  ```

- **Raises:**

  ```text
  NotADirectoryError: ``root`` is not a directory.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = inventory_tree(root=..., verify=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `InventoryEntry.is_problem`

**Kind:** method · **Status:** stable · **Owner:** `artifacts.inventory`

**Purpose:** Report whether this entry needs review before any retention decision.

**Exact API:** {py:obj}`artifacts.inventory.InventoryEntry.is_problem` · **Source:** [artifacts/inventory.py:62](../../../../artifacts/inventory.py#L62)

**Inputs and outputs:**

- **Returns:**

  ```text
  True for a dangling or escaping link, or a directory whose index or manifest is invalid.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = InventoryEntry(...)
value = instance.is_problem
```

**Lifecycle context:** This callable participates in `InventoryEntry`: Observed state of one file, directory, or symbolic link under an inventoried root. Related public lifecycle methods: {py:obj}`artifacts.inventory.InventoryEntry.is_problem`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `RetentionInventory.problems`

**Kind:** method · **Status:** stable · **Owner:** `artifacts.inventory`

**Purpose:** Return the entries that need review.

**Exact API:** {py:obj}`artifacts.inventory.RetentionInventory.problems` · **Source:** [artifacts/inventory.py:87](../../../../artifacts/inventory.py#L87)

**Inputs and outputs:**

- **Returns:**

  ```text
  Entries flagged by :attr:`InventoryEntry.is_problem`, in path order.
  ```

**Observed usage:**

1. [test fixture: `test_inventory_declares_indexed_artifact_state_and_retention`](../../../../tests/unit/artifacts/test_artifact_inventory.py#L85)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_inventory_declares_indexed_artifact_state_and_retention(tmp_path: Path) -> None:
    root = tmp_path / "store"
    _artifact(root)

    inventory = inventory_tree(root)

    artifact = _entry(inventory, "candidate-v1")
    assert artifact.kind == "directory"
    assert artifact.index_state == "valid"
    assert artifact.manifest_state == "valid"
    assert artifact.retention == "baseline-promotable"
    assert inventory.problems() == ()
```

2. [test fixture: `test_inventory_flags_checksum_corruption_without_repairing_it`](../../../../tests/unit/artifacts/test_artifact_inventory.py#L102)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    state = _entry(inventory, "candidate-v1").index_state
    assert state is not None and state.startswith("invalid: ArtifactChecksumError")
    assert "payload/metrics.json" in state
    assert target.read_bytes() == bytes(corrupted)
    assert _entry(inventory, "candidate-v1") in inventory.problems()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `RetentionInventory.to_dict`

**Kind:** method · **Status:** stable · **Owner:** `artifacts.inventory`

**Purpose:** Return the inventory as a JSON-compatible mapping.

**Exact API:** {py:obj}`artifacts.inventory.RetentionInventory.to_dict` · **Source:** [artifacts/inventory.py:95](../../../../artifacts/inventory.py#L95)

**Inputs and outputs:**

- **Returns:**

  ```text
  Mapping with the root and a list of entry mappings.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = RetentionInventory(...)
result = instance.to_dict()
```

**Lifecycle context:** This callable participates in `RetentionInventory`: Inventory of every entry under one root, sorted by relative path. Related public lifecycle methods: {py:obj}`artifacts.inventory.RetentionInventory.problems`, {py:obj}`artifacts.inventory.RetentionInventory.to_dict`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`
