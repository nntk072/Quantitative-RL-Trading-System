# Training · `configuration.variant_registry`

This page contains 1 public callable records owned by `training.configuration.variant_registry`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `legacy_facts`

**Kind:** function · **Status:** compatibility-only · **Owner:** `training.configuration.variant_registry`

**Purpose:** Build selection facts from a legacy resolution and its effective overrides.

**Exact API:** {py:obj}`training.configuration.variant_registry.legacy_facts` · **Source:** [training/configuration/variant_registry.py:1203](../../../../training/configuration/variant_registry.py#L1203)

**Inputs and outputs:**

- **Args:**

  ```text
  resolved: Output of the legacy variant resolver.
  overrides: Normalized effective overrides.
  ```

- **Returns:**

  ```text
  Facts keyed by resolved field name and ``override.<key>``.
  ```

**Observed usage:**

1. [production caller: `resolve_effective_variant`](../../../../training/configuration/variant_resolution.py#L572)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            f"{name}: experiment fold {defaults['train_end']}/{defaults['test_start']} does not "
            f"match data.split {config_train_end}/{config_test_start}"
        )
    overrides = overlay_overrides({}, overrides_items)
    try:
        selection = select_components(active, legacy_facts(legacy, overrides))
    except RegistryError as exc:
        raise VariantError(f"{name}: {exc}") from exc

    parameters: dict[str, dict[str, Any]] = {
        "fold": {"train_end": config_train_end, "test_start": config_test_start}
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/training/index`
