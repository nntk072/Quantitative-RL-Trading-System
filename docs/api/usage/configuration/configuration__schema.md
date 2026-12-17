# Configuration · `schema`

This page contains 1 public callable records owned by `configuration.schema`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `ConfigSchemaError`

**Kind:** class · **Status:** stable · **Owner:** `configuration.schema`

**Purpose:** Raised when configuration data violates the repository schema.

**Exact API:** {py:obj}`configuration.schema.ConfigSchemaError` · **Source:** [configuration/schema.py:52](../../../../configuration/schema.py#L52)

**Observed usage:**

1. [production caller: `_matches_nullable_kind`](../../../../configuration/schema.py#L49)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _matches_nullable_kind(value: Any, kind: str) -> bool:
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "str":
        return isinstance(value, str)
    if kind == "list[str]":
        return isinstance(value, list) and all(isinstance(item, str) for item in value)
    raise ConfigSchemaError(f"unsupported nullable schema kind: {kind}")
```

2. [production caller: `reject_unknown_keys`](../../../../configuration/schema.py#L112)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    schema_root = schema if _schema_root is None else _schema_root
    unknown = sorted(set(values) - set(schema))
    if unknown:
        raise ConfigSchemaError(f"unknown keys at {path}: {unknown}")
    for key, value in values.items():
        schema_value = schema[key]
        if (
            isinstance(schema_value, str)
            and schema_value.startswith("${")
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/configuration`
- Generated package reference: {doc}`../../generated/configuration/index`
