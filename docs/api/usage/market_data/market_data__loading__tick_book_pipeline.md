# Market data · `loading.tick_book_pipeline`

This page contains 2 public callable records owned by `market_data.loading.tick_book_pipeline`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `build_tick_books`

**Kind:** function · **Status:** stable · **Owner:** `market_data.loading.tick_book_pipeline`

**Purpose:** Build (or load from cache) a ``TickBook`` for each selected symbol.

**Exact API:** {py:obj}`market_data.loading.tick_book_pipeline.build_tick_books` · **Source:** [market_data/loading/tick_book_pipeline.py:23](../../../../market_data/loading/tick_book_pipeline.py#L23)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Run configuration; ``data.*`` and ``costs.use_tick_execution`` are read.
  force: Rebuild every book instead of loading a valid cache.
  symbols: Optional subset of configured symbols to load; duplicates are ignored.
  datasets: Optional subset of configured dataset names to include.
  end_inclusive: Optional last local calendar date returned to the caller. When given, the
      cache is bypassed and books are cut at that date.
  ```

- **Returns:**

  ```text
  Mapping from each selected symbol to its ``TickBook``, or ``None`` when unavailable.
  ```

- **Raises:**

  ```text
  ValueError: If a requested symbol or dataset is not configured, or a symbol's tick
      partitions overlap or are out of order.
  UnorderedTickSourceError: If a cutoff-bounded tick source is not chronological.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = build_tick_books(cfg=..., force=..., symbols=..., datasets=..., end_inclusive=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `build_tick_books`

**Kind:** function · **Status:** stable · **Owner:** `market_data.loading.tick_book_pipeline`

**Purpose:** Build (or load from cache) a ``TickBook`` for each selected symbol.

**Exact API:** {py:obj}`market_data.loading.tick_book_pipeline.build_tick_books` · **Source:** [market_data/loading/tick_book_pipeline.py:23](../../../../market_data/loading/tick_book_pipeline.py#L23)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Run configuration; ``data.*`` and ``costs.use_tick_execution`` are read.
  force: Rebuild every book instead of loading a valid cache.
  symbols: Optional subset of configured symbols to load; duplicates are ignored.
  datasets: Optional subset of configured dataset names to include.
  end_inclusive: Optional last local calendar date returned to the caller. When given, the
      cache is bypassed and books are cut at that date.
  ```

- **Returns:**

  ```text
  Mapping from each selected symbol to its ``TickBook``, or ``None`` when unavailable.
  ```

- **Raises:**

  ```text
  ValueError: If a requested symbol or dataset is not configured, or a symbol's tick
      partitions overlap or are out of order.
  UnorderedTickSourceError: If a cutoff-bounded tick source is not chronological.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = build_tick_books(cfg=..., force=..., symbols=..., datasets=..., end_inclusive=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
