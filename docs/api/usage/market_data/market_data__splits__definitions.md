# Market data · `splits.definitions`

This page contains 17 public callable records owned by `market_data.splits.definitions`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `get_split_config`

**Kind:** function · **Status:** stable · **Owner:** `market_data.splits.definitions`

**Purpose:** Extract *train_end* / *test_start* from the run configuration.

**Exact API:** {py:obj}`market_data.splits.definitions.get_split_config` · **Source:** [market_data/splits/definitions.py:394](../../../../market_data/splits/definitions.py#L394)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Run configuration; ``data.split.train_end`` and ``data.split.test_start`` are read.
  ```

- **Returns:**

  ```text
  ``(train_end, test_start)`` as strings.
  ```

- **Raises:**

  ```text
  AttributeError: If the configuration has no ``data.split`` section.
  ```

**Observed usage:**

1. [test fixture: `test_get_split_config_reads_configured_dates_without_defaults`](../../../../tests/unit/market_data/test_data_split.py#L110)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                    "test_end": "2024-08-31",
                }
            }
        }
    )
    assert get_split_config(cfg) == ("2024-06-30", "2024-07-01")
    assert get_exposed_window_config(cfg) == ("2024-07-01", "2024-08-31")
    with pytest.raises(AttributeError):
        get_split_config(None)
```

2. [production caller: `reconstruct_reanalysis_datasets`](../../../../evaluation/reanalysis/datasets.py#L152)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        datasets=selected_datasets,
        end_inclusive=input_end,
    ).get(primary_symbol)

    cache_dir = Path(cfg.data.cache_dir)
    train_end, test_start = get_split_config(cfg)
    evaluation_start = (
        evaluation_period_start(cfg, testing_dataset_requested=not args.train_only_screen)
        or test_start
    )
    train_start = get_train_start_config(cfg)
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `make_train_mask`

**Kind:** function · **Status:** stable · **Owner:** `market_data.splits.definitions`

**Purpose:** Return a boolean mask for the inclusive configured training date range.

**Exact API:** {py:obj}`market_data.splits.definitions.make_train_mask` · **Source:** [market_data/splits/definitions.py:468](../../../../market_data/splits/definitions.py#L468)

**Inputs and outputs:**

- **Args:**

  ```text
  index: Bar timestamps, aligned with the returned mask.
  train_end: Last date of the training range, inclusive.
  train_start: Optional first date of the training range.
  ```

- **Returns:**

  ```text
  Boolean series indexed by ``index``; ``True`` marks training rows.
  ```

**Observed usage:**

1. [test fixture: `test_experiment_run_can_keep_causal_context_outside_fit_dates`](../../../../tests/unit/experiments/test_experiment_run_policy_overrides.py#L158)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert str(cfg.data.split.train_start) == "2025-01-02"
    context_index = pd.DatetimeIndex(
        ["2024-12-30 00:00", "2025-01-01 00:00", "2025-01-02 00:00"],
        tz="Europe/Helsinki",
    )
    fit_mask = make_train_mask(
        context_index,
        train_end=str(cfg.data.split.train_end),
        train_start=str(cfg.data.split.train_start),
    )
    assert fit_mask.tolist() == [False, False, True]
```

2. [test fixture: `test_inclusive_train_end_keeps_subsecond_rows_and_excludes_next_midnight`](../../../../tests/unit/market_data/test_data_split.py#L213)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        ]
    )
    bars = pd.DataFrame({"close": [1.0, 2.0]}, index=index)

    train, test, _, _ = split_train_test(bars, bars, "2025-12-31", "2026-01-01")
    mask = make_train_mask(index, "2025-12-31")

    assert train.index.equals(index[:1])
    assert test.index.equals(index[1:])
    assert mask.tolist() == [True, False]
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `split_train_test`

**Kind:** function · **Status:** stable · **Owner:** `market_data.splits.definitions`

**Purpose:** Split aligned bars + features into train (≤ *train_end*) and test (≥ *test_start*).

**Exact API:** {py:obj}`market_data.splits.definitions.split_train_test` · **Source:** [market_data/splits/definitions.py:262](../../../../market_data/splits/definitions.py#L262)

**Inputs and outputs:**

- **Args:**

  ```text
  bars: Market bars indexed by timestamp.
  features: Feature rows aligned to the market bars' index.
  train_end: Last date included in the training set (inclusive, full day).
  test_start: First date included in the test set (inclusive, midnight).
  train_start: Optional first date exposed to the training environment. Earlier rows
      remain available for causal feature warmup but are not training rows.
  ```

- **Returns:**

  ```text
  Tuple of ``train_bars``, ``test_bars``, ``train_features``, and
  ``test_features`` in that order.
  ```

**Observed usage:**

1. [test fixture: `test_smoke_fixture_spans_default_split`](../../../../tests/integration/test_scripts_smoke.py#L252)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_smoke_fixture_spans_default_split(tmp_path: Path) -> None:
    from market_data.splits.definitions import split_train_test

    bars = pd.read_csv(_make_bars_csv(tmp_path / "bars.csv"), index_col=0, parse_dates=True)
    features = bars.select_dtypes(include=["number"])
    train_bars, test_bars, _, _ = split_train_test(bars, features, "2025-12-31", "2026-01-01")
    assert not train_bars.empty
    assert not test_bars.empty
```

2. [test fixture: `test_train_max_date`](../../../../tests/unit/market_data/test_data_split.py#L45)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_train_max_date(self):
    tr_b, _, _, _ = split_train_test(self.bars, self.feat, "2025-12-31", "2026-01-01")
    assert tr_b.index.max() <= pd.Timestamp("2025-12-31", tz="Etc/GMT-3") + pd.Timedelta(days=1)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `ChronologicalIntervalSplit`

**Kind:** class · **Status:** stable · **Owner:** `market_data.splits.definitions`

**Purpose:** Resolved split assignments and counts, suitable for manifest serialization.

**Exact API:** {py:obj}`market_data.splits.definitions.ChronologicalIntervalSplit` · **Source:** [market_data/splits/definitions.py:59](../../../../market_data/splits/definitions.py#L59)

**Observed usage:**

1. [production caller: `split_chronological_intervals`](../../../../market_data/splits/definitions.py#L257)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            counts[role.name]["purged"],
            counts[role.name]["censored_unknown_end"],
        )
        for role in resolved
    )
    return ChronologicalIntervalSplit(
        tuple(resolved), tuple(assignments), role_counts, pre_context, outside_window
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `ChronologicalRole`

**Kind:** class · **Status:** stable · **Owner:** `market_data.splits.definitions`

**Purpose:** Named half-open role window for chronological sample assignment.

**Exact API:** {py:obj}`market_data.splits.definitions.ChronologicalRole` · **Source:** [market_data/splits/definitions.py:18](../../../../market_data/splits/definitions.py#L18)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = ChronologicalRole(...)
```

**Lifecycle context:** Named half-open role window for chronological sample assignment.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `IntervalAssignment`

**Kind:** class · **Status:** stable · **Owner:** `market_data.splits.definitions`

**Purpose:** Disposition of one input sample, indexed in the caller's input order.

**Exact API:** {py:obj}`market_data.splits.definitions.IntervalAssignment` · **Source:** [market_data/splits/definitions.py:38](../../../../market_data/splits/definitions.py#L38)

**Observed usage:**

1. [production caller: `split_chronological_intervals`](../../../../market_data/splits/definitions.py#L245)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            counts[role.name][status] += 1
        else:
            status = "purged"
            counts[role.name][status] += 1
        assignments.append(
            IntervalAssignment(position, decision, outcome_end, role.name if role else None, status)
        )

    role_counts = tuple(
        RoleSplitCounts(
            role.name,
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `ResolvedChronologicalRole`

**Kind:** class · **Status:** stable · **Owner:** `market_data.splits.definitions`

**Purpose:** Role window with original boundary text and UTC-normalized boundaries.

**Exact API:** {py:obj}`market_data.splits.definitions.ResolvedChronologicalRole` · **Source:** [market_data/splits/definitions.py:27](../../../../market_data/splits/definitions.py#L27)

**Observed usage:**

1. [production caller: `split_chronological_intervals`](../../../../market_data/splits/definitions.py#L204)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        start = _utc_timestamp(input_role.start, f"{input_role.name}.start")
        end = _utc_timestamp(input_role.end, f"{input_role.name}.end")
        if start >= end or (previous_end is not None and start < previous_end):
            raise ValueError("role windows must be non-empty and chronologically non-overlapping")
        resolved.append(
            ResolvedChronologicalRole(
                input_role.name, str(input_role.start), str(input_role.end), start, end
            )
        )
        names.add(input_role.name)
        previous_end = end

    assignments: list[IntervalAssignment] = []
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `RoleSplitCounts`

**Kind:** class · **Status:** stable · **Owner:** `market_data.splits.definitions`

**Purpose:** Explicit inclusion and exclusion totals for a named role.

**Exact API:** {py:obj}`market_data.splits.definitions.RoleSplitCounts` · **Source:** [market_data/splits/definitions.py:49](../../../../market_data/splits/definitions.py#L49)

**Observed usage:**

1. [production caller: `split_chronological_intervals`](../../../../market_data/splits/definitions.py#L249)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        assignments.append(
            IntervalAssignment(position, decision, outcome_end, role.name if role else None, status)
        )

    role_counts = tuple(
        RoleSplitCounts(
            role.name,
            counts[role.name]["included"],
            counts[role.name]["purged"],
            counts[role.name]["censored_unknown_end"],
        )
        for role in resolved
    )
    return ChronologicalIntervalSplit(
        tuple(resolved), tuple(assignments), role_counts, pre_context, outside_window
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `get_exposed_window_config`

**Kind:** function · **Status:** stable · **Owner:** `market_data.splits.definitions`

**Purpose:** Return the inclusive exposed window ``(start, end)`` that is labeled report-only.

**Exact API:** {py:obj}`market_data.splits.definitions.get_exposed_window_config` · **Source:** [market_data/splits/definitions.py:409](../../../../market_data/splits/definitions.py#L409)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Run configuration; ``data.split`` must define ``test_start`` and ``test_end``.
  ```

- **Returns:**

  ```text
  ``(start, end)`` as inclusive ``YYYY-MM-DD`` strings.
  ```

- **Raises:**

  ```text
  AttributeError: If the configuration has no ``data.split`` section.
  ```

**Observed usage:**

1. [test fixture: `test_base_config_exposed_window_is_the_report_only_window`](../../../../tests/research/test_score_rule_baselines_period_scope.py#L13)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_base_config_exposed_window_is_the_report_only_window() -> None:
    assert get_exposed_window_config(load_config()) == EXPOSED
```

2. [test fixture: `test_get_split_config_reads_configured_dates_without_defaults`](../../../../tests/unit/market_data/test_data_split.py#L111)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                }
            }
        }
    )
    assert get_split_config(cfg) == ("2024-06-30", "2024-07-01")
    assert get_exposed_window_config(cfg) == ("2024-07-01", "2024-08-31")
    with pytest.raises(AttributeError):
        get_split_config(None)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `get_split_config`

**Kind:** function · **Status:** stable · **Owner:** `market_data.splits.definitions`

**Purpose:** Extract *train_end* / *test_start* from the run configuration.

**Exact API:** {py:obj}`market_data.splits.definitions.get_split_config` · **Source:** [market_data/splits/definitions.py:394](../../../../market_data/splits/definitions.py#L394)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Run configuration; ``data.split.train_end`` and ``data.split.test_start`` are read.
  ```

- **Returns:**

  ```text
  ``(train_end, test_start)`` as strings.
  ```

- **Raises:**

  ```text
  AttributeError: If the configuration has no ``data.split`` section.
  ```

**Observed usage:**

1. [test fixture: `test_get_split_config_reads_configured_dates_without_defaults`](../../../../tests/unit/market_data/test_data_split.py#L110)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                    "test_end": "2024-08-31",
                }
            }
        }
    )
    assert get_split_config(cfg) == ("2024-06-30", "2024-07-01")
    assert get_exposed_window_config(cfg) == ("2024-07-01", "2024-08-31")
    with pytest.raises(AttributeError):
        get_split_config(None)
```

2. [production caller: `reconstruct_reanalysis_datasets`](../../../../evaluation/reanalysis/datasets.py#L152)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        datasets=selected_datasets,
        end_inclusive=input_end,
    ).get(primary_symbol)

    cache_dir = Path(cfg.data.cache_dir)
    train_end, test_start = get_split_config(cfg)
    evaluation_start = (
        evaluation_period_start(cfg, testing_dataset_requested=not args.train_only_screen)
        or test_start
    )
    train_start = get_train_start_config(cfg)
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `get_train_start_config`

**Kind:** function · **Status:** stable · **Owner:** `market_data.splits.definitions`

**Purpose:** Read the optional first train date without changing legacy split config.

**Exact API:** {py:obj}`market_data.splits.definitions.get_train_start_config` · **Source:** [market_data/splits/definitions.py:432](../../../../market_data/splits/definitions.py#L432)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Run configuration; ``data.split.train_start`` is read.
  ```

- **Returns:**

  ```text
  The date as a string, or ``None`` when the key is missing, null, or blank.
  ```

**Observed usage:**

1. [test fixture: `test_optional_train_start_config_treats_missing_and_blank_as_unset`](../../../../tests/unit/market_data/test_data_split.py#L192)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_optional_train_start_config_treats_missing_and_blank_as_unset() -> None:
    assert get_train_start_config(None) is None
    assert (
        get_train_start_config(OmegaConf.create({"data": {"split": {"train_start": "   "}}}))
        is None
    )
    assert (
        get_train_start_config(OmegaConf.create({"data": {"split": {"train_start": "2025-01-01"}}}))
        == "2025-01-01"
    )
```

2. [production caller: `reconstruct_reanalysis_datasets`](../../../../evaluation/reanalysis/datasets.py#L157)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    train_end, test_start = get_split_config(cfg)
    evaluation_start = (
        evaluation_period_start(cfg, testing_dataset_requested=not args.train_only_screen)
        or test_start
    )
    train_start = get_train_start_config(cfg)
    source_cache_replay_path: Path | None = None
    train_feature_snapshot_path: Path | None = None
    if args.train_only_feature_snapshot:
        features, train_feature_snapshot_path, evaluated_feature_cache_file_sha256 = (
            _load_train_only_feature_snapshot(
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `get_training_window_config`

**Kind:** function · **Status:** stable · **Owner:** `market_data.splits.definitions`

**Purpose:** Return the inclusive training window ``(first_date, last_date)`` from the configuration.

**Exact API:** {py:obj}`market_data.splits.definitions.get_training_window_config` · **Source:** [market_data/splits/definitions.py:448](../../../../market_data/splits/definitions.py#L448)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Run configuration; ``data.split.train_start`` and ``data.split.train_end`` are read.
  ```

- **Returns:**

  ```text
  ``(first_date, last_date)`` as ``YYYY-MM-DD`` strings. Exclusive ends are derived with
  ``inclusive_date_exclusive_end``.
  ```

- **Raises:**

  ```text
  ValueError: If ``data.split.train_start`` is not set.
  ```

**Observed usage:**

1. [test fixture: `test_training_window_comes_from_configured_train_start_and_end`](../../../../tests/unit/market_data/test_data_split.py#L131)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                }
            }
        }
    )

    assert get_training_window_config(cfg) == ("2024-12-30", "2025-12-31")
    assert inclusive_date_exclusive_end("2025-12-31", None) == pd.Timestamp("2026-01-01")

    cfg.data.split.train_start = None
    with pytest.raises(ValueError, match="train_start"):
        get_training_window_config(cfg)
```

2. [test fixture: `test_base_config_training_window_matches_the_frozen_design`](../../../../tests/unit/market_data/test_data_split.py#L143)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_base_config_training_window_matches_the_frozen_design():
    from configuration import load_config

    assert get_training_window_config(load_config()) == ("2024-12-30", "2025-12-31")
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `make_train_mask`

**Kind:** function · **Status:** stable · **Owner:** `market_data.splits.definitions`

**Purpose:** Return a boolean mask for the inclusive configured training date range.

**Exact API:** {py:obj}`market_data.splits.definitions.make_train_mask` · **Source:** [market_data/splits/definitions.py:468](../../../../market_data/splits/definitions.py#L468)

**Inputs and outputs:**

- **Args:**

  ```text
  index: Bar timestamps, aligned with the returned mask.
  train_end: Last date of the training range, inclusive.
  train_start: Optional first date of the training range.
  ```

- **Returns:**

  ```text
  Boolean series indexed by ``index``; ``True`` marks training rows.
  ```

**Observed usage:**

1. [test fixture: `test_experiment_run_can_keep_causal_context_outside_fit_dates`](../../../../tests/unit/experiments/test_experiment_run_policy_overrides.py#L158)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert str(cfg.data.split.train_start) == "2025-01-02"
    context_index = pd.DatetimeIndex(
        ["2024-12-30 00:00", "2025-01-01 00:00", "2025-01-02 00:00"],
        tz="Europe/Helsinki",
    )
    fit_mask = make_train_mask(
        context_index,
        train_end=str(cfg.data.split.train_end),
        train_start=str(cfg.data.split.train_start),
    )
    assert fit_mask.tolist() == [False, False, True]
```

2. [test fixture: `test_inclusive_train_end_keeps_subsecond_rows_and_excludes_next_midnight`](../../../../tests/unit/market_data/test_data_split.py#L213)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        ]
    )
    bars = pd.DataFrame({"close": [1.0, 2.0]}, index=index)

    train, test, _, _ = split_train_test(bars, bars, "2025-12-31", "2026-01-01")
    mask = make_train_mask(index, "2025-12-31")

    assert train.index.equals(index[:1])
    assert test.index.equals(index[1:])
    assert mask.tolist() == [True, False]
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `split_bars`

**Kind:** function · **Status:** stable · **Owner:** `market_data.splits.definitions`

**Purpose:** Split a single bar frame on the same date boundaries as ``split_train_test``.

**Exact API:** {py:obj}`market_data.splits.definitions.split_bars` · **Source:** [market_data/splits/definitions.py:321](../../../../market_data/splits/definitions.py#L321)

**Inputs and outputs:**

- **Args:**

  ```text
  bars: Market bars indexed by timestamp.
  train_end: Last date included in the training set (inclusive, full local calendar day).
  test_start: First date included in the test set (inclusive, midnight).
  train_start: Optional first date of the training set; earlier rows are excluded from both
      returned frames.
  ```

- **Returns:**

  ```text
  ``(train_bars, test_bars)``.
  ```

**Observed usage:**

1. [test fixture: `test_split_bars_matches_split_train_test`](../../../../tests/unit/market_data/test_data_split.py#L168)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_split_bars_matches_split_train_test() -> None:
    bars = pd.concat(
        [
            _make_bars("2025-12-30", "2025-12-31"),
            _make_bars("2026-01-01", "2026-01-02"),
        ]
    )
    tr, te = split_bars(bars, "2025-12-31", "2026-01-01")
    tr_b, te_b, _, _ = split_train_test(bars, bars, "2025-12-31", "2026-01-01")
    assert tr.index.equals(tr_b.index)
    assert te.index.equals(te_b.index)
```

2. [production caller: `reconstruct_reanalysis_datasets`](../../../../evaluation/reanalysis/datasets.py#L274)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    train_bars, test_bars, train_features, test_features = split_train_test(
        primary_m1, features, train_end, evaluation_start, train_start
    )
    train_secondary = test_secondary = None
    if secondary_m1 is not None and not secondary_m1.empty:
        train_secondary, test_secondary = split_bars(
            secondary_m1, train_end, evaluation_start, train_start
        )
    evaluated_datasets = _evaluation_dataset_records(
        train_bars=train_bars,
        train_features=train_features,
        test_bars=test_bars,
        test_features=test_features,
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `split_chronological_intervals`

**Kind:** function · **Status:** stable · **Owner:** `market_data.splits.definitions`

**Purpose:** Assign samples to ordered half-open roles and purge outcome crossings.

**Exact API:** {py:obj}`market_data.splits.definitions.split_chronological_intervals` · **Source:** [market_data/splits/definitions.py:163](../../../../market_data/splits/definitions.py#L163)

**Inputs and outputs:**

- **Args:**

  ```text
  decision_times: Timezone-aware decision timestamps in input row order.
  outcome_end_times: Matching timezone-aware ends or None when unknown/censored.
  roles: Non-overlapping chronological windows in caller-specified order.
  ```

- **Returns:**

  ```text
  Immutable assignments, resolved UTC boundaries, and exact counts.
  ```

- **Raises:**

  ```text
  ValueError: If the two timestamp sequences differ in length, ``roles`` is empty, role names
      are blank or repeated, a role window is empty or overlaps the previous one, any
      timestamp
      is missing or timezone-naive, or an outcome ends before its decision.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = split_chronological_intervals(decision_times=..., outcome_end_times=..., roles=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `split_train_test`

**Kind:** function · **Status:** stable · **Owner:** `market_data.splits.definitions`

**Purpose:** Split aligned bars + features into train (≤ *train_end*) and test (≥ *test_start*).

**Exact API:** {py:obj}`market_data.splits.definitions.split_train_test` · **Source:** [market_data/splits/definitions.py:262](../../../../market_data/splits/definitions.py#L262)

**Inputs and outputs:**

- **Args:**

  ```text
  bars: Market bars indexed by timestamp.
  features: Feature rows aligned to the market bars' index.
  train_end: Last date included in the training set (inclusive, full day).
  test_start: First date included in the test set (inclusive, midnight).
  train_start: Optional first date exposed to the training environment. Earlier rows
      remain available for causal feature warmup but are not training rows.
  ```

- **Returns:**

  ```text
  Tuple of ``train_bars``, ``test_bars``, ``train_features``, and
  ``test_features`` in that order.
  ```

**Observed usage:**

1. [test fixture: `test_smoke_fixture_spans_default_split`](../../../../tests/integration/test_scripts_smoke.py#L252)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_smoke_fixture_spans_default_split(tmp_path: Path) -> None:
    from market_data.splits.definitions import split_train_test

    bars = pd.read_csv(_make_bars_csv(tmp_path / "bars.csv"), index_col=0, parse_dates=True)
    features = bars.select_dtypes(include=["number"])
    train_bars, test_bars, _, _ = split_train_test(bars, features, "2025-12-31", "2026-01-01")
    assert not train_bars.empty
    assert not test_bars.empty
```

2. [test fixture: `test_train_max_date`](../../../../tests/unit/market_data/test_data_split.py#L45)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_train_max_date(self):
    tr_b, _, _, _ = split_train_test(self.bars, self.feat, "2025-12-31", "2026-01-01")
    assert tr_b.index.max() <= pd.Timestamp("2025-12-31", tz="Etc/GMT-3") + pd.Timedelta(days=1)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `ChronologicalIntervalSplit.to_manifest`

**Kind:** method · **Status:** stable · **Owner:** `market_data.splits.definitions`

**Purpose:** Serialize resolved boundaries, counts, and row dispositions.

**Exact API:** {py:obj}`market_data.splits.definitions.ChronologicalIntervalSplit.to_manifest` · **Source:** [market_data/splits/definitions.py:68](../../../../market_data/splits/definitions.py#L68)

**Inputs and outputs:**

- **Args:**

  ```text
  sample_ids: Optional stable identities aligned to assignments.
  ```

- **Returns:**

  ```text
  JSON-compatible split manifest.
  ```

- **Raises:**

  ```text
  ValueError: If ``sample_ids`` is given and does not hold one unique non-empty string per
      assignment.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = ChronologicalIntervalSplit(...)
result = instance.to_manifest(sample_ids=...)
```

**Lifecycle context:** This callable participates in `ChronologicalIntervalSplit`: Resolved split assignments and counts, suitable for manifest serialization. Related public lifecycle methods: {py:obj}`market_data.splits.definitions.ChronologicalIntervalSplit.to_manifest`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
