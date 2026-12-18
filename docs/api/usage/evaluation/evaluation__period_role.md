# Evaluation · `period_role`

This page contains 3 public callable records owned by `evaluation.period_role`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `evaluation_input_end`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.period_role`

**Purpose:** Return the last date a run may load for its declared evaluation role.

**Exact API:** {py:obj}`evaluation.period_role.evaluation_input_end` · **Source:** [evaluation/period_role.py:110](../../../../evaluation/period_role.py#L110)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved configuration containing evaluation and split boundaries.
  testing_dataset_requested: Whether the caller loads the testing dataset.
  ```

- **Returns:**

  ```text
  Inclusive final loaded date, or ``None`` when the report interval is loaded.
  ```

- **Raises:**

  ```text
  ValueError: If the role or any required chronology boundary is invalid.
  ```

**Observed usage:**

1. [test fixture: `test_development_validation_caps_loaded_data_at_its_end`](../../../../tests/unit/evaluation/test_period_role.py#L34)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        }
    )

    assert evaluation_period_role(cfg) == "development_validation"
    assert evaluation_period_start(cfg) == "2025-10-27"
    assert evaluation_input_end(cfg) == "2025-12-23"
```

2. [test fixture: `test_development_validation_rejects_source_window_starting_after_decisions`](../../../../tests/unit/evaluation/test_period_role.py#L58)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            },
        }
    )

    with pytest.raises(ValueError, match="testing.start_date must not follow"):
        evaluation_input_end(cfg)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `evaluation_period_role`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.period_role`

**Purpose:** Return the validated role assigned to the configured evaluation period.

**Exact API:** {py:obj}`evaluation.period_role.evaluation_period_role` · **Source:** [evaluation/period_role.py:29](../../../../evaluation/period_role.py#L29)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved configuration containing the evaluation settings.
  ```

- **Returns:**

  ```text
  The configured development-validation or final-report-only role.
  ```

- **Raises:**

  ```text
  ValueError: If the configured role is not supported.
  ```

**Observed usage:**

1. [test fixture: `test_development_validation_caps_loaded_data_at_its_end`](../../../../tests/unit/evaluation/test_period_role.py#L32)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                }
            },
        }
    )

    assert evaluation_period_role(cfg) == "development_validation"
    assert evaluation_period_start(cfg) == "2025-10-27"
    assert evaluation_input_end(cfg) == "2025-12-23"
```

2. [test fixture: `test_final_report_role_uses_configured_dataset_horizon`](../../../../tests/unit/evaluation/test_period_role.py#L137)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                }
            },
        }
    )

    assert evaluation_period_role(cfg) == "final_report_only"
    assert evaluation_period_start(cfg) == "2026-01-01"
    assert evaluation_input_end(cfg) is None
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `evaluation_period_start`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.period_role`

**Purpose:** Return the first decision date for the configured evaluation role.

**Exact API:** {py:obj}`evaluation.period_role.evaluation_period_start` · **Source:** [evaluation/period_role.py:50](../../../../evaluation/period_role.py#L50)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved configuration containing evaluation and split boundaries.
  testing_dataset_requested: Whether the caller loads the testing dataset.
  ```

- **Returns:**

  ```text
  Inclusive first decision date, or ``None`` for development-only runs.
  ```

- **Raises:**

  ```text
  ValueError: If the test or development dates are missing or not ``YYYY-MM-DD``, or the
      development period is out of order with the training end or with its own end date.
  ```

**Observed usage:**

1. [test fixture: `test_apply_test_window_override_replaces_only_the_scored_split`](../../../../tests/unit/evaluation/test_eval_run_provenance.py#L833)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    assert cfg.data.split.test_start == "2026-04-01"
    assert cfg.data.split.test_end == "2026-10-16"
    assert cfg.data.split.train_end == "2025-12-31"
    assert cfg.evaluation.period_role == "final_report_only"
    assert evaluation_period_start(cfg) == "2026-04-01"
```

2. [test fixture: `test_development_validation_caps_loaded_data_at_its_end`](../../../../tests/unit/evaluation/test_period_role.py#L33)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            },
        }
    )

    assert evaluation_period_role(cfg) == "development_validation"
    assert evaluation_period_start(cfg) == "2025-10-27"
    assert evaluation_input_end(cfg) == "2025-12-23"
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
