# Evaluation · `candidate_outcomes`

This page contains 9 public callable records owned by `evaluation.candidate_outcomes`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `CandidateBinaryLabel`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.candidate_outcomes`

**Purpose:** Binary label for one resolved candidate outcome.

**Exact API:** {py:obj}`evaluation.candidate_outcomes.CandidateBinaryLabel` · **Source:** [evaluation/candidate_outcomes.py:404](../../../../evaluation/candidate_outcomes.py#L404)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `candidate_supervised_label`](../../../../evaluation/candidate_outcomes.py#L526)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert outcome.exit_time is not None and outcome.net_r is not None
    decision_at = _timestamp_ns(proposal.valid_from, "valid_from")
    outcome_end_at = _timestamp_ns(outcome.exit_time, "exit_time")
    if outcome_end_at < decision_at:
        raise ValueError("outcome cannot end before the proposal decision")
    return CandidateBinaryLabel(
        proposal_id=proposal.proposal_id,
        decision_at=proposal.valid_from,
        outcome_end_at=outcome.exit_time,
        target=criterion.evaluate(outcome.net_r),
        net_r=outcome.net_r,
        criterion_id=criterion.criterion_id,
        criterion_input_unit=criterion.input_unit,
        outcome_id=outcome.outcome_id,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `CandidateConditionalOutcome`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.candidate_outcomes`

**Purpose:** One fixed-proposal, fixed-bracket outcome with explicit missingness.

**Exact API:** {py:obj}`evaluation.candidate_outcomes.CandidateConditionalOutcome` · **Source:** [evaluation/candidate_outcomes.py:119](../../../../evaluation/candidate_outcomes.py#L119)

**Observed usage:**

1. [test fixture: `build_synthetic_registered_samples`](../../../../tests/integration/evaluation/test_supervised_candidate_controls.py#L1170)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            mapping = horizon_mapping_resolver(proposal)
            assert mapping.mapping_id == mapping_ids[proposal.proposal_id]
            assert mapping.cutoff_at == proposal_cutoffs[proposal.proposal_id]
            resolved_mapping_ids.add(mapping.mapping_id)
            split, net_r = samples_by_proposal[proposal.proposal_id]
            outcome = CandidateConditionalOutcome(
                proposal_id=proposal.proposal_id,
                status="filled_resolved",
                evaluated_until=mapping.cutoff_at,
                order_expires_at=proposal.expires_at,
                stop_choice="synthetic_stop",
                target_choice="synthetic_target",
                fill_time=proposal.valid_from,
                fill_price=proposal.proposed_entry_price,
                exit_time=mapping.cutoff_at,
                exit_price=proposal.proposed_entry_price + net_r * 10.0,
                exit_reason="tp" if net_r > 0 else "sl",
                net_r=net_r,
                horizon_mapping_id=mapping.mapping_id,
                horizon_cutoff_at=mapping.cutoff_at,
                horizon_bar_grid_sha256=mapping.bar_grid_sha256,
            )
            label = candidate_supervised_label(proposal, outcome, label_criterion)
            assert label is not None
            records.append(
                {
                    "split_tag": split,
# … caller assertions omitted …
```

2. [test fixture: `_outcome`](../../../../tests/unit/evaluation/test_candidate_boundary_contracts.py#L61)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "exit_price": 102.0,
        "exit_reason": "tp",
        "net_r": 1.0,
    }
    values.update(overrides)
    return CandidateConditionalOutcome(**values)  # type: ignore[arg-type]
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `CandidateLabelCriterion`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.candidate_outcomes`

**Purpose:** Registered evaluator for a resolved net-return input and its declared unit.

**Exact API:** {py:obj}`evaluation.candidate_outcomes.CandidateLabelCriterion` · **Source:** [evaluation/candidate_outcomes.py:359](../../../../evaluation/candidate_outcomes.py#L359)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `test_candidate_outcome_replay_uses_one_persisted_fixed_bracket`](../../../../tests/integration/evaluation/test_candidate_outcome_replay.py#L197)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    manifest = replay.build_outcome_ledger(
        config_path=replay.ROOT / "config/base/default.yaml",
        proposal_dir=proposal_dir,
        coverage_dir=coverage_dir,
        output_dir=output_dir,
        label_criterion=CandidateLabelCriterion(
            "synthetic-test-positive-v1",
            "R",
            lambda value, unit: int(unit == "R" and value > 0.0),
        ),
        horizon_mapping_resolver=lambda _proposal: horizon_mapping,
        bar_grid=bar_grid,
    )

    assert len(calls) == 1
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `CandidateLabelSplit`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.candidate_outcomes`

**Purpose:** Chronological candidate labels, retaining rows excluded by outcome timing.

**Exact API:** {py:obj}`evaluation.candidate_outcomes.CandidateLabelSplit` · **Source:** [evaluation/candidate_outcomes.py:480](../../../../evaluation/candidate_outcomes.py#L480)

**Observed usage:**

1. [production caller: `partition_candidate_labels`](../../../../evaluation/candidate_outcomes.py#L607)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            destination = validation if assignment.status == "included" else purged_validation
        else:
            destination = outside_window
        destination.append(label)

    return CandidateLabelSplit(
        training=tuple(training),
        validation=tuple(validation),
        purged_training=tuple(purged_training),
        purged_validation=tuple(purged_validation),
        outside_window=tuple(outside_window),
        interval_manifest=interval_split.to_manifest(
            sample_ids=[label.proposal_id for label in labels]
        ),
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `candidate_interval_uniqueness_weights`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.candidate_outcomes`

**Purpose:** Measure each label's inverse-concurrency share within caller-frozen strata.

**Exact API:** {py:obj}`evaluation.candidate_outcomes.candidate_interval_uniqueness_weights` · **Source:** [evaluation/candidate_outcomes.py:619](../../../../evaluation/candidate_outcomes.py#L619)

**Inputs and outputs:**

- **Args:**

  ```text
  labels: Resolved labels carrying decision and outcome-end timestamps.
  strata: Non-empty caller-defined stratum for each label, in matching order.
  ```

- **Returns:**

  ```text
  Uniqueness weights aligned with ``labels``.
  ```

- **Raises:**

  ```text
  ValueError: If the strata do not give one non-empty stratum per label, an outcome ends
      before it starts, or the concurrency sweep goes negative.
  ```

**Observed usage:**

1. [test fixture: `test_candidate_interval_uniqueness_preserves_nanosecond_overlap`](../../../../tests/unit/evaluation/test_candidate_outcomes.py#L546)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            target=0,
            net_r=0.0,
        ),
    )

    weights = candidate_interval_uniqueness_weights(labels, strata=("all", "all"))

    assert weights == pytest.approx((0.75, 0.5))
```

2. [test fixture: `test_candidate_interval_uniqueness_weights_measure_overlap_duration`](../../../../tests/unit/evaluation/test_candidate_outcomes.py#L571)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            target=0,
            net_r=-0.5,
        ),
    )

    weights = candidate_interval_uniqueness_weights(labels, strata=("ifvg/M1/Jan",) * 2)

    assert weights == pytest.approx((0.75, 0.75))
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `candidate_supervised_label`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.candidate_outcomes`

**Purpose:** Create a label only when the fixed replay outcome is fully resolved.

**Exact API:** {py:obj}`evaluation.candidate_outcomes.candidate_supervised_label` · **Source:** [evaluation/candidate_outcomes.py:491](../../../../evaluation/candidate_outcomes.py#L491)

**Inputs and outputs:**

- **Args:**

  ```text
  proposal: Causal proposal whose features are observed at ``valid_from``.
  outcome: Fixed-bracket replay outcome for that proposal.
  criterion: Explicit registered criterion applied to resolved net return. ``None`` is
      rejected so callers cannot silently create labels without a criterion.
  ```

- **Returns:**

  ```text
  A binary label for a resolved outcome, or ``None`` for other statuses.
  ```

- **Raises:**

  ```text
  ValueError: If the criterion is absent, identities differ, the outcome ends too early, or
      its evaluator does not return a binary result.
  ```

**Observed usage:**

1. [test fixture: `build_synthetic_registered_samples`](../../../../tests/integration/evaluation/test_supervised_candidate_controls.py#L1187)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                net_r=net_r,
                horizon_mapping_id=mapping.mapping_id,
                horizon_cutoff_at=mapping.cutoff_at,
                horizon_bar_grid_sha256=mapping.bar_grid_sha256,
            )
            label = candidate_supervised_label(proposal, outcome, label_criterion)
            assert label is not None
            records.append(
                {
                    "split_tag": split,
                    "proposal_id": proposal.proposal_id,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `partition_candidate_labels`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.candidate_outcomes`

**Purpose:** Split resolved labels by decision time and purge any label ending past its horizon.

**Exact API:** {py:obj}`evaluation.candidate_outcomes.partition_candidate_labels` · **Source:** [evaluation/candidate_outcomes.py:538](../../../../evaluation/candidate_outcomes.py#L538)

**Inputs and outputs:**

- **Args:**

  ```text
  labels: Resolved candidate labels with decision and outcome-end times.
  training_start: Inclusive training decision boundary.
  training_end: Inclusive last time a training outcome may become available.
  validation_start: Inclusive first validation decision boundary.
  validation_end: Inclusive last time a validation outcome may become available.
  ```

- **Returns:**

  ```text
  Split labels, including cross-boundary rows kept in explicit purge groups.
  ```

- **Raises:**

  ```text
  ValueError: If a training or validation boundary is out of order: training starts after it
      ends, training ends at or after validation starts, validation starts after it ends, or
      labels mix criterion IDs or input units.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = partition_candidate_labels(labels=..., training_start=..., training_end=..., validation_start=..., validation_end=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `CandidateConditionalOutcome.to_record`

**Kind:** method · **Status:** stable · **Owner:** `evaluation.candidate_outcomes`

**Purpose:** Return a JSON-compatible, versioned outcome record.

**Exact API:** {py:obj}`evaluation.candidate_outcomes.CandidateConditionalOutcome.to_record` · **Source:** [evaluation/candidate_outcomes.py:249](../../../../evaluation/candidate_outcomes.py#L249)

**Inputs and outputs:**

- **Returns:**

  ```text
  Outcome fields as a mapping suitable for JSON serialization.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CandidateConditionalOutcome(...)
result = instance.to_record()
```

**Lifecycle context:** This callable participates in `CandidateConditionalOutcome`: One fixed-proposal, fixed-bracket outcome with explicit missingness. Related public lifecycle methods: {py:obj}`evaluation.candidate_outcomes.CandidateConditionalOutcome.to_record`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `CandidateLabelCriterion.evaluate`

**Kind:** method · **Status:** stable · **Owner:** `evaluation.candidate_outcomes`

**Purpose:** Evaluate one resolved net return and require a binary result.

**Exact API:** {py:obj}`evaluation.candidate_outcomes.CandidateLabelCriterion.evaluate` · **Source:** [evaluation/candidate_outcomes.py:383](../../../../evaluation/candidate_outcomes.py#L383)

**Inputs and outputs:**

- **Args:**

  ```text
  value: Resolved outcome value in ``input_unit``.
  ```

- **Returns:**

  ```text
  Binary class returned by the registered evaluator.
  ```

- **Raises:**

  ```text
  ValueError: If the value is non-finite or the evaluator returns a non-binary value.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CandidateLabelCriterion(...)
result = instance.evaluate(value=...)
```

**Lifecycle context:** This callable participates in `CandidateLabelCriterion`: Registered evaluator for a resolved net-return input and its declared unit. Related public lifecycle methods: {py:obj}`evaluation.candidate_outcomes.CandidateLabelCriterion.evaluate`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
