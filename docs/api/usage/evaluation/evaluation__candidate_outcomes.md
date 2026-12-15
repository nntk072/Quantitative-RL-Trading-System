# Evaluation · `candidate_outcomes`

This page contains 7 public callable records owned by `evaluation.candidate_outcomes`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `CandidateBinaryLabel`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.candidate_outcomes`

**Purpose:** Resolved binary label with its decision and outcome-end timestamps.

**Exact API:** {py:obj}`evaluation.candidate_outcomes.CandidateBinaryLabel` · **Source:** [evaluation/candidate_outcomes.py:246](../../../../evaluation/candidate_outcomes.py#L246)

**Observed usage:**

1. [production caller: `candidate_supervised_label`](../../../../evaluation/candidate_outcomes.py#L318)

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
        target=int(outcome.net_r > 0.0),
        net_r=outcome.net_r,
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

1. [test fixture: `_outcome`](../../../../tests/unit/evaluation/test_candidate_boundary_contracts.py#L58)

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

2. [production caller: `replay_candidate_proposal`](../../../../evaluation/candidate_execution.py#L336)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        unresolved_reason = (
            "market-entry quote unavailable within the configured quote-wait limit"
            if fill_status == "unresolved_data"
            else None
        )
        outcome = CandidateConditionalOutcome(
            proposal_id=proposal.proposal_id,
            status="unresolved_data" if fill_status == "filled" else fill_status,
            evaluated_until=min(observed, expiry).isoformat(),
            order_expires_at=expiry.isoformat(),
            stop_choice=stop_choice,
            target_choice=target_choice,
            unresolved_reason=unresolved_reason,
        )
        return _coverage_unresolved(outcome, coverage_gap)

    if proposal.direction * (entry_price - stop) <= 0.0:
        return CandidateConditionalOutcome(
            proposal_id=proposal.proposal_id,
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `CandidateLabelSplit`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.candidate_outcomes`

**Purpose:** Chronological candidate labels, retaining rows excluded by outcome timing.

**Exact API:** {py:obj}`evaluation.candidate_outcomes.CandidateLabelSplit` · **Source:** [evaluation/candidate_outcomes.py:277](../../../../evaluation/candidate_outcomes.py#L277)

**Observed usage:**

1. [production caller: `partition_candidate_labels`](../../../../evaluation/candidate_outcomes.py#L392)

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

**Exact API:** {py:obj}`evaluation.candidate_outcomes.candidate_interval_uniqueness_weights` · **Source:** [evaluation/candidate_outcomes.py:404](../../../../evaluation/candidate_outcomes.py#L404)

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

1. [test fixture: `test_candidate_interval_uniqueness_preserves_nanosecond_overlap`](../../../../tests/unit/evaluation/test_candidate_outcomes.py#L413)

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

2. [test fixture: `test_candidate_interval_uniqueness_weights_measure_overlap_duration`](../../../../tests/unit/evaluation/test_candidate_outcomes.py#L438)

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

**Exact API:** {py:obj}`evaluation.candidate_outcomes.candidate_supervised_label` · **Source:** [evaluation/candidate_outcomes.py:288](../../../../evaluation/candidate_outcomes.py#L288)

**Inputs and outputs:**

- **Args:**

  ```text
  proposal: Causal proposal whose features are observed at ``valid_from``.
  outcome: Fixed-bracket replay outcome for that proposal.
  ```

- **Returns:**

  ```text
  A binary label for a resolved outcome, or ``None`` for other statuses.
  ```

- **Raises:**

  ```text
  ValueError: If the proposal and outcome identities differ, or the outcome ends before the
      proposal's decision time.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = candidate_supervised_label(proposal=..., outcome=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `partition_candidate_labels`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.candidate_outcomes`

**Purpose:** Split resolved labels by decision time and purge any label ending past its horizon.

**Exact API:** {py:obj}`evaluation.candidate_outcomes.partition_candidate_labels` · **Source:** [evaluation/candidate_outcomes.py:327](../../../../evaluation/candidate_outcomes.py#L327)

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
      ends, training ends at or after validation starts, or validation starts after it ends.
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

**Exact API:** {py:obj}`evaluation.candidate_outcomes.CandidateConditionalOutcome.to_record` · **Source:** [evaluation/candidate_outcomes.py:236](../../../../evaluation/candidate_outcomes.py#L236)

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
