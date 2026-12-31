# Market data · `futures.identity_resolver`

This page contains 3 public callable records owned by `market_data.futures.identity_resolver`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `CalendarRollEvidence`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.identity_resolver`

**Purpose:** Inputs needed to reproduce one as-of calendar roll decision.

**Exact API:** {py:obj}`market_data.futures.identity_resolver.CalendarRollEvidence` · **Source:** [market_data/futures/identity_resolver.py:28](../../../../market_data/futures/identity_resolver.py#L28)

**Observed usage:**

1. [test fixture: `test_futures_identity_resolver_requires_verified_coverage_for_causal_rolls`](../../../../tests/unit/market_data/test_futures_rollover.py#L516)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            session_date="1970-01-01",
            mapping_start_ns=1_000,
            initial_contract=evidence[0],
            contract_evidence=evidence,
            roll_rule=_rule(),
            roll_evidence=(CalendarRollEvidence(decision),),
            overlaps=(overlap,),
        )
```

2. [test fixture: `test_futures_identity_resolver_rejects_noncausal_or_incomplete_evidence`](../../../../tests/unit/market_data/test_futures_rollover.py#L556)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "session_date": "1970-01-01",
        "mapping_start_ns": 1_000,
        "initial_contract": evidence[0],
        "contract_evidence": evidence,
        "roll_rule": _rule(),
        "roll_evidence": (CalendarRollEvidence(decision),),
        "overlaps": (),
    }

    with pytest.raises(ValueError, match="one unique overlap"):
        resolve_futures_feature_identity(**common)
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `resolve_futures_feature_identity`

**Kind:** function · **Status:** stable · **Owner:** `market_data.futures.identity_resolver`

**Purpose:** Resolve the contract and roll identity for one futures feature input.

**Exact API:** {py:obj}`market_data.futures.identity_resolver.resolve_futures_feature_identity` · **Source:** [market_data/futures/identity_resolver.py:144](../../../../market_data/futures/identity_resolver.py#L144)

**Inputs and outputs:**

- **Args:**

  ```text
  venue_calendar: Versioned venue calendar used to resolve session boundaries.
  instrument_master: Effective-dated futures contract definitions for the venue.
  input_timestamp_ns: Input row event time in UTC nanoseconds.
  knowledge_cutoff_ns: Latest source-availability time allowed, in UTC nanoseconds.
  session_date: Venue session date associated with the input row, in ISO format.
  mapping_start_ns: UTC nanosecond time when the initial contract mapping became active.
  initial_contract: Evidence for the contract active at ``mapping_start_ns``.
  contract_evidence: Effective-dated contract records used to replay roll decisions.
  roll_rule: Frozen calendar rule used to select each roll decision.
  roll_evidence: Ordered source evidence for the roll decisions in the mapping.
  overlaps: Exact old/new contract price observations for applied rolls.
  coverage_dataset: Manifest-verified roll-ledger dataset needed to prove expected
      session coverage. Missing coverage fails closed during witness construction.
  ```

- **Returns:**

  ```text
  The immutable futures feature identity with the witness-set digest bound into it.
  ```

- **Raises:**

  ```text
  TypeError: If an input does not implement its declared evidence contract.
  ValueError: If source timing, contract mapping, overlap evidence, or witnessed
      roll-session coverage is invalid or incomplete.
  ```

**Observed usage:**

1. [test fixture: `test_futures_identity_resolver_requires_verified_coverage_for_causal_rolls`](../../../../tests/unit/market_data/test_futures_rollover.py#L506)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        source_ref="fixture:overlap",
        source_sha256=_SHA_NEW,
    )

    with pytest.raises(ValueError, match="coverage receipt"):
        resolve_futures_feature_identity(
            venue_calendar=_calendar(),
            instrument_master=master,
            input_timestamp_ns=7_300,
            knowledge_cutoff_ns=7_300,
            session_date="1970-01-01",
            mapping_start_ns=1_000,
            initial_contract=evidence[0],
            contract_evidence=evidence,
            roll_rule=_rule(),
            roll_evidence=(CalendarRollEvidence(decision),),
            overlaps=(overlap,),
        )
```

2. [test fixture: `test_futures_identity_resolver_rejects_empty_ledger_without_coverage`](../../../../tests/unit/market_data/test_futures_rollover.py#L525)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_futures_identity_resolver_rejects_empty_ledger_without_coverage() -> None:
    master, evidence = _catalog()

    with pytest.raises(ValueError, match="coverage receipt"):
        resolve_futures_feature_identity(
            venue_calendar=_calendar(),
            instrument_master=master,
            input_timestamp_ns=6_500,
            knowledge_cutoff_ns=6_500,
            session_date="1970-01-01",
            mapping_start_ns=1_000,
            initial_contract=evidence[0],
            contract_evidence=evidence,
            roll_rule=_rule(),
            roll_evidence=(),
            overlaps=(),
        )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `resolve_futures_source_state`

**Kind:** function · **Status:** stable · **Owner:** `market_data.futures.identity_resolver`

**Purpose:** Resolve feature identity and roll-opportunity witnesses from causal evidence.

**Exact API:** {py:obj}`market_data.futures.identity_resolver.resolve_futures_source_state` · **Source:** [market_data/futures/identity_resolver.py:59](../../../../market_data/futures/identity_resolver.py#L59)

**Inputs and outputs:**

- **Args:**

  ```text
  venue_calendar: Published calendar revisions.
  instrument_master: Effective-dated instrument definitions.
  input_timestamp_ns: Timestamp being identified.
  knowledge_cutoff_ns: Latest allowed source-publication time.
  session_date: Expected venue trading date.
  mapping_start_ns: Initial mapping activation time.
  initial_contract: Initial contract publication evidence.
  contract_evidence: Published definitions used to reproduce rolls.
  roll_rule: Explicit roll trigger and delivery buffer.
  roll_evidence: Ordered inputs used to reproduce each decision.
  overlaps: One exact pre-decision observation pair for each selected roll.
  coverage_dataset: Verified roll-ledger dataset with manifest-bound session coverage.
  ```

- **Returns:**

  ```text
  Composite feature identity and the ordered witness for each resolved roll.
  ```

- **Raises:**

  ```text
  KeyError: If an as-of calendar or instrument revision is unavailable.
  ValueError: If session, timing, roll, or overlap evidence is invalid.
  ```

**Observed usage:**

1. [production caller: `resolve_futures_feature_identity`](../../../../market_data/futures/identity_resolver.py#L189)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
identity, _ = resolve_futures_source_state(
    venue_calendar=venue_calendar,
    instrument_master=instrument_master,
    input_timestamp_ns=input_timestamp_ns,
    knowledge_cutoff_ns=knowledge_cutoff_ns,
    session_date=session_date,
    mapping_start_ns=mapping_start_ns,
    initial_contract=initial_contract,
    contract_evidence=contract_evidence,
    roll_rule=roll_rule,
    roll_evidence=roll_evidence,
    overlaps=overlaps,
    coverage_dataset=coverage_dataset,
)
return identity
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
