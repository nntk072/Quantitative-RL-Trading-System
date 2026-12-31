# Market data · `futures.rollover`

This page contains 23 public callable records owned by `market_data.futures.rollover`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `CalendarRollRule`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Deterministic product rule with a mandatory delivery-risk buffer.

**Exact API:** {py:obj}`market_data.futures.rollover.CalendarRollRule` · **Source:** [market_data/futures/rollover.py:63](../../../../market_data/futures/rollover.py#L63)

**Observed usage:**

1. [test fixture: `test_future_unpublished_calendar_revision_does_not_change_as_of_identity`](../../../../tests/unit/features/test_futures_feature_identity.py#L201)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_future_unpublished_calendar_revision_does_not_change_as_of_identity() -> None:
    old_revision = _calendar_revision("r1", published_at_ns=1_000, close_ns=21_000)
    later_revision = _calendar_revision("r2", published_at_ns=15_000, close_ns=18_000)
    original_calendar = VenueCalendar((old_revision,))
    appended_calendar = VenueCalendar((old_revision, later_revision))
    rule = CalendarRollRule(
        rule_id="fixture:calendar-roll.v1",
        decision_lead_ns=10_000,
        delivery_buffer_ns=1_000,
    )

    original_identity = FuturesFeatureIdentity.from_resolved_session(
        contract_mapping_sha256="a" * 64,
        resolved_session=original_calendar.resolve_session("1970-01-01", as_of_ns=10_000),
        roll_rule=rule,
# … caller assertions omitted …
```

2. [test fixture: `_rule`](../../../../tests/unit/market_data/test_futures_rollover.py#L121)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _rule(volume_crossover: VolumeCrossoverRule | None = None) -> CalendarRollRule:
    return CalendarRollRule(
        rule_id="fixture:calendar-roll.v1",
        decision_lead_ns=1_000,
        delivery_buffer_ns=100,
        volume_crossover=volume_crossover,
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `CompletedSessionVolume`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** One contract's executed volume after the session is complete and published.

**Exact API:** {py:obj}`market_data.futures.rollover.CompletedSessionVolume` · **Source:** [market_data/futures/rollover.py:247](../../../../market_data/futures/rollover.py#L247)

**Observed usage:**

1. [test fixture: `_volumes`](../../../../tests/unit/market_data/test_futures_rollover.py#L137)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        ("1970-01-01", 6_000, 100, 120),
        ("1970-01-02", 6_500, 100, 130),
    ):
        rows.extend(
            (
                CompletedSessionVolume(
                    "FIXTURE.TEST.OLD", session_date, close_ns, close_ns + 10, old, _SHA_VOLUME
                ),
                CompletedSessionVolume(
                    "FIXTURE.TEST.NEW", session_date, close_ns, close_ns + 20, new, _SHA_VOLUME
                ),
            )
        )
# … caller assertions omitted …
```

2. [test fixture: `test_volume_crossover_rejects_claimed_close_before_resolved_calendar_close`](../../../../tests/unit/market_data/test_futures_rollover.py#L216)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_volume_crossover_rejects_claimed_close_before_resolved_calendar_close() -> None:
    rows = list(_volumes())
    rows[0] = CompletedSessionVolume(
        rows[0].instrument_id,
        rows[0].session_date,
        5_999,
        8_010,
        rows[0].volume,
        rows[0].source_sha256,
    )

    with pytest.raises(ValueError, match="close does not match resolved venue session"):
        volume_crossover_evidence(
            "FIXTURE.TEST.OLD",
            "FIXTURE.TEST.NEW",
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `FuturesFeatureIdentity`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Mapping, selected calendar revision, roll rule, and ledger identity for futures features.

**Exact API:** {py:obj}`market_data.futures.rollover.FuturesFeatureIdentity` · **Source:** [market_data/futures/rollover.py:113](../../../../market_data/futures/rollover.py#L113)

**Observed usage:**

1. [test fixture: `test_load_verified_futures_bars_converts_ticks_and_preserves_utc`](../../../../tests/unit/market_data/test_futures_training_loader.py#L69)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "close_ticks": pa.array([1], type=pa.int64()),
            "volume": pa.array([3], type=pa.int64()),
        },
        schema=FUTURES_BAR_SCHEMA,
    )
    identity = FuturesFeatureIdentity(
        "a" * 64,
        "b" * 64,
        "fixture-v1",
        "c" * 64,
        "d" * 64,
        roll_opportunity_witness_set_sha256(()),
    )
    master = _master()
    published = partitioned_bars.publish_derived_futures_bar_dataset(
        table,
        tmp_path / "store",
        instrument_master=master,
# … caller assertions omitted …
```

2. [test fixture: `_intent`](../../../../tests/unit/simulation/test_futures_pending_order_admission.py#L193)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )
    master_sha = "2" * 64
    policy = _policy(round_trip_fee_cents=round_trip_fee_cents, max_contracts=max_contracts)
    account_state = _account_view(decision_ns) if account is None else account
    instrument = _instrument()
    identity = FuturesFeatureIdentity(
        contract_mapping_sha256="4" * 64,
        calendar_revision_sha256="5" * 64,
        roll_rule_id="synthetic-roll-v1",
        roll_rule_sha256="6" * 64,
        roll_ledger_sha256="7" * 64,
    )
    mapping = FuturesLotMapping(
        mapping_id="synthetic-map",
        revision="1",
        source_reference="synthetic fixture only",
        source_sha256="8" * 64,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `LinkedPrice`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Raw execution price and its separately identified causal feature value.

**Exact API:** {py:obj}`market_data.futures.rollover.LinkedPrice` · **Source:** [market_data/futures/rollover.py:538](../../../../market_data/futures/rollover.py#L538)

**Observed usage:**

1. [production caller: `forward_link_prices`](../../../../market_data/futures/rollover.py#L850)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        if point.instrument_id != active_id:
            raise ValueError("price observations do not follow the selected active contract")
        warming = warmup_remaining > 0
        feature_price = None if warming else point.price * scale
        output.append(
            LinkedPrice(
                instrument_id=point.instrument_id,
                event_ns=point.event_ns,
                available_at_ns=point.available_at_ns,
                raw_price=point.price,
                feature_price=feature_price,
                scale=scale,
                segment_id=segment_id,
                structural_reset=reset,
                warmup=warming,
            )
        )
        if warming:
            warmup_remaining -= 1
    if decision_position != len(decisions):
        raise ValueError("roll ledger extends beyond supplied price observations")
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `PriceObservation`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** One raw contract price with event and availability clocks in UTC nanoseconds.

**Exact API:** {py:obj}`market_data.futures.rollover.PriceObservation` · **Source:** [market_data/futures/rollover.py:460](../../../../market_data/futures/rollover.py#L460)

**Observed usage:**

1. [test fixture: `test_forward_linking_scales_only_future_features_and_preserves_raw_prices`](../../../../tests/unit/market_data/test_futures_rollover.py#L441)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    decision = decide_calendar_roll(
        master, "FIXTURE.TEST.OLD", evidence, 7_100, 7_200, _rule(), venue_calendar=_calendar()
    )
    assert decision is not None
    observations = (
        PriceObservation("FIXTURE.TEST.OLD", 7_000, 7_000, Fraction(100)),
        PriceObservation("FIXTURE.TEST.OLD", 7_100, 7_100, Fraction(101)),
        PriceObservation("FIXTURE.TEST.NEW", 7_200, 7_200, Fraction(102)),
        PriceObservation("FIXTURE.TEST.NEW", 7_300, 7_300, Fraction(104)),
    )
    overlap = RollOverlap(
# … caller assertions omitted …
```

2. [test fixture: `test_missing_overlap_resets_structure_and_honors_warmup`](../../../../tests/unit/market_data/test_futures_rollover.py#L604)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    decision = decide_calendar_roll(
        master, "FIXTURE.TEST.OLD", evidence, 7_100, 7_200, _rule(), venue_calendar=_calendar()
    )
    assert decision is not None
    observations = (
        PriceObservation("FIXTURE.TEST.OLD", 7_000, 7_000, Fraction(100)),
        PriceObservation("FIXTURE.TEST.NEW", 7_200, 7_200, Fraction(102)),
        PriceObservation("FIXTURE.TEST.NEW", 7_300, 7_300, Fraction(103)),
        PriceObservation("FIXTURE.TEST.NEW", 7_400, 7_400, Fraction(104)),
    )

# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `RollContractEvidence`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** An instrument definition and the source publication that made it knowable.

**Exact API:** {py:obj}`market_data.futures.rollover.RollContractEvidence` · **Source:** [market_data/futures/rollover.py:21](../../../../market_data/futures/rollover.py#L21)

**Observed usage:**

1. [test fixture: `_catalog`](../../../../tests/unit/market_data/test_futures_rollover.py#L114)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _catalog() -> tuple[InstrumentMaster, tuple[RollContractEvidence, ...]]:
    old = _spec("FIXTURE.TEST.OLD", expiry_ns=10_000, first_notice_ns=8_000, last_trade_ns=9_000)
    new = _spec("FIXTURE.TEST.NEW", expiry_ns=20_000, first_notice_ns=18_000, last_trade_ns=19_000)
    master = InstrumentMaster((old, new))
    evidence = (
        RollContractEvidence(old, published_at_ns=1_000, source_snapshot_sha256=_SHA_OLD),
        RollContractEvidence(new, published_at_ns=2_000, source_snapshot_sha256=_SHA_NEW),
    )
    return master, evidence
```

2. [test fixture: `test_calendar_roll_uses_only_contract_expiry_published_before_decision`](../../../../tests/unit/market_data/test_futures_rollover.py#L160)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    decision = decide_calendar_roll(
        master, "FIXTURE.TEST.OLD", evidence, 7_100, 7_200, rule, venue_calendar=_calendar()
    )
    delayed_next = (
        evidence[0],
        RollContractEvidence(evidence[1].spec, 7_101, _SHA_NEW),
    )

    assert before_cutoff is None
    assert decision is not None
    assert decision.old_id == "FIXTURE.TEST.OLD"
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `RollDecision`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Auditable roll instruction whose evidence was available at decision time.

**Exact API:** {py:obj}`market_data.futures.rollover.RollDecision` · **Source:** [market_data/futures/rollover.py:218](../../../../market_data/futures/rollover.py#L218)

**Observed usage:**

1. [test fixture: `test_futures_identity_resolver_rejects_noncausal_or_incomplete_evidence`](../../../../tests/unit/market_data/test_futures_rollover.py#L575)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                **common,
                "initial_contract": late_initial,
                "contract_evidence": (late_initial, evidence[1]),
            }
        )
    premature_next = RollDecision(
        "FIXTURE.TEST.NEW",
        "FIXTURE.TEST.THIRD",
        7_199,
        7_300,
        _rule().rule_id,
        _SHA_NEW,
    )
    with pytest.raises(ValueError, match="follow the prior mapping activation"):
        resolve_futures_feature_identity(
            **{
                **common,
                "input_timestamp_ns": 7_400,
# … caller assertions omitted …
```

2. [test fixture: `test_roll_opportunity_witness_covers_both_contracts_for_every_expected_session`](../../../../tests/unit/market_data/test_futures_rollover.py#L628)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_roll_opportunity_witness_covers_both_contracts_for_every_expected_session() -> None:
    decision = RollDecision("OLD", "NEW", 1_000, 2_000, "fixture-v1", _SHA_OLD)
    rows = tuple(
        CompletedSessionVolume(instrument, day, close_ns, close_ns + 10, 0, _SHA_VOLUME)
        for day, close_ns in (("1970-01-01", 100), ("1970-01-02", 200))
        for instrument in ("OLD", "NEW")
    )
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `RollOpportunityCompletenessWitness`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Versioned evidence of old/new contract rows for each expected roll session.

**Exact API:** {py:obj}`market_data.futures.rollover.RollOpportunityCompletenessWitness` · **Source:** [market_data/futures/rollover.py:282](../../../../market_data/futures/rollover.py#L282)

**Observed usage:**

1. [test fixture: `test_roll_opportunity_witness_covers_both_contracts_for_every_expected_session`](../../../../tests/unit/market_data/test_futures_rollover.py#L634)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    rows = tuple(
        CompletedSessionVolume(instrument, day, close_ns, close_ns + 10, 0, _SHA_VOLUME)
        for day, close_ns in (("1970-01-01", 100), ("1970-01-02", 200))
        for instrument in ("OLD", "NEW")
    )
    witness = RollOpportunityCompletenessWitness(
        decision=decision,
        expected_session_dates=("1970-01-01", "1970-01-02"),
        volume_rows=rows,
        calendar_id="fixture-calendar-v1",
        calendar_revision_sha256="d" * 64,
        roll_ledger_manifest_sha256="e" * 64,
        coverage_receipt_sha256="f" * 64,
        source_scope="fixture:paired-bars",
    )

    assert witness.status == "complete"
    assert witness.provenance == "unknown"
    assert RollOpportunityCompletenessWitness.from_metadata(witness.to_metadata()) == witness
    assert len(roll_opportunity_witness_set_sha256((witness,))) == 64
# … caller assertions omitted …
```

2. [production caller: `_build_roll_opportunity_witnesses`](../../../../market_data/futures/identity_resolver.py#L474)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            calendar_revision_sha256 = next(iter(calendar_revisions))
        else:
            selected = ()
            calendar_revision_sha256 = receipt.calendar_revision_sha256
        witnesses.append(
            RollOpportunityCompletenessWitness(
                decision=decision,
                expected_session_dates=expected,
                volume_rows=selected,
                calendar_id=receipt.calendar_id,
                calendar_revision_sha256=calendar_revision_sha256,
                roll_ledger_manifest_sha256=coverage_dataset.identity,
                coverage_receipt_sha256=str(receipt.to_metadata()["receipt_sha256"]),
                source_scope=receipt.source_scope,
            )
        )
    return tuple(witnesses)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `RollOverlap`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Contemporaneous old/new prices published before a roll decision.

**Exact API:** {py:obj}`market_data.futures.rollover.RollOverlap` · **Source:** [market_data/futures/rollover.py:490](../../../../market_data/futures/rollover.py#L490)

**Observed usage:**

1. [test fixture: `test_forward_linking_scales_only_future_features_and_preserves_raw_prices`](../../../../tests/unit/market_data/test_futures_rollover.py#L446)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        PriceObservation("FIXTURE.TEST.OLD", 7_000, 7_000, Fraction(100)),
        PriceObservation("FIXTURE.TEST.OLD", 7_100, 7_100, Fraction(101)),
        PriceObservation("FIXTURE.TEST.NEW", 7_200, 7_200, Fraction(102)),
        PriceObservation("FIXTURE.TEST.NEW", 7_300, 7_300, Fraction(104)),
    )
    overlap = RollOverlap(
        old_id="FIXTURE.TEST.OLD",
        new_id="FIXTURE.TEST.NEW",
        old_price=Fraction(101),
        new_price=Fraction(102),
        old_event_ns=7_050,
        new_event_ns=7_051,
        old_available_at_ns=7_060,
        new_available_at_ns=7_061,
        source_ref="fixture:overlap",
        source_sha256=_SHA_NEW,
    )

    linked = forward_link_prices(
        observations,
        (decision,),
        (overlap,),
# … caller assertions omitted …
```

2. [test fixture: `test_futures_identity_resolver_requires_verified_coverage_for_causal_rolls`](../../../../tests/unit/market_data/test_futures_rollover.py#L492)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    master, evidence = _catalog()
    decision = decide_calendar_roll(
        master, "FIXTURE.TEST.OLD", evidence, 7_100, 7_200, _rule(), venue_calendar=_calendar()
    )
    assert decision is not None
    overlap = RollOverlap(
        old_id="FIXTURE.TEST.OLD",
        new_id="FIXTURE.TEST.NEW",
        old_price=Fraction(101),
        new_price=Fraction(102),
        old_event_ns=7_050,
        new_event_ns=7_051,
        old_available_at_ns=7_060,
        new_available_at_ns=7_061,
        source_ref="fixture:overlap",
        source_sha256=_SHA_NEW,
    )

    with pytest.raises(ValueError, match="coverage receipt"):
        resolve_futures_feature_identity(
            venue_calendar=_calendar(),
            instrument_master=master,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `VolumeCrossoverRule`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Optional threshold over a run of completed, paired trading sessions.

**Exact API:** {py:obj}`market_data.futures.rollover.VolumeCrossoverRule` · **Source:** [market_data/futures/rollover.py:39](../../../../market_data/futures/rollover.py#L39)

**Observed usage:**

1. [test fixture: `test_volume_crossover_uses_only_completed_published_sessions`](../../../../tests/unit/market_data/test_futures_rollover.py#L187)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_volume_crossover_uses_only_completed_published_sessions() -> None:
    rows = _volumes()
    rule = VolumeCrossoverRule(consecutive_sessions=2, minimum_ratio=Fraction(1, 1))
    expected_session_dates = ("1970-01-01", "1970-01-02")

    before_publication, _ = volume_crossover_evidence(
        "FIXTURE.TEST.OLD",
        "FIXTURE.TEST.NEW",
# … caller assertions omitted …
```

2. [test fixture: `test_volume_crossover_rejects_claimed_close_before_resolved_calendar_close`](../../../../tests/unit/market_data/test_futures_rollover.py#L231)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        volume_crossover_evidence(
            "FIXTURE.TEST.OLD",
            "FIXTURE.TEST.NEW",
            rows,
            9_000,
            VolumeCrossoverRule(consecutive_sessions=2),
            expected_session_dates=("1970-01-01", "1970-01-02"),
            venue_calendar=_volume_calendar(),
        )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `contract_mapping_content_sha256`

**Kind:** function · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Hash the effective contract selection derived from an ordered roll ledger.

**Exact API:** {py:obj}`market_data.futures.rollover.contract_mapping_content_sha256` · **Source:** [market_data/futures/rollover.py:901](../../../../market_data/futures/rollover.py#L901)

**Inputs and outputs:**

- **Args:**

  ```text
  initial_instrument_id: Contract active at the start of the mapping.
  mapping_start_ns: UTC nanosecond start time for that initial selection.
  initial_evidence_sha256: Source digest that establishes the initial contract.
  decisions: Connected roll decisions that change the selected contract.
  ```

- **Returns:**

  ```text
  Lowercase SHA-256 digest of the ordered effective-time contract mapping.
  ```

- **Raises:**

  ```text
  ValueError: If the initial identity or evidence digest is invalid, or decisions
      do not form a strictly ordered continuation of the initial mapping.
  ```

**Observed usage:**

1. [test fixture: `test_forward_linking_scales_only_future_features_and_preserves_raw_prices`](../../../../tests/unit/market_data/test_futures_rollover.py#L482)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert linked[2].scale == Fraction(101, 102)
    assert linked[2].segment_id == 1
    assert linked[: len(observations)] == extended[: len(observations)]
    assert len(roll_ledger_content_sha256((decision,), (overlap,))) == 64
    assert (
        len(contract_mapping_content_sha256("FIXTURE.TEST.OLD", 6_000, _SHA_OLD, (decision,))) == 64
    )
```

2. [production caller: `_build_identity`](../../../../market_data/futures/identity_resolver.py#L512)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _build_identity(
    *,
    initial_contract: RollContractEvidence,
    mapping_start_ns: int,
    decisions: Sequence[RollDecision],
    overlaps: Sequence[RollOverlap],
    roll_rule: CalendarRollRule,
    resolved_session: ResolvedVenueSession,
    roll_opportunity_witness_sha256: str,
) -> FuturesFeatureIdentity:
    mapping_sha256 = contract_mapping_content_sha256(
        initial_contract.spec.instrument_id,
        mapping_start_ns,
        initial_contract.source_snapshot_sha256,
        decisions,
    )
    ledger_sha256 = roll_ledger_content_sha256(decisions, overlaps)
    return FuturesFeatureIdentity.from_resolved_session(
        contract_mapping_sha256=mapping_sha256,
        resolved_session=resolved_session,
        roll_rule=roll_rule,
        roll_ledger_sha256=ledger_sha256,
        roll_opportunity_witness_sha256=roll_opportunity_witness_sha256,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `decide_calendar_roll`

**Kind:** function · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Select the next eligible contract using only definitions published by decision time.

**Exact API:** {py:obj}`market_data.futures.rollover.decide_calendar_roll` · **Source:** [market_data/futures/rollover.py:666](../../../../market_data/futures/rollover.py#L666)

**Inputs and outputs:**

- **Args:**

  ```text
  master: Effective-dated instrument master used to verify published definitions.
  active_id: Identifier of the currently held contract.
  contract_evidence: Versioned contract definitions and their publication times.
  decision_ns: UTC nanosecond time at which the roll decision is made.
  effective_ns: UTC nanosecond time at which the new contract becomes active.
  rule: Calendar lead, delivery buffer, and optional volume-crossover rule.
  volume_evidence: Completed session volumes available for optional crossover
      evaluation; defaults to no evidence.
  expected_volume_session_dates: Calendar-resolved dates required by the volume
      rule; required when ``rule.volume_crossover`` is configured.
  venue_calendar: Published venue calendar for effective-time and volume-window
      validation.
  ```

- **Returns:**

  ```text
  A roll instruction when a configured trigger is met, or ``None`` while no
  trigger is due.
  ```

- **Raises:**

  ```text
  KeyError: If the active contract has no definition published by decision time.
  ValueError: If timestamps, evidence, expiries, the next-contract choice, or the
      delivery-risk deadline violate the roll contract.
  ```

**Observed usage:**

1. [test fixture: `test_calendar_roll_uses_only_contract_expiry_published_before_decision`](../../../../tests/unit/market_data/test_futures_rollover.py#L152)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_calendar_roll_uses_only_contract_expiry_published_before_decision() -> None:
    master, evidence = _catalog()
    rule = _rule()

    before_cutoff = decide_calendar_roll(
        master, "FIXTURE.TEST.OLD", evidence, 6_500, 6_600, rule, venue_calendar=_calendar()
    )
    decision = decide_calendar_roll(
        master, "FIXTURE.TEST.OLD", evidence, 7_100, 7_200, rule, venue_calendar=_calendar()
    )
    delayed_next = (
        evidence[0],
# … caller assertions omitted …
```

2. [test fixture: `test_roll_fails_closed_when_delivery_cutoff_is_reached`](../../../../tests/unit/market_data/test_futures_rollover.py#L180)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_roll_fails_closed_when_delivery_cutoff_is_reached() -> None:
    master, evidence = _catalog()

    with pytest.raises(ValueError, match="delivery-risk cutoff"):
        decide_calendar_roll(
            master, "FIXTURE.TEST.OLD", evidence, 7_900, 7_950, _rule(), venue_calendar=_calendar()
        )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `forward_link_prices`

**Kind:** function · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Build a causal feature-price series while retaining every raw price unchanged.

**Exact API:** {py:obj}`market_data.futures.rollover.forward_link_prices` · **Source:** [market_data/futures/rollover.py:769](../../../../market_data/futures/rollover.py#L769)

**Inputs and outputs:**

- **Args:**

  ```text
  observations: Strictly event-ordered raw contract prices.
  decisions: Connected roll ledger ordered by effective time.
  overlaps: Contemporaneous old/new quote pairs keyed by contract transition.
  max_overlap_age_ns: Maximum decision-to-quote age, in UTC nanoseconds.
  max_overlap_skew_ns: Maximum event-time difference between paired quotes, in
      UTC nanoseconds.
  warmup_observations: Number of observations without a feature price after a
      structural reset; defaults to zero.
  ```

- **Returns:**

  ```text
  Linked prices in input order. Each item preserves its raw price and records the
  exact causal feature scale, segment identifier, reset state, and warm-up state.
  ```

- **Raises:**

  ```text
  ValueError: If limits are invalid, inputs are not strictly ordered, overlap pairs
      are duplicated, or observations do not follow the roll ledger.
  ```

**Observed usage:**

1. [test fixture: `test_forward_linking_scales_only_future_features_and_preserves_raw_prices`](../../../../tests/unit/market_data/test_futures_rollover.py#L459)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        new_available_at_ns=7_061,
        source_ref="fixture:overlap",
        source_sha256=_SHA_NEW,
    )

    linked = forward_link_prices(
        observations,
        (decision,),
        (overlap,),
        max_overlap_age_ns=100,
        max_overlap_skew_ns=2,
    )
    extended = forward_link_prices(
        observations + (PriceObservation("FIXTURE.TEST.NEW", 7_400, 7_400, Fraction(106)),),
        (decision,),
        (overlap,),
        max_overlap_age_ns=100,
# … caller assertions omitted …
```

2. [test fixture: `test_missing_overlap_resets_structure_and_honors_warmup`](../../../../tests/unit/market_data/test_futures_rollover.py#L610)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        PriceObservation("FIXTURE.TEST.NEW", 7_200, 7_200, Fraction(102)),
        PriceObservation("FIXTURE.TEST.NEW", 7_300, 7_300, Fraction(103)),
        PriceObservation("FIXTURE.TEST.NEW", 7_400, 7_400, Fraction(104)),
    )

    linked = forward_link_prices(
        observations,
        (decision,),
        (),
        max_overlap_age_ns=100,
        max_overlap_skew_ns=2,
        warmup_observations=2,
    )

    assert linked[1].structural_reset
    assert linked[1].feature_price is None
    assert linked[2].warmup
    assert linked[2].feature_price is None
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `roll_ledger_content_sha256`

**Kind:** function · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Hash the resolved decisions and exact overlap evidence used by feature linking.

**Exact API:** {py:obj}`market_data.futures.rollover.roll_ledger_content_sha256` · **Source:** [market_data/futures/rollover.py:869](../../../../market_data/futures/rollover.py#L869)

**Inputs and outputs:**

- **Args:**

  ```text
  decisions: Ordered roll decisions whose contract pairs define the ledger.
  overlaps: Exact old/new quote evidence associated with decisions.
  ```

- **Returns:**

  ```text
  Lowercase SHA-256 digest of the decisions and canonically ordered overlap rows.
  ```

- **Raises:**

  ```text
  ValueError: If overlap pairs are duplicated or do not appear in the ledger.
  ```

**Observed usage:**

1. [test fixture: `test_forward_linking_scales_only_future_features_and_preserves_raw_prices`](../../../../tests/unit/market_data/test_futures_rollover.py#L480)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert linked[2].raw_price == Fraction(102)
    assert linked[2].feature_price == Fraction(101)
    assert linked[2].scale == Fraction(101, 102)
    assert linked[2].segment_id == 1
    assert linked[: len(observations)] == extended[: len(observations)]
    assert len(roll_ledger_content_sha256((decision,), (overlap,))) == 64
    assert (
        len(contract_mapping_content_sha256("FIXTURE.TEST.OLD", 6_000, _SHA_OLD, (decision,))) == 64
    )
```

2. [production caller: `_build_identity`](../../../../market_data/futures/identity_resolver.py#L518)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _build_identity(
    *,
    initial_contract: RollContractEvidence,
    mapping_start_ns: int,
    decisions: Sequence[RollDecision],
    overlaps: Sequence[RollOverlap],
    roll_rule: CalendarRollRule,
    resolved_session: ResolvedVenueSession,
    roll_opportunity_witness_sha256: str,
) -> FuturesFeatureIdentity:
    mapping_sha256 = contract_mapping_content_sha256(
        initial_contract.spec.instrument_id,
        mapping_start_ns,
        initial_contract.source_snapshot_sha256,
        decisions,
    )
    ledger_sha256 = roll_ledger_content_sha256(decisions, overlaps)
    return FuturesFeatureIdentity.from_resolved_session(
        contract_mapping_sha256=mapping_sha256,
        resolved_session=resolved_session,
        roll_rule=roll_rule,
        roll_ledger_sha256=ledger_sha256,
        roll_opportunity_witness_sha256=roll_opportunity_witness_sha256,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `roll_opportunity_witness_set_sha256`

**Kind:** function · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Hash an ordered set of roll-decision completeness witnesses.

**Exact API:** {py:obj}`market_data.futures.rollover.roll_opportunity_witness_set_sha256` · **Source:** [market_data/futures/rollover.py:440](../../../../market_data/futures/rollover.py#L440)

**Inputs and outputs:**

- **Args:**

  ```text
  witnesses: Witnesses in the same order as the replayed roll decisions.
  ```

- **Returns:**

  ```text
  The lowercase SHA-256 hex digest of their canonical serialized set.
  ```

**Observed usage:**

1. [test fixture: `test_roll_opportunity_witness_covers_both_contracts_for_every_expected_session`](../../../../tests/unit/market_data/test_futures_rollover.py#L648)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )

    assert witness.status == "complete"
    assert witness.provenance == "unknown"
    assert RollOpportunityCompletenessWitness.from_metadata(witness.to_metadata()) == witness
    assert len(roll_opportunity_witness_set_sha256((witness,))) == 64

    partial = RollOpportunityCompletenessWitness(
        decision=decision,
        expected_session_dates=("1970-01-01", "1970-01-02"),
        volume_rows=rows[:-1],
# … caller assertions omitted …
```

2. [test fixture: `test_load_verified_futures_bars_converts_ticks_and_preserves_utc`](../../../../tests/unit/market_data/test_futures_training_loader.py#L75)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "a" * 64,
        "b" * 64,
        "fixture-v1",
        "c" * 64,
        "d" * 64,
        roll_opportunity_witness_set_sha256(()),
    )
    master = _master()
    published = partitioned_bars.publish_derived_futures_bar_dataset(
        table,
        tmp_path / "store",
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `volume_crossover_evidence`

**Kind:** function · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Evaluate a calendar-resolved window of sessions already published by ``as_of_ns``.

**Exact API:** {py:obj}`market_data.futures.rollover.volume_crossover_evidence` · **Source:** [market_data/futures/rollover.py:552](../../../../market_data/futures/rollover.py#L552)

**Inputs and outputs:**

- **Args:**

  ```text
  old_id: Instrument identifier for the currently active contract.
  new_id: Instrument identifier for the candidate next contract.
  observations: Completed, publication-timestamped session volumes.
  as_of_ns: UTC nanosecond decision time that bounds usable evidence.
  rule: Required consecutive sessions and exact volume ratio.
  expected_session_dates: Sorted, unique calendar session dates required by the
      crossover rule, in ``YYYY-MM-DD`` form.
  venue_calendar: Published venue sessions used to verify the consecutive window.
  ```

- **Returns:**

  ```text
  Pair of the crossover decision and a lowercase SHA-256 digest of the selected
  rule, expected dates, and eligible evidence rows. Incomplete evidence returns
  ``False`` with a digest of the available rows.
  ```

- **Raises:**

  ```text
  ValueError: If the expected dates do not match the rule, are invalid or
      unordered, or conflicting revisions share an availability time.
  ```

**Observed usage:**

1. [test fixture: `test_volume_crossover_uses_only_completed_published_sessions`](../../../../tests/unit/market_data/test_futures_rollover.py#L190)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_volume_crossover_uses_only_completed_published_sessions() -> None:
    rows = _volumes()
    rule = VolumeCrossoverRule(consecutive_sessions=2, minimum_ratio=Fraction(1, 1))
    expected_session_dates = ("1970-01-01", "1970-01-02")

    before_publication, _ = volume_crossover_evidence(
        "FIXTURE.TEST.OLD",
        "FIXTURE.TEST.NEW",
        rows,
        6_510,
        rule,
        expected_session_dates=expected_session_dates,
        venue_calendar=_volume_calendar(),
    )
    after_publication, digest = volume_crossover_evidence(
        "FIXTURE.TEST.OLD",
        "FIXTURE.TEST.NEW",
        rows,
        6_520,
# … caller assertions omitted …
```

2. [test fixture: `test_volume_crossover_rejects_claimed_close_before_resolved_calendar_close`](../../../../tests/unit/market_data/test_futures_rollover.py#L226)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        rows[0].volume,
        rows[0].source_sha256,
    )

    with pytest.raises(ValueError, match="close does not match resolved venue session"):
        volume_crossover_evidence(
            "FIXTURE.TEST.OLD",
            "FIXTURE.TEST.NEW",
            rows,
            9_000,
            VolumeCrossoverRule(consecutive_sessions=2),
            expected_session_dates=("1970-01-01", "1970-01-02"),
            venue_calendar=_volume_calendar(),
        )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `CalendarRollRule.content_sha256`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Return the content identity of all roll-trigger settings.

**Exact API:** {py:obj}`market_data.futures.rollover.CalendarRollRule.content_sha256` · **Source:** [market_data/futures/rollover.py:86](../../../../market_data/futures/rollover.py#L86)

**Inputs and outputs:**

- **Returns:**

  ```text
  Lowercase SHA-256 digest of the rule ID, timing settings, and optional
  exact volume-crossover threshold.
  ```

**Observed usage:**

1. [production caller: `from_resolved_session`](../../../../market_data/futures/rollover.py#L152)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def from_resolved_session(
    cls,
    *,
    contract_mapping_sha256: str,
    resolved_session: ResolvedVenueSession,
    roll_rule: CalendarRollRule,
    roll_ledger_sha256: str,
    roll_opportunity_witness_sha256: str | None = None,
) -> FuturesFeatureIdentity:
    return cls(
        contract_mapping_sha256=contract_mapping_sha256,
        calendar_revision_sha256=resolved_session.revision.content_sha256,
        roll_rule_id=roll_rule.rule_id,
        roll_rule_sha256=roll_rule.content_sha256,
        roll_ledger_sha256=roll_ledger_sha256,
        roll_opportunity_witness_sha256=roll_opportunity_witness_sha256,
    )
```

2. [production caller: `_roll_evidence_hash`](../../../../market_data/futures/rollover.py#L1148)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "instrument_id": new.spec.instrument_id,
            "source_sha256": new.source_snapshot_sha256,
            "published_at_ns": new.published_at_ns,
            "spec": asdict(new.spec),
        },
        "rule_sha256": rule.content_sha256,
        "decision_ns": decision_ns,
        "effective_ns": effective_ns,
        "volume_evidence_sha256": volume_hash,
    }
    return _canonical_sha256(payload)
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `FuturesFeatureIdentity.content_sha256`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Return a stable hash of contract mapping, calendar, rule, and roll ledger.

**Exact API:** {py:obj}`market_data.futures.rollover.FuturesFeatureIdentity.content_sha256` · **Source:** [market_data/futures/rollover.py:180](../../../../market_data/futures/rollover.py#L180)

**Inputs and outputs:**

- **Returns:**

  ```text
  Lowercase SHA-256 digest of the canonical identity payload.
  ```

**Observed usage:**

1. [production caller: `to_metadata`](../../../../market_data/futures/rollover.py#L210)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def to_metadata(self) -> dict[str, str]:
    metadata = {
        "contract_mapping_sha256": self.contract_mapping_sha256,
        "calendar_revision_sha256": self.calendar_revision_sha256,
        "roll_rule_id": self.roll_rule_id,
        "roll_rule_sha256": self.roll_rule_sha256,
        "roll_ledger_sha256": self.roll_ledger_sha256,
        "content_sha256": self.content_sha256,
    }
    if self.roll_opportunity_witness_sha256 is not None:
        metadata["roll_opportunity_witness_sha256"] = self.roll_opportunity_witness_sha256
    return metadata
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `FuturesFeatureIdentity.from_resolved_session`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Build identity from the exact published calendar revision used by a futures input.

**Exact API:** {py:obj}`market_data.futures.rollover.FuturesFeatureIdentity.from_resolved_session` · **Source:** [market_data/futures/rollover.py:124](../../../../market_data/futures/rollover.py#L124)

**Inputs and outputs:**

- **Args:**

  ```text
  contract_mapping_sha256: Digest of the effective contract mapping.
  resolved_session: Session and publication-aware revision selected for the input.
  roll_rule: Roll policy used to create the linked feature prices.
  roll_ledger_sha256: Digest of the resolved roll decisions and overlap evidence.
  roll_opportunity_witness_sha256: Optional digest of paired opportunity coverage.
  ```

- **Returns:**

  ```text
  Identity covering the mapping, selected calendar revision, rule, and roll ledger.
  ```

- **Raises:**

  ```text
  ValueError: If any supplied identity component is invalid.
  ```

**Observed usage:**

1. [production caller: `_build_identity`](../../../../market_data/futures/identity_resolver.py#L519)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _build_identity(
    *,
    initial_contract: RollContractEvidence,
    mapping_start_ns: int,
    decisions: Sequence[RollDecision],
    overlaps: Sequence[RollOverlap],
    roll_rule: CalendarRollRule,
    resolved_session: ResolvedVenueSession,
    roll_opportunity_witness_sha256: str,
) -> FuturesFeatureIdentity:
    mapping_sha256 = contract_mapping_content_sha256(
        initial_contract.spec.instrument_id,
        mapping_start_ns,
        initial_contract.source_snapshot_sha256,
        decisions,
    )
    ledger_sha256 = roll_ledger_content_sha256(decisions, overlaps)
    return FuturesFeatureIdentity.from_resolved_session(
        contract_mapping_sha256=mapping_sha256,
        resolved_session=resolved_session,
        roll_rule=roll_rule,
        roll_ledger_sha256=ledger_sha256,
        roll_opportunity_witness_sha256=roll_opportunity_witness_sha256,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `FuturesFeatureIdentity.to_metadata`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Return the component payload persisted with feature fit metadata.

**Exact API:** {py:obj}`market_data.futures.rollover.FuturesFeatureIdentity.to_metadata` · **Source:** [market_data/futures/rollover.py:198](../../../../market_data/futures/rollover.py#L198)

**Inputs and outputs:**

- **Returns:**

  ```text
  Mapping, selected calendar revision, rule, ledger, and composite SHA-256 values.
  ```

**Observed usage:**

1. [production caller: `_publish_futures_event_dataset`](../../../../market_data/partitioned_bars.py#L1017)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    if futures_feature_identity is not None:
        if event_kind != "futures_bar":
            raise ValueError("futures feature identity is only valid for futures bars")
        if not isinstance(futures_feature_identity, FuturesFeatureIdentity):
            raise TypeError("futures_feature_identity must be a FuturesFeatureIdentity")
        metadata.update(futures_feature_identity.to_metadata())
        if roll_opportunity_witnesses is None:
            raise ValueError("derived futures bars require roll-opportunity witnesses")
        witness_sha256 = roll_opportunity_witness_set_sha256(roll_opportunity_witnesses)
        if witness_sha256 != futures_feature_identity.roll_opportunity_witness_sha256:
            raise ValueError("roll-opportunity witness set differs from feature identity")
# … caller assertions omitted …
```

2. [production caller: `resolve_dataset`](../../../../market_data/partitioned_bars.py#L1364)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                roll_ledger_sha256=identity_values["roll_ledger_sha256"],
                roll_opportunity_witness_sha256=identity_values.get(
                    "roll_opportunity_witness_sha256"
                ),
            )
            if futures_feature_identity.to_metadata() != identity_values:
                raise ValueError("canonical identity values differ")
        except (KeyError, TypeError, ValueError) as exc:
            raise DatasetResolutionError("manifest has invalid futures feature identity") from exc
    raw_witnesses = manifest.get("roll_opportunity_witnesses")
    roll_opportunity_witnesses: tuple[RollOpportunityCompletenessWitness, ...] | None = None
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `RollOpportunityCompletenessWitness.from_metadata`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Parse and verify a versioned witness stored in a dataset manifest.

**Exact API:** {py:obj}`market_data.futures.rollover.RollOpportunityCompletenessWitness.from_metadata` · **Source:** [market_data/futures/rollover.py:400](../../../../market_data/futures/rollover.py#L400)

**Inputs and outputs:**

- **Args:**

  ```text
  value: Decoded metadata mapping emitted by :meth:`to_metadata`.
  ```

- **Returns:**

  ```text
  A validated immutable witness whose digest and derived fields match ``value``.
  ```

- **Raises:**

  ```text
  ValueError: If the metadata shape, schema, content digest, or derived fields
      do not match the witness reconstructed from the serialized values.
  ```

**Observed usage:**

1. [test fixture: `test_roll_opportunity_witness_covers_both_contracts_for_every_expected_session`](../../../../tests/unit/market_data/test_futures_rollover.py#L647)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        source_scope="fixture:paired-bars",
    )

    assert witness.status == "complete"
    assert witness.provenance == "unknown"
    assert RollOpportunityCompletenessWitness.from_metadata(witness.to_metadata()) == witness
    assert len(roll_opportunity_witness_set_sha256((witness,))) == 64

    partial = RollOpportunityCompletenessWitness(
        decision=decision,
        expected_session_dates=("1970-01-01", "1970-01-02"),
# … caller assertions omitted …
```

2. [production caller: `resolve_dataset`](../../../../market_data/partitioned_bars.py#L1375)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    if raw_witnesses is not None:
        if event_kind != "futures_bar" or not isinstance(raw_witnesses, list):
            raise DatasetResolutionError("roll-opportunity witnesses are misplaced or invalid")
        try:
            roll_opportunity_witnesses = tuple(
                RollOpportunityCompletenessWitness.from_metadata(item) for item in raw_witnesses
            )
            if any(item.status != "complete" for item in roll_opportunity_witnesses):
                raise ValueError("witness set contains incomplete coverage")
            if (
                futures_feature_identity is None
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `RollOpportunityCompletenessWitness.status`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Classify the old/new contract row coverage for the expected session set.

**Exact API:** {py:obj}`market_data.futures.rollover.RollOpportunityCompletenessWitness.status` · **Source:** [market_data/futures/rollover.py:338](../../../../market_data/futures/rollover.py#L338)

**Inputs and outputs:**

- **Returns:**

  ```text
  ``unknown`` when expected sessions were not supplied, ``complete`` when both
  contracts have a row for every expected session, and ``incomplete`` otherwise.
  ```

**Observed usage:**

1. [test fixture: `test_roll_opportunity_witness_covers_both_contracts_for_every_expected_session`](../../../../tests/unit/market_data/test_futures_rollover.py#L645)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        roll_ledger_manifest_sha256="e" * 64,
        coverage_receipt_sha256="f" * 64,
        source_scope="fixture:paired-bars",
    )

    assert witness.status == "complete"
    assert witness.provenance == "unknown"
    assert RollOpportunityCompletenessWitness.from_metadata(witness.to_metadata()) == witness
    assert len(roll_opportunity_witness_set_sha256((witness,))) == 64

    partial = RollOpportunityCompletenessWitness(
# … caller assertions omitted …
```

2. [production caller: `to_metadata`](../../../../market_data/futures/rollover.py#L394)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "coverage_receipt_sha256": self.coverage_receipt_sha256,
            "source_scope": self.source_scope,
            "provenance": self.provenance,
            "effective_from_ns": self.decision.decision_ns,
            "effective_to_ns": self.decision.effective_ns,
            "status": self.status,
        }
        value["content_sha256"] = _canonical_sha256(value)
        return value
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `RollOpportunityCompletenessWitness.to_metadata`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Serialize the witness fields and bind their canonical content hash.

**Exact API:** {py:obj}`market_data.futures.rollover.RollOpportunityCompletenessWitness.to_metadata` · **Source:** [market_data/futures/rollover.py:355](../../../../market_data/futures/rollover.py#L355)

**Inputs and outputs:**

- **Returns:**

  ```text
  A JSON-compatible mapping containing the versioned witness, derived status,
  and SHA-256 digest of its canonical content.
  ```

**Observed usage:**

1. [test fixture: `test_roll_opportunity_witness_covers_both_contracts_for_every_expected_session`](../../../../tests/unit/market_data/test_futures_rollover.py#L647)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        source_scope="fixture:paired-bars",
    )

    assert witness.status == "complete"
    assert witness.provenance == "unknown"
    assert RollOpportunityCompletenessWitness.from_metadata(witness.to_metadata()) == witness
    assert len(roll_opportunity_witness_set_sha256((witness,))) == 64

    partial = RollOpportunityCompletenessWitness(
        decision=decision,
        expected_session_dates=("1970-01-01", "1970-01-02"),
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
