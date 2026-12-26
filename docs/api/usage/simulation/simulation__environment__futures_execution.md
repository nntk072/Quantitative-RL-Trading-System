# Simulation · `environment.futures_execution`

This page contains 23 public callable records owned by `simulation.environment.futures_execution`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `FuturesAdmissionTransition`

**Kind:** class · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Result of a simulator admission and atomic position transition.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesAdmissionTransition` · **Source:** [simulation/environment/futures_execution.py:784](../../../../simulation/environment/futures_execution.py#L784)

**Observed usage:**

1. [production caller: `admit_and_open`](../../../../simulation/environment/futures_execution.py#L877)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
        with self._lock:
            signature = _order_signature(intent)
            existing = self._orders.get(intent.client_order_id)
            if existing is not None:
                if existing[0] != signature:
                    return FuturesAdmissionTransition(
                        False,
                        "futures_client_order_id_conflict",
                        self._snapshot,
                        existing[1].order_risk,
                    )
                return replace(existing[1], replayed=True)

            current = self._snapshot
            if intent.policy != current.policy:
                return FuturesAdmissionTransition(
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesDepthBook`

**Kind:** class · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Validated as-of depth snapshot with feed identity and sequence continuity.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesDepthBook` · **Source:** [simulation/environment/futures_execution.py:108](../../../../simulation/environment/futures_execution.py#L108)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `_book`](../../../../tests/unit/simulation/test_futures_depth_sweep.py#L15)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _book(
    levels: tuple[FuturesDepthLevel, ...], *, sequence_contiguous: bool = True
) -> FuturesDepthBook:
    return FuturesDepthBook(
        instrument_id="MES",
        source_id="synthetic-feed",
        channel_id="depth-channel",
        reset_epoch="epoch-1",
        snapshot_sequence=10,
        source_sequence=12,
        event_index=1,
        source_time_ns=100,
        received_at_ns=110,
        available_at_ns=110,
        sequence_contiguous=sequence_contiguous,
        levels=levels,
    )
```

2. [test fixture: `_intent`](../../../../tests/unit/simulation/test_futures_pending_order_admission.py#L232)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        impact_model_id="synthetic-impact-v1",
        stale_data_policy_id="synthetic-stale-v1",
        partial_fill_policy=partial_fill_policy,
        max_quote_age_ns=1_000_000_000,
    )
    book = matching_book or FuturesDepthBook(
        instrument_id="MES",
        source_id="synthetic-source",
        channel_id="synthetic-channel",
        reset_epoch="synthetic-epoch-1",
        snapshot_sequence=12,
        source_sequence=12,
        event_index=0,
        source_time_ns=decision_ns - 100,
        received_at_ns=decision_ns - 50,
        available_at_ns=decision_ns - 50,
        sequence_contiguous=True,
        levels=(
            FuturesDepthLevel("bid", 400, available_contracts),
            FuturesDepthLevel("ask", entry_ticks, available_contracts),
        ),
    )
    return FuturesVerifiedOrderInput(
        client_order_id=client_order_id,
        instrument_id="MES",
        side="buy",
        lots=lots,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesDepthFill`

**Kind:** class · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Exact quantity consumed at one matching-book price level.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesDepthFill` · **Source:** [simulation/environment/futures_execution.py:62](../../../../simulation/environment/futures_execution.py#L62)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `sweep_market_order`](../../../../simulation/environment/futures_execution.py#L226)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        remaining = requested_contracts
        fills: list[FuturesDepthFill] = []
        for level in eligible:
            filled = min(remaining, level.contracts)
            if filled:
                fills.append(FuturesDepthFill(level.price_ticks, filled))
                remaining -= filled
            if remaining == 0:
                break
        return FuturesDepthSweep(requested_contracts, available_contracts, tuple(fills))
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesDepthLevel`

**Kind:** class · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** One visible price level in an exact futures book snapshot.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesDepthLevel` · **Source:** [simulation/environment/futures_execution.py:38](../../../../simulation/environment/futures_execution.py#L38)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `test_market_order_sweeps_finite_depth_in_price_priority`](../../../../tests/unit/simulation/test_futures_depth_sweep.py#L37)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_market_order_sweeps_finite_depth_in_price_priority(
    side: Literal["buy", "sell"],
    levels: tuple[FuturesDepthLevel, ...],
    expected: tuple[tuple[int, int], ...],
) -> None:
    sweep = _book(levels).sweep_market_order(side, 3, order_arrival_time_ns=120, max_book_age_ns=30)

    assert tuple((fill.price_ticks, fill.contracts) for fill in sweep.fills) == expected
    assert sweep.filled_contracts == 3
    assert sweep.cancelled_contracts == 0
```

2. [test fixture: `test_partial_ioc_sweep_reports_only_depth_filled_and_cancelled_quantity`](../../../../tests/unit/simulation/test_futures_depth_sweep.py#L71)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_partial_ioc_sweep_reports_only_depth_filled_and_cancelled_quantity() -> None:
    book = _book(
        (
            FuturesDepthLevel("bid", 400, 4),
            FuturesDepthLevel("ask", 401, 1),
            FuturesDepthLevel("ask", 402, 1),
        )
    )

    sweep = book.sweep_market_order("buy", 3, order_arrival_time_ns=120, max_book_age_ns=30)

    assert tuple((fill.price_ticks, fill.contracts) for fill in sweep.fills) == ((401, 1), (402, 1))
    assert sweep.filled_contracts == 2
    assert sweep.cancelled_contracts == 1
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesDepthSweep`

**Kind:** class · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Finite-depth result for one market order against an as-of book.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesDepthSweep` · **Source:** [simulation/environment/futures_execution.py:75](../../../../simulation/environment/futures_execution.py#L75)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `sweep_market_order`](../../../../simulation/environment/futures_execution.py#L230)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            if filled:
                fills.append(FuturesDepthFill(level.price_ticks, filled))
                remaining -= filled
            if remaining == 0:
                break
        return FuturesDepthSweep(requested_contracts, available_contracts, tuple(fills))
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesExecutionFillEvidence`

**Kind:** class · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** One exact execution result backed by finite depth and ordered timestamps.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesExecutionFillEvidence` · **Source:** [simulation/environment/futures_execution.py:234](../../../../simulation/environment/futures_execution.py#L234)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `_intent`](../../../../tests/unit/simulation/test_futures_pending_order_admission.py#L276)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        mapping=mapping,
        instrument=instrument,
        instrument_master_sha256=master_sha,
        policy=policy,
        account=account_state,
        execution=FuturesExecutionFillEvidence(
            fill_model_id=profile.fill_model_id,
            latency_model_id=profile.latency_model_id,
            depth_model_id=profile.depth_model_id,
            impact_model_id=profile.impact_model_id,
            stale_data_policy_id=profile.stale_data_policy_id,
            partial_fill_policy=profile.partial_fill_policy,
            filled_contracts=filled_contracts,
            order_time_ns=decision_ns,
            arrival_time_ns=decision_ns,
            fill_time_ns=decision_ns,
            acknowledgement_time_ns=decision_ns,
            fill_report_time_ns=decision_ns,
            available_contracts=available_contracts,
            fill_bid_ticks=400,
            fill_ask_ticks=entry_ticks,
            matching_book=book,
        ),
        execution_profile=profile,
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesSimulatorAccountSnapshot`

**Kind:** class · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** One committed simulator account and position state.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesSimulatorAccountSnapshot` · **Source:** [simulation/environment/futures_execution.py:773](../../../../simulation/environment/futures_execution.py#L773)

**Observed usage:**

1. [production caller: `__init__`](../../../../simulation/environment/futures_execution.py#L836)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def __init__(
    self,
    *,
    execution_profile: FuturesExecutionProfile,
    policy: FuturesAccountPolicy,
    account_view: FuturesAccountView,
    account: AccountState,
    position: Position | None = None,
) -> None:
    if policy != execution_profile.policy:
        raise ValueError("simulator account policy differs from the execution profile")
    if account_view.account_id != policy.account_id:
        raise ValueError("account state and policy scope differ")
    if account_view.risk_state_id is None or account_view.risk_state_version is None:
        raise ValueError("simulator account transition requires a versioned account state")
    if _account_equity_cents(account) != account_view.equity_cents:
        raise ValueError("simulator account equity differs from its versioned risk view")
    self._snapshot = FuturesSimulatorAccountSnapshot(
        execution_profile, policy, account_view, account, position
    )
    self._orders: dict[str, tuple[tuple[object, ...], FuturesAdmissionTransition]] = {}
    self._position_order_id: str | None = None
    self._lock = RLock()
```

2. [production caller: `admit_and_open`](../../../../simulation/environment/futures_execution.py#L980)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                order_risk,
                staged.account,
                intent.execution.fill_time_ns,
                filled_decision.account_floor_cents,
            )
            self._snapshot = FuturesSimulatorAccountSnapshot(
                current.execution_profile,
                current.policy,
                committed_view,
                staged.account,
                staged.position,
            )
            self._position_order_id = intent.client_order_id
            result = FuturesAdmissionTransition(True, "admitted", self._snapshot, order_risk)
            self._orders[intent.client_order_id] = (signature, result)
            return result
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesSimulatorAccountTransition`

**Kind:** class · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Account-scoped exact admission with version checks and idempotent open commit.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesSimulatorAccountTransition` · **Source:** [simulation/environment/futures_execution.py:807](../../../../simulation/environment/futures_execution.py#L807)

**Observed usage:**

1. [test fixture: `test_stale_account_version_refuses_before_staging_position`](../../../../tests/unit/simulation/test_futures_pending_order_admission.py#L445)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_stale_account_version_refuses_before_staging_position() -> None:
    initial = _intent()
    transition = FuturesSimulatorAccountTransition(
        execution_profile=initial.execution_profile,
        policy=initial.policy,
        account_view=initial.account,
        account=AccountState(initial_balance=100_000.0),
    )
    assert transition.admit_and_open(initial, _staged_open).allowed
    stale = replace(
        initial,
        client_order_id="synthetic-order-2",
        account=replace(initial.account, risk_state_version=0),
# … caller assertions omitted …
```

2. [test fixture: `test_identical_order_replay_is_idempotent_and_changed_payload_conflicts`](../../../../tests/unit/simulation/test_futures_pending_order_admission.py#L475)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_identical_order_replay_is_idempotent_and_changed_payload_conflicts() -> None:
    intent = _intent()
    transition = FuturesSimulatorAccountTransition(
        execution_profile=intent.execution_profile,
        policy=intent.policy,
        account_view=intent.account,
        account=AccountState(initial_balance=100_000.0),
    )
    first = transition.admit_and_open(intent, _staged_open)
    replay = transition.admit_and_open(
        intent, lambda _risk: pytest.fail("replay must not stage again")
    )
    changed = replace(intent, stop_ticks=398)
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesStagedOpen`

**Kind:** class · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Broker position and account copy built before the atomic simulator commit.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesStagedOpen` · **Source:** [simulation/environment/futures_execution.py:765](../../../../simulation/environment/futures_execution.py#L765)

**Observed usage:**

1. [test fixture: `_staged_open`](../../../../tests/unit/simulation/test_futures_pending_order_admission.py#L382)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _staged_open(_risk: FuturesOrderRisk) -> FuturesStagedOpen:
    account = AccountState(initial_balance=100_000.0)
    lots = _risk.contracts / 4
    position = Position(
        1,
        lots,
        100.25,
        10.0,
        100.0,
        initial_size=lots,
        futures_contracts=_risk.contracts,
    )
    return FuturesStagedOpen(position, account)
```

2. [production caller: `_stage_verified_futures_open`](../../../../simulation/environment/entries/execution.py#L417)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            ),
        )
        if position is None:
            raise FuturesPositionStageRefusal("insufficient_margin")
        self.broker.mark_to_market(staged_account, position, (bid, ask))
        return FuturesStagedOpen(position=position, account=staged_account)
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesVerifiedOrderInput`

**Kind:** class · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Immutable source-bound order evidence consumed by simulator admission.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesVerifiedOrderInput` · **Source:** [simulation/environment/futures_execution.py:322](../../../../simulation/environment/futures_execution.py#L322)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `_intent`](../../../../tests/unit/simulation/test_futures_pending_order_admission.py#L249)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        levels=(
            FuturesDepthLevel("bid", 400, available_contracts),
            FuturesDepthLevel("ask", entry_ticks, available_contracts),
        ),
    )
    return FuturesVerifiedOrderInput(
        client_order_id=client_order_id,
        instrument_id="MES",
        side="buy",
        lots=lots,
        entry_ticks=entry_ticks,
        stop_ticks=stop_ticks,
        quote_bid_ticks=400,
        quote_ask_ticks=entry_ticks,
        quote_source_id="synthetic-source",
        quote_source_channel_id="synthetic-channel",
        quote_reset_epoch="synthetic-epoch-1",
        quote_sequence=12,
        quote_source_ns=decision_ns - 100,
        quote_received_ns=decision_ns - 50,
        decision_time_ns=decision_ns,
        decision_bar_index=decision_bar_index,
        decision_bar_ohlc_ticks=decision_bar_ohlc_ticks,
        dataset_manifest_sha256="3" * 64,
        dataset_available_at_ns=decision_ns - 1_000,
        dataset_instrument_master_sha256=master_sha,
        futures_feature_identity=identity,
        mapping=mapping,
        instrument=instrument,
        instrument_master_sha256=master_sha,
        policy=policy,
        account=account_state,
        execution=FuturesExecutionFillEvidence(
            fill_model_id=profile.fill_model_id,
            latency_model_id=profile.latency_model_id,
            depth_model_id=profile.depth_model_id,
            impact_model_id=profile.impact_model_id,
            stale_data_policy_id=profile.stale_data_policy_id,
            partial_fill_policy=profile.partial_fill_policy,
            filled_contracts=filled_contracts,
            order_time_ns=decision_ns,
            arrival_time_ns=decision_ns,
            fill_time_ns=decision_ns,
            acknowledgement_time_ns=decision_ns,
            fill_report_time_ns=decision_ns,
            available_contracts=available_contracts,
            fill_bid_ticks=400,
            fill_ask_ticks=entry_ticks,
            matching_book=book,
        ),
        execution_profile=profile,
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesDepthBook.sweep_market_order`

**Kind:** method · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Sweep finite visible depth in price priority after an order arrives.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesDepthBook.sweep_market_order` · **Source:** [simulation/environment/futures_execution.py:175](../../../../simulation/environment/futures_execution.py#L175)

**Inputs and outputs:**

- **Args:**

  ```text
  side: Market-order side.
  requested_contracts: Positive exact number of contracts requested.
  order_arrival_time_ns: UTC nanoseconds when the order reaches matching.
  max_book_age_ns: Maximum source-to-arrival age of the book.
  ```

- **Returns:**

  ```text
  The available depth and exact price-priority fills. Any unfilled IOC
  remainder is derived by ``FuturesDepthSweep.cancelled_contracts``.
  ```

- **Raises:**

  ```text
  ValueError: If the request is invalid, the book is unavailable, stale,
      or has ambiguous same-time source ordering.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = FuturesDepthBook(...)
result = instance.sweep_market_order(side=..., requested_contracts=..., order_arrival_time_ns=..., max_book_age_ns=...)
```

**Lifecycle context:** This callable participates in `FuturesDepthBook`: Validated as-of depth snapshot with feed identity and sequence continuity. Related public lifecycle methods: {py:obj}`simulation.environment.futures_execution.FuturesDepthBook.sweep_market_order`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesDepthSweep.cancelled_contracts`

**Kind:** method · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Return the unfilled IOC remainder.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesDepthSweep.cancelled_contracts` · **Source:** [simulation/environment/futures_execution.py:98](../../../../simulation/environment/futures_execution.py#L98)

**Inputs and outputs:**

- **Returns:**

  ```text
  Requested quantity not consumed from available depth.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = FuturesDepthSweep(...)
value = instance.cancelled_contracts
```

**Lifecycle context:** This callable participates in `FuturesDepthSweep`: Finite-depth result for one market order against an as-of book. Related public lifecycle methods: {py:obj}`simulation.environment.futures_execution.FuturesDepthSweep.filled_contracts`, {py:obj}`simulation.environment.futures_execution.FuturesDepthSweep.cancelled_contracts`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesDepthSweep.filled_contracts`

**Kind:** method · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Return the quantity consumed from the book.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesDepthSweep.filled_contracts` · **Source:** [simulation/environment/futures_execution.py:89](../../../../simulation/environment/futures_execution.py#L89)

**Inputs and outputs:**

- **Returns:**

  ```text
  Exact integer quantity across the recorded fill levels.
  ```

**Observed usage:**

1. [production caller: `cancelled_contracts`](../../../../simulation/environment/futures_execution.py#L104)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def cancelled_contracts(self) -> int:
    return self.requested_contracts - self.filled_contracts
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesSimulatorAccountTransition.admit_and_open`

**Kind:** method · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Reserve, stage and atomically commit one futures position.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesSimulatorAccountTransition.admit_and_open` · **Source:** [simulation/environment/futures_execution.py:853](../../../../simulation/environment/futures_execution.py#L853)

**Inputs and outputs:**

- **Args:**

  ```text
  intent: Verified order and account evidence to admit.
  stage_open: Callback that builds an isolated position and account copy.
  ```

- **Returns:**

  ```text
  Admission receipt with the committed snapshot or a stable refusal reason.
  ```

**Observed usage:**

1. [test fixture: `test_stale_account_version_refuses_before_staging_position`](../../../../tests/unit/simulation/test_futures_pending_order_admission.py#L451)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        execution_profile=initial.execution_profile,
        policy=initial.policy,
        account_view=initial.account,
        account=AccountState(initial_balance=100_000.0),
    )
    assert transition.admit_and_open(initial, _staged_open).allowed
    stale = replace(
        initial,
        client_order_id="synthetic-order-2",
        account=replace(initial.account, risk_state_version=0),
    )
# … caller assertions omitted …
```

2. [test fixture: `test_identical_order_replay_is_idempotent_and_changed_payload_conflicts`](../../../../tests/unit/simulation/test_futures_pending_order_admission.py#L481)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        execution_profile=intent.execution_profile,
        policy=intent.policy,
        account_view=intent.account,
        account=AccountState(initial_balance=100_000.0),
    )
    first = transition.admit_and_open(intent, _staged_open)
    replay = transition.admit_and_open(
        intent, lambda _risk: pytest.fail("replay must not stage again")
    )
    changed = replace(intent, stop_ticks=398)
    conflict = transition.admit_and_open(
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesSimulatorAccountTransition.commit_close`

**Kind:** method · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Commit broker/account close state with a full-close risk release.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesSimulatorAccountTransition.commit_close` · **Source:** [simulation/environment/futures_execution.py:992](../../../../simulation/environment/futures_execution.py#L992)

**Inputs and outputs:**

- **Args:**

  ```text
  position: Currently committed position being closed.
  staged_position: Broker-produced position after the requested close.
  staged_account: Isolated account state after the close fill.
  publish_environment: Callback that publishes the staged environment state.
  rollback_environment: Callback restoring the prior state if publish fails.
  ```

- **Returns:**

  ```text
  Whether the staged close was committed.
  ```

**Observed usage:**

1. [test fixture: `test_partial_close_retains_full_reservation_until_position_is_flat`](../../../../tests/unit/simulation/test_futures_pending_order_admission.py#L1033)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    def rollback_partial_close() -> None:
        position.size = original_size
        position.futures_contracts = original_contracts

    assert transition.commit_close(
        position,
        partial_position,
        partial_account,
        publish_environment=publish_partial_close,
        rollback_environment=rollback_partial_close,
    )
    assert transition.snapshot.account_view.open_risk_cents == 7_700
    assert transition.snapshot.account_view.open_contracts == 1

    full_position = replace(position, size=0.0, futures_contracts=0)
    full_account = AccountState(initial_balance=opened.snapshot.account.initial_balance)
# … caller assertions omitted …
```

2. [test fixture: `test_full_close_publish_failure_rolls_back_environment_and_reservation`](../../../../tests/unit/simulation/test_futures_pending_order_admission.py#L1287)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        position.size = old_size
        position.futures_contracts = old_contracts
        environment_position = position

    with pytest.raises(RuntimeError, match="publish failed"):
        transition.commit_close(
            position,
            replace(position, size=0.0, futures_contracts=0),
            AccountState(initial_balance=100_000.0),
            publish_environment=fail_publish,
            rollback_environment=rollback,
        )

    assert transition.snapshot is before
    assert environment_position is position
    assert position.size == old_size
    assert transition.snapshot.account_view.open_risk_cents == 3_850
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesSimulatorAccountTransition.record_verified_close_time`

**Kind:** method · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Advance observation time only from an exact, monotonic close fill timestamp.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesSimulatorAccountTransition.record_verified_close_time` · **Source:** [simulation/environment/futures_execution.py:1069](../../../../simulation/environment/futures_execution.py#L1069)

**Inputs and outputs:**

- **Args:**

  ```text
  fill_time_ns: Nonnegative UTC nanoseconds from the verified close fill.
  ```

- **Returns:**

  ```text
  Whether the timestamp was valid and monotonic.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = FuturesSimulatorAccountTransition(...)
result = instance.record_verified_close_time(fill_time_ns=...)
```

**Lifecycle context:** This callable participates in `FuturesSimulatorAccountTransition`: Account-scoped exact admission with version checks and idempotent open commit. Related public lifecycle methods: {py:obj}`simulation.environment.futures_execution.FuturesSimulatorAccountTransition.snapshot`, {py:obj}`simulation.environment.futures_execution.FuturesSimulatorAccountTransition.admit_and_open`, {py:obj}`simulation.environment.futures_execution.FuturesSimulatorAccountTransition.commit_close`, {py:obj}`simulation.environment.futures_execution.FuturesSimulatorAccountTransition.record_verified_close_time`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesSimulatorAccountTransition.snapshot`

**Kind:** method · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Return the currently committed account/position state.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesSimulatorAccountTransition.snapshot` · **Source:** [simulation/environment/futures_execution.py:844](../../../../simulation/environment/futures_execution.py#L844)

**Inputs and outputs:**

- **Returns:**

  ```text
  Immutable account and position snapshot.
  ```

**Observed usage:**

1. [test fixture: `test_stale_account_version_refuses_before_staging_position`](../../../../tests/unit/simulation/test_futures_pending_order_admission.py#L469)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    result = transition.admit_and_open(stale, stage)

    assert not result.allowed
    assert result.reason == "futures_risk_state_version_mismatch"
    assert not staged
    assert transition.snapshot.account_view.risk_state_version == 1
    assert transition.snapshot.position is not None
```

2. [test fixture: `test_identical_order_replay_is_idempotent_and_changed_payload_conflicts`](../../../../tests/unit/simulation/test_futures_pending_order_admission.py#L494)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    assert first.allowed
    assert replay.allowed and replay.replayed
    assert replay.snapshot is first.snapshot
    assert conflict.reason == "futures_client_order_id_conflict"
    assert transition.snapshot.account_view.risk_state_version == 1
    assert transition.snapshot.account_view.open_contracts == 1
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesVerifiedOrderInput.cancelled_contracts`

**Kind:** method · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Return the IOC remainder cancelled after the reported fill.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesVerifiedOrderInput.cancelled_contracts` · **Source:** [simulation/environment/futures_execution.py:589](../../../../simulation/environment/futures_execution.py#L589)

**Inputs and outputs:**

- **Returns:**

  ```text
  Requested contracts that were not consumed from finite depth.
  ```

**Observed usage:**

1. [production caller: `_try_enter_position`](../../../../simulation/environment/entries/execution.py#L619)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                    "actual_tick_time": fill_time,
                    "execution_latency_ns": execution.fill_time_ns - execution.order_time_ns,
                    "futures_available_contracts": execution.available_contracts,
                    "futures_requested_contracts": intent.requested_contracts,
                    "futures_filled_contracts": intent.filled_contracts,
                    "futures_cancelled_contracts": intent.cancelled_contracts,
                    "futures_fill_model_id": execution.fill_model_id,
                    "futures_latency_model_id": execution.latency_model_id,
                    "futures_depth_model_id": execution.depth_model_id,
                    "futures_impact_model_id": execution.impact_model_id,
                    "futures_stale_data_policy_id": execution.stale_data_policy_id,
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesVerifiedOrderInput.depth_sweep`

**Kind:** method · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Return the price-priority sweep against the verified as-of book.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesVerifiedOrderInput.depth_sweep` · **Source:** [simulation/environment/futures_execution.py:598](../../../../simulation/environment/futures_execution.py#L598)

**Inputs and outputs:**

- **Returns:**

  ```text
  Exact price-level fills and available opposing-side depth.
  ```

**Observed usage:**

1. [production caller: `_stage_verified_futures_open`](../../../../simulation/environment/entries/execution.py#L411)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            fill_time_ns=intent.execution.fill_time_ns,
            available_contracts=intent.execution.available_contracts,
            fill_bid_ticks=intent.execution.fill_bid_ticks,
            fill_ask_ticks=intent.execution.fill_ask_ticks,
            fill_levels=tuple(
                (fill.price_ticks, fill.contracts) for fill in intent.depth_sweep.fills
            ),
        )
        if position is None:
            raise FuturesPositionStageRefusal("insufficient_margin")
        self.broker.mark_to_market(staged_account, position, (bid, ask))
# … caller assertions omitted …
```

2. [production caller: `filled_contracts`](../../../../simulation/environment/futures_execution.py#L586)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def filled_contracts(self) -> int:
    return self.depth_sweep.filled_contracts
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesVerifiedOrderInput.filled_contracts`

**Kind:** method · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Return the exact quantity filled by the selected execution policy.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesVerifiedOrderInput.filled_contracts` · **Source:** [simulation/environment/futures_execution.py:580](../../../../simulation/environment/futures_execution.py#L580)

**Inputs and outputs:**

- **Returns:**

  ```text
  Exact contracts consumed from the verified matching book.
  ```

**Observed usage:**

1. [production caller: `_try_enter_position`](../../../../simulation/environment/entries/execution.py#L618)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                    ),
                    "actual_tick_time": fill_time,
                    "execution_latency_ns": execution.fill_time_ns - execution.order_time_ns,
                    "futures_available_contracts": execution.available_contracts,
                    "futures_requested_contracts": intent.requested_contracts,
                    "futures_filled_contracts": intent.filled_contracts,
                    "futures_cancelled_contracts": intent.cancelled_contracts,
                    "futures_fill_model_id": execution.fill_model_id,
                    "futures_latency_model_id": execution.latency_model_id,
                    "futures_depth_model_id": execution.depth_model_id,
                    "futures_impact_model_id": execution.impact_model_id,
# … caller assertions omitted …
```

2. [production caller: `cancelled_contracts`](../../../../simulation/environment/futures_execution.py#L595)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def cancelled_contracts(self) -> int:
    return self.requested_contracts - self.filled_contracts
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesVerifiedOrderInput.filled_stop_risk_cents`

**Kind:** method · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Return fee-exclusive stop risk for the exact consumed price levels.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesVerifiedOrderInput.filled_stop_risk_cents` · **Source:** [simulation/environment/futures_execution.py:612](../../../../simulation/environment/futures_execution.py#L612)

**Inputs and outputs:**

- **Returns:**

  ```text
  Whole-cent stop risk for consumed contracts, including configured
  adverse execution ticks and excluding separately charged fees.
  ```

**Observed usage:**

1. [production caller: `admit_and_open`](../../../../simulation/environment/futures_execution.py#L939)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                    False, decision.reason, self._snapshot, order_risk
                )

            filled_contracts = intent.filled_contracts
            try:
                filled_stop_risk_cents = intent.filled_stop_risk_cents
            except ValueError:
                return FuturesAdmissionTransition(
                    False,
                    "futures_partial_risk_not_integral_cents",
                    current,
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesVerifiedOrderInput.matches_context`

**Kind:** method · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Return whether the source order binds to the requested simulator intent.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesVerifiedOrderInput.matches_context` · **Source:** [simulation/environment/futures_execution.py:631](../../../../simulation/environment/futures_execution.py#L631)

**Inputs and outputs:**

- **Args:**

  ```text
  context: Immutable simulator context that the provider was asked to satisfy.
  ```

- **Returns:**

  ```text
  Whether the order identity, geometry, timing, profile and account all match.
  ```

**Observed usage:**

1. [production caller: `_admit_futures_position`](../../../../simulation/environment/entries/execution.py#L322)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        try:
            intent = provider(context)
        except Exception:
            self._reject("futures_risk_inputs_missing_or_mismatched")
            return None
        if not isinstance(intent, FuturesVerifiedOrderInput) or not intent.matches_context(context):
            self._reject("futures_risk_inputs_missing_or_mismatched")
            return None
        if transition is None:
            try:
                transition = FuturesSimulatorAccountTransition(
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `FuturesVerifiedOrderInput.requested_contracts`

**Kind:** method · **Status:** stable · **Owner:** `simulation.environment.futures_execution`

**Purpose:** Return the exact contract quantity requested by the order.

**Exact API:** {py:obj}`simulation.environment.futures_execution.FuturesVerifiedOrderInput.requested_contracts` · **Source:** [simulation/environment/futures_execution.py:565](../../../../simulation/environment/futures_execution.py#L565)

**Inputs and outputs:**

- **Returns:**

  ```text
  Exact integer quantity implied by the lot mapping.
  ```

**Observed usage:**

1. [production caller: `_try_enter_position`](../../../../simulation/environment/entries/execution.py#L617)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                        execution.arrival_time_ns, unit="ns", tz="UTC"
                    ),
                    "actual_tick_time": fill_time,
                    "execution_latency_ns": execution.fill_time_ns - execution.order_time_ns,
                    "futures_available_contracts": execution.available_contracts,
                    "futures_requested_contracts": intent.requested_contracts,
                    "futures_filled_contracts": intent.filled_contracts,
                    "futures_cancelled_contracts": intent.cancelled_contracts,
                    "futures_fill_model_id": execution.fill_model_id,
                    "futures_latency_model_id": execution.latency_model_id,
                    "futures_depth_model_id": execution.depth_model_id,
# … caller assertions omitted …
```

2. [production caller: `cancelled_contracts`](../../../../simulation/environment/futures_execution.py#L595)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def cancelled_contracts(self) -> int:
    return self.requested_contracts - self.filled_contracts
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`
