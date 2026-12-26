# Live runtime

`live/` applies broker-neutral decision and risk contracts to streaming or
paper-trading inputs. It owns runtime composition, strategy adaptation, and
live-safe state handling; broker-specific calls belong to `integrations/`.

The runtime should validate provider metadata and action schemas before
execution, preserve causal bar/tick ordering, apply configured risk controls,
and make failures observable. Historical simulation parity is a separate
claim that requires evidence; shared interfaces alone do not prove identical
fills.

`live.contract.provider` binds an explicitly selected provider to an exact
account, environment, routing realm, instrument map, credentials-by-reference,
and declared capabilities. Its registry has no default provider fallback and
requires external evidence checks before resolving secrets. Provider profiles
are empty by default in `config/base/default.yaml`; named accounts stay disabled
until their own certification evidence is supplied. This software contract does
not establish provider connectivity, entitlement, or live readiness.

See the [live guide](../docs/reference/packages/live.md),
[live execution sequence](../docs/architecture/runtime/live_execution.md),
and [deployment boundary](../docs/deployment/paper-to-live.md).

## Runtime path

The runtime receives market updates, assembles the configured observation,
asks a decision provider for a schema-compatible action, translates that
action into an intent, applies local risk checks, and forwards eligible orders
through a broker-neutral strategy interface. The adapter layer communicates
with the external platform. Disconnects, stale data, rejected orders, partial
fills, and shutdown behavior must be observable and handled explicitly.

`live/operability/watchdog.py` provides a pure entry-dispatch decision over injected, timestamped health evidence. Invalid or unavailable required evidence blocks new entry dispatch; the evaluator does not place or cancel orders, flatten positions, clear hard latches, or establish that exit/reduce-only requests remain available through the shared risk gate. No production caller is wired yet.

`live.contract.orders.OcoChildLifecycle` composes acknowledged protective
target and stop `OrderRecord`s at the actual filled position size. A child fill
updates the shared residual and requests cancel/replace when the sibling quantity
no longer matches. It uses `OrderRecord` for duplicate and late-fill handling,
accepts a newer fill after cancel acknowledgement without reopening that order,
and refuses aggregate overfills. The group reconciles broker events only; it
does not submit orders, model passive queue position, or establish provider
acknowledgement behavior.

Historical replay, paper trading, and live submission are distinct modes.
Shared schemas do not guarantee identical timing or fills. Keep broker I/O out
of reusable decision and simulation packages. Tests are under
`tests/unit/live/` and broker adapter tests under the integration package;
never treat a mocked broker test as live connectivity evidence.

## Purpose

The live package connects validated decisions to runtime market, account, and execution services.

## Public API

Use the live runtime and strategy interfaces documented under this package; broker-specific adapters belong to `integrations`.

## Invariants

Keep configured risk limits aligned with training/account limits. Preserve hard floors and breach latches, and do not bypass execution validation.

## Module size exceptions

| Module | Reason |
| --- | --- |
| `control_plane/oms.py` | Durable intent/order transitions, fencing, outbox writes, and snapshot reconciliation share transactional state boundaries; extraction needs crash and concurrency characterization before changing those boundaries. |
| `contract/runtime.py` | Broker-neutral submit, reconciliation, and durable state transitions share one runtime ownership boundary; extraction needs crash and replay characterization before changing those transaction semantics. |
| `contract/provider.py` | Dynamic provider profile validation, capability narrowing, credential-by-reference checks, and exact-key registry enforcement share one security-critical trust boundary. |
