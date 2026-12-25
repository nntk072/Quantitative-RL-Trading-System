# Integrations

`integrations/` adapts external execution and data systems to broker-neutral
contracts. Its subpackages include injected-terminal MetaTrader and normalized
client IBKR, Rithmic, Tradovate, and CQG broker adapters, plus Databento and
Rithmic market-data adapters.
Keep vendor objects, constants, and network/session behavior inside this
boundary; do not let broker SDK types leak into the simulation or decisioning
core.

An adapter maps external quotes, positions, orders, and events into shared
domain contracts. It must handle unavailable connections, rejected orders,
partial fills, and unit/timezone conversion explicitly. Paper/live operation
requires its own deployment checks and should not be inferred from backtest
success.

See the [integration guide](../docs/reference/packages/integrations.md) and
[live runtime guide](../live/README.md).
The [MetaTrader guide](mt5/README.md) documents the current adapter components
and their order boundary.

`integrations/provider_factories.py` registers exact IBKR, Rithmic, Tradovate,
CQG WebAPI, and generic MT5-terminal factories with the shared provider
registry. Async connections run on a caller-owned event loop on another thread.
The registry requires enabled profiles and external evidence checks before it
resolves credentials; it does not select a fallback provider. Registration and
fake-transport tests do not establish provider conformance, entitlement, or
exact-account certification.

The provider packages contain separate native bindings. IBKR uses the optional
`ib_async` package and validates the connected account and exact contract routes;
its current native binding does not establish complete reconciliation or
execution finality. Rithmic uses the optional `async_rithmic` package and
normalizes exchange fill callbacks only when every configured route has an exact
price tick; it rejects mismatched account/contract identity, non-integral tick
prices, and quantities that are not exact contract multiples. Quote callbacks,
including partial BBO updates normalized to exact configured ticks, feed the
shared adapter. Its lifecycle stream reports exact local-order open, modified,
trigger-pending, and cancel-complete events, plus exchange rejections. Filled
completion retires only the local callback correlation; exact exchange fill
events remain the source of execution economics. Unknown completion reasons and
unmatched user tags do not create order reports. Limit orders require exact
configured price ticks. Complete reconciliation and execution finality remain
disabled, so the shared runtime keeps entry disabled for this native binding.
Tradovate implements authentication, verifies the configured account against
`account/list`, and starts `user/syncrequest` with that exact account ID over an
injected HTTP/WebSocket transport. It normalizes bounded order property and
fill events using exact contract, tick, lot, and timestamp checks; duplicate
fills are idempotent and conflicting fill changes fail closed. Quote streaming
and complete reconciliation remain disabled. CQG implements generated-
protobuf WebSocket login, an exact account-scoped order subscription, market-
order mapping, and one message reader that correlates concurrent order replies
by client order ID, routes rejects by their request ID, and checks account and
contract scope. Startup waits for a successful subscription status, handles a
temporary disconnected status while waiting for initial confirmation, and
preserves messages received before confirmation. After an established
subscription disconnects, order submission and event polling remain blocked
until a fresh connection, even if CQG later reports success. A successful
subscription response does not imply snapshot
completion. For known local order chains, it normalizes place acknowledgments,
original-order rejection, expiry, cancel acknowledgment, and exact tick/lot-mapped
trade fills. It fails closed on fill corrections, cancels, busts, unsupported
cancel/modify outcomes, or other unmodeled transaction statuses. The default CQG
transport does not subscribe to quotes, positions, or account summaries and does
not provide complete order, execution, position, or account snapshots; its
generated SDK module must be provided separately. The shared adapter keeps quote,
reconciliation, and execution-finality capabilities disabled. Each provider
adapter fails closed when a profile claims capabilities its client does not
provide or when a client omits its capability declarations.

`integrations/mt5/live_adapter.py` accepts an injected terminal API and exact
profile routes. `integrations/mt5/native_api.py` lazily loads the vendor package
only for an explicit connection and checks the configured account and server.
The current MT5 contract declares no reduce-only, protective-order, client-order
lookup, reconciliation, or execution-finality capability. Its synchronous
wrapper cannot interrupt a blocked vendor call; transport timeouts must be
enforced by the injected client. None of these native connections was opened
for this implementation; provider tests use synthetic clients and transports.

## Rithmic historical bars

`RithmicM1HistorySource` reads a local, checksum-bound Last M1 CSV archive. It
maps each provider bar-end marker to the bar's open timestamp and close
availability time. The archive has no receive timestamp or source sequence, so
the adapter preserves both as unavailable and does not certify interval
completeness. It does not connect to a live stream or expose order operations.
The focused contract tests are in
`tests/unit/integrations/rithmic/test_historical.py`.

## Adapter responsibilities

An adapter translates credentials/session state, quote and bar timestamps,
symbol metadata, order requests, broker responses, position snapshots, and
execution events. Normalize units and timezone at the boundary; keep vendor
types out of domain contracts. A returned order acknowledgement is not
necessarily a fill, and a local position snapshot can lag the broker.

## Extension and verification

Implement the shared broker/data interfaces and make connection lifecycle,
retry rules, idempotency, and unsupported order features explicit. Use a fake
or sandbox for deterministic tests of rejections, timeouts, partial fills,
reconnect, and duplicate submissions. Focused tests are under
`tests/unit/live/`; deployment checks are separate from unit-test evidence.

## Purpose

Integrations adapt external broker and data-service APIs to the repository’s broker-neutral domain contracts.

## Public API

Use the adapter interfaces and integration-specific entry points documented by each integration package.

## Invariants

Keep external calls at adapter boundaries, validate returned data and order state, and keep credentials outside source and configuration files.

## Module size exceptions

| Module | Reason |
| --- | --- |
| `cqg_webapi/native_client.py` | CQG WebAPI protobuf session startup, subscription state machine, correlated request/reject routing, and fail-closed fill normalization share one protocol boundary. |
| `databento/historical.py` | Request bounds, pagination, cursor recovery, and event assembly share one historical retrieval lifecycle; extraction needs replay tests for stable bounds and duplicate-free resume. |
