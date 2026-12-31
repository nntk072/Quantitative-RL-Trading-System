# Live runtime module

## Purpose

The live runtime adapts a saved policy and broker-neutral trading intent to
streaming or paper-trading use. It is separate from historical training and
backtesting.

## Inputs and outputs

| Receives | Produces |
|---|---|
| Current market updates, account state, saved policy, and broker-neutral settings | A validated trading intent and the corresponding broker-adapter request/result |

## Live decision flow

```mermaid
sequenceDiagram
    participant Feed as Market feed
    participant Runtime as Live strategy runtime
    participant Model as Saved policy
    participant Broker as Broker adapter
    Feed->>Runtime: New bars and quotes
    Runtime->>Runtime: Build causal observation and account state
    Runtime->>Model: Request action
    Model-->>Runtime: Policy output
    Runtime->>Runtime: Decode and apply risk checks
    Runtime->>Broker: Submit or manage order
    Broker-->>Runtime: Acceptance, rejection, and fill update
```

Paper mode and live mode must be visibly distinguished. Live order submission
requires broker-specific prices, sizing, minimum distances, order state, and
failure handling. A model prediction alone is never an executed trade.

## Provider profiles

`live.contract.provider.BrokerProfile` binds one provider, exact account,
environment, routing realm, instrument map, credential references, and declared
capabilities. `BrokerProviderRegistry` has no implicit fallback and requires
external profile-evidence verification before resolving secrets. The canonical
configuration has no account profile by default. A mocked profile or adapter
test establishes contract behavior only; it does not establish entitlement,
provider conformance, or account certification.

## Public API

The [public API reference](../public_api.md) lists each documented
symbol in this package with its signature and source location. The package
defines no console command.

The reusable `live.contract.orders.OcoChildLifecycle` coordinates acknowledged
target and stop `OrderRecord`s using the actual filled position quantity. A
partial child fill updates the aggregate residual and marks an oversized
working sibling pending cancel. A newer fill after cancel acknowledgement is
still applied through `OrderRecord` without reopening the canceled child, then
the group recalculates the replacement quantity. This state contract does not
submit or cancel broker orders, and it does not model passive queue priority.

## Configuration

Owns `live_risk_overrides`, shared with integrations. Keys and defaults are in
the [configuration reference](../configuration.md). Ownership follows
the owner column there; a shared section is listed under each owner.

## Invariants

- Live risk overrides stay aligned with the configured training and account
  dollar limits (`AGENTS.md`).
- A hard floor or breach latch is never weakened (`AGENTS.md`).
- The pure watchdog evaluator can only allow or block new entry dispatch from injected health evidence. It has no broker or order actions and cannot clear a hard latch; its lack of a production caller and the shared risk gate behavior do not establish exit/reduce-only availability.

## Failure modes

Code in `live/` raises `ValueError`, `FileNotFoundError`, `RuntimeError`, most
common first.

## Tests

Unit tests are in `tests/unit/live/`. Run them with:

```bash
python -m pytest tests/unit/live -q
```

## Limitations

Historical evaluation does not validate network reliability, broker rejections,
partial fills, clock drift, or live slippage. Live risk must be checked against
the broker’s actual contract and account values.

## Diagrams

This UML describes the streaming inference boundary and the handoff from a
saved policy to a broker-neutral signal and adapter request.

```mermaid
classDiagram
    class MarketDataSource {
      +latest_bars()
      +latest_quotes()
    }
    class LiveStrategy {
      +signal() LiveSignal
    }
    class LiveSignal {
      +symbol
      +direction
      +intent
    }
    class RLStrategyAdapter {
      +update_bars()
      +build_observation()
      +signal()
    }
    class SavedPolicy {
      +predict(observation)
    }
    class ObservationSchema
    class ActionSchema
    class RiskGate {
      +validate(intent)
    }
    class Trader {
      +submit(intent)
      +manage(position)
    }
    RLStrategyAdapter ..|> LiveStrategy
    MarketDataSource --> RLStrategyAdapter : updates
    RLStrategyAdapter --> ObservationSchema : builds
    ObservationSchema --> SavedPolicy : input
    SavedPolicy --> ActionSchema : output decoded by
    ActionSchema --> RiskGate : intent checked
    RiskGate --> LiveSignal : approved signal
    LiveSignal --> Trader : submitted through
```

## Implementation reference

The `live/` module owns broker-neutral runtime behavior. Broker-specific
translation belongs to `integrations/`.
