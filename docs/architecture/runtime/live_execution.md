# Live and paper execution

The live path adapts broker events to broker-neutral strategy and risk
contracts, obtains a schema-validated decision, and translates an intent to
broker operations. Broker behavior, order rejection, partial fill, and
connection state must be recorded explicitly.

```mermaid
sequenceDiagram
    participant B as Broker/data adapter
    participant S as Live strategy
    participant P as Decision provider
    participant R as Risk manager
    participant X as Broker execution adapter
    B->>S: completed bars/account snapshot
    S->>P: schema-bound observation
    P-->>S: schema-bound decision
    S->>R: proposed intent
    R-->>S: accepted or rejected intent
    S->>X: broker-specific order request
    X-->>B: submit and observe broker result
```

The current live and historical training paths are not automatically
execution-equivalent. Keep paper mode as the default and consult the
[paper-to-live gates](../../deployment/paper-to-live.md) before any live
promotion.

## Runtime boundary

A strategy receives normalized market/account context, asks its policy or decision provider for an intent, and passes that intent through configured risk controls before an adapter submits an order. The adapter is responsible for broker-specific symbol mapping, precision, order states, and error translation. Keep broker details behind `integrations/<broker>` so the policy and simulation paths remain testable without a live account.

Historical simulation and paper trading cannot guarantee live fills, latency, liquidity, reconnect behavior, or broker risk handling. Validate each adapter against its contract and report which behaviors were simulated versus observed. The curated [runtime API guide](../../api/domains/runtime) links to generated live and broker references; the [engineering API guide](../../api/domains/engineering) links to compute references.
