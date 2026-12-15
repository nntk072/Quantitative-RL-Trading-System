# Trading domain

`trading/` contains broker-neutral account, order, position, risk, quote, and
strategy concepts. It describes trading state and decisions without depending
on a specific RL backend or broker API.

| Area | Owns |
|---|---|
| `account/` | Balance, equity, session anchors, and account state. |
| `orders/`, `positions/` | Proposed and open trade state. |
| `execution/`, `quotes/` | Broker-neutral fill and quote contracts. |
| `risk/` | Position and account risk calculations/guardrails. |
| `strategies/` | Strategy interfaces consumed by replay and live runtimes. |

Subsystem guides: [orders](orders/README.md), [execution](execution/README.md),
and [risk](risk/README.md).

The trading domain should not import `simulation/`; simulation implements one
historical execution mechanism using these contracts. Broker-specific
translation belongs in `integrations/`. Changes to sizing, stop, or limit
semantics need unit tests and matched environment/backtest/live adapter review.

## Decision-to-fill boundary

```mermaid
flowchart LR
    Decision[Policy decision] --> Intent[Trading intent]
    Intent --> Risk[Risk and eligibility checks]
    Risk --> Order[Order request]
    Order --> Fill[Execution fill]
    Fill --> Position[Position and account state]
```

Each object has a different status: a policy may request an action, the domain
may resolve it to an intent, risk may reject it, an order may be submitted,
and execution may return a partial or complete fill. Reports must not describe
an action request as an opened trade. Account state tracks realized and
unrealized outcomes under the selected valuation convention.

## Extension and verification

Add broker-neutral value objects and protocols here; translate vendor-specific
units, timestamps, and status codes at adapter boundaries. Keep risk rules
explicit about currency, equity base, and rounding. Focused tests are under
`tests/unit/trading/`; simulation and live integration tests check that
adapters preserve the same domain meaning.

See the [trading guide](../docs/reference/packages/trading.md),
[risk concept](../docs/subjects/trading-risk-and-execution/account-state-risk-prop-constraints.md), and
[execution concept](../docs/subjects/trading-risk-and-execution/execution-fills-costs.md).

## Purpose

Trading modules define strategy concepts, order intent, account state, risk limits, and execution cost semantics.

## Public API

Use the explicit policy, order, position, account, and risk contracts documented by each subpackage.

## Invariants

Preserve hard risk floors and breach latches. Keep order intent separate from fills, and keep configured risk limits aligned with live overrides.
