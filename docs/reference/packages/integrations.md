# Integrations module

## Purpose

Integrations connect the repository’s broker-neutral data and trading
contracts to external systems. The package includes MetaTrader and IBKR broker
adapters, plus Databento and Rithmic market-data adapters. The Rithmic M1 source
normalizes local historical archives; it does not place orders or provide a
live market-data connection.

## Inputs and outputs

| Receives | Produces |
|---|---|
| Broker-neutral market/trading contracts and external platform responses | Vendor-specific requests, normalized market/account data, and normalized order/fill responses |

## Boundary

```mermaid
flowchart LR
    Runtime[Broker-neutral live runtime] --> Contract[Trading and market-data contracts]
    Contract --> Adapter[Broker-specific adapter]
    Adapter --> External[Broker or platform API]
    External --> Adapter
    Adapter --> Contract
```

The adapter translates concepts such as a requested position, stop, target,
price quote, or fill into the vendor’s API. Broker-specific behavior should not
leak into feature construction or the historical learning environment.

## Rithmic historical M1

`RithmicM1HistorySource` reads Last M1 CSV files only after verifying their
SHA-256 manifest and request audit. It maps the provider's bar-end timestamp to
`event_time = bar_end - 1 minute` and `available_at = bar_end`. The files do not
contain receive timestamps or provider sequence values. The adapter leaves
those fields unset and does not infer sequence continuity or certify session
coverage. It accepts explicit zero-row `expected_empty` audit windows only when
the audit reports zero fetched and saved rows; those windows remain unknown for
market-session completeness. It exposes no order operations. Focused tests are
in `tests/unit/integrations/rithmic/test_historical.py`.

## Broker adapter status

`integrations/provider_factories.py` registers exact IBKR, Rithmic, Tradovate,
CQG WebAPI, and generic MT5-terminal factories with the broker registry. The
factories bind an enabled profile to its configured account and instruments;
they do not provide fallback routing. Async clients use a running provider loop
owned by the caller.

Native bindings are intentionally capability-limited. IBKR loads optional
`ib_async`, checks the connected account and exact contracts, and exposes
normalized quotes and order callbacks, but not complete reconciliation or
execution finality. Rithmic loads optional `async_rithmic`, checks account and
route identity, and normalizes exchange fill callbacks only when exact price
tick mappings are configured for every route. It rejects non-integral prices
and non-integral contract quantities; quote callbacks, order-status callbacks,
reconciliation, and execution finality remain disabled. Tradovate implements
authentication, market/limit order requests, and bounded property-event
decoding over an injected HTTP/WebSocket transport; quotes and complete
reconciliation are disabled. CQG implements
generated-protobuf WSS login, exact subscriptions, and supported order
requests; its generated SDK module is external, and quote, account/position
snapshot, complete-reconciliation, and execution-finality capabilities are
disabled. MT5 lazily loads its terminal package only on explicit connection and
checks the configured account and server; it does not provide protective,
reduce-only, client-order lookup, complete-reconciliation, or execution-finality
support. Provider capability declarations cannot exceed the connected client's
declared support.

The provider registration and fake-transport tests do not establish provider
conformance, API or market-data entitlement, or certification for an exact
external account. No real or paper account was connected for these checks.

## Public API

The [public API reference](../public_api.md) lists each documented
symbol in this package with its signature and source location. The package
defines no console command.

## Configuration

Shares `live_risk_overrides` with live. Keys and defaults are in the
[configuration reference](../configuration.md). Ownership follows the
owner column there; a shared section is listed under each owner.

## Invariants

- Vendor objects and session behavior stay under the owning
  `integrations/<vendor>/` package; shared contracts stay broker-neutral
  (`AGENTS.md`).

## Failure modes

Code in `integrations/` raises `ValueError`, `NotImplementedError`,
`RuntimeError`, `AttributeError`, most common first.

## Tests

Unit tests are in `tests/unit/integrations/`. Run them with:

```bash
python -m pytest tests/unit/integrations -q
```

## Limitations

An adapter may depend on a vendor library, terminal, account setting, and
network connection. A passing mock-based integration test cannot prove that a
real account will accept or fill an order as expected.

## Diagrams

This UML defines the adapter boundary. Vendor-specific objects are translated
into broker-neutral contracts before they reach the live strategy.

```mermaid
classDiagram
    class MarketDataSource {
      +bars()
      +quotes()
    }
    class TradingData
    class MT5Data
    class LiveStrategy {
      +signal() LiveSignal
    }
    class TradingStrategy
    class Trader {
      +submit(intent)
      +manage(position)
    }
    class MT5Trader
    class RiskManager
    class Signal
    class BrokerNeutralIntent
    MT5Data ..|> MarketDataSource
    MT5Data --> TradingData : normalizes to
    TradingStrategy ..|> LiveStrategy
    TradingStrategy --> Signal : maps output
    Signal --> BrokerNeutralIntent : decoded as
    BrokerNeutralIntent --> RiskManager : checked by
    RiskManager --> Trader : permits request
    MT5Trader ..|> Trader
```

## Implementation reference

The `integrations/` package contains external-system adapters. The current
broker-specific boundary is under `integrations/mt5/`.
