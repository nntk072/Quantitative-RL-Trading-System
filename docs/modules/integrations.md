# Integrations module

## Purpose

Integrations connect the repository’s broker-neutral data and trading
contracts to external systems. The current MetaTrader integration handles
broker-specific market data, account state, orders, and robot startup.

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

## Public API

The [public API reference](../reference/public_api.md) lists each documented
symbol in this package with its signature and source location. The package
defines no console command.

## Configuration

Shares `live_risk_overrides` with live. Keys and defaults are in the
[configuration reference](../reference/configuration.md). Ownership follows the
owner column there; a shared section is listed under each owner.

## Invariants

- Broker-specific code lives under `integrations/mt5/`; the rest of the system
  stays broker-neutral ([AGENTS.md](../../AGENTS.md)).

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
