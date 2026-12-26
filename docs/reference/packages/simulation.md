# Simulation and environment module

## Purpose

Simulation advances the account through historical market events. It provides
the interactive environment used for reinforcement learning and a separate
event-driven replay path for backtesting. Both must describe execution and
risk clearly, but they serve different workflows.

## Inputs and outputs

| Receives | Produces |
|---|---|
| Policy action, current market state, account state, and execution/risk settings | Fills and account updates, then the next observation, reward, termination flags, and diagnostics |

## Reinforcement-learning step

```mermaid
sequenceDiagram
    participant Policy
    participant Environment
    participant Market as Market data and ticks
    participant Account
    Policy->>Environment: observation and action
    Environment->>Environment: validate and decode intent
    Environment->>Market: request executable quote/fill
    Market-->>Environment: available quote or no usable tick
    Environment->>Account: apply fill, costs, stops, targets, and risk
    Account-->>Environment: updated equity and position state
    Environment-->>Policy: next observation, reward, end flags, diagnostics
```

The environment’s transition includes the account update and any configured
costs. The reward is a training signal calculated from that transition; it is
not a substitute for realized equity or trade results. Current environment and
backtest code use `AccountState` plus `FTMOGuardrails`; the separate
`RiskState`/`RiskPolicy` v1 protocol is not yet wired into either runtime. Do not
interpret its unit-test coverage as evidence of simulator, backtest, or live
parity. Hard account limits remain enforced by the existing environment/account
guardrail.

Futures closes require an identified, contiguous `FuturesDepthBook` plus an
exact order-arrival timestamp at the environment close adapter. The adapter
sweeps finite bid depth for a long exit and ask depth for a short exit, passes
the exact levels to broker accounting, and leaves an IOC remainder open. It
refuses missing, stale, unavailable, or quote-mismatched books. No passive queue
position or provider integration is inferred from this contract.

## Environment and backtest are not interchangeable

The learning environment is designed to generate transitions efficiently for
the learner. The event-driven backtest is designed to replay orders, fills,
position changes, and account rules as a result. A benchmark or smoke run of
the learning environment is not a full backtest result. Differences between
the two paths must be investigated before their results are compared.

## Public API

The [public API reference](../public_api.md) lists each documented
symbol in this package with its signature and source location. The package
defines no console command.

## Configuration

Owns `backtest` and `env` (`env` is shared with decisioning). Shares `execution`
and `quality_execution` with trading. Keys and defaults are in the
[configuration reference](../configuration.md). Ownership follows the
owner column there; a shared section is listed under each owner.

## Invariants

- Session is an eligibility mask; bars are not removed to enforce it
  (`AGENTS.md`).
- A hard floor and a breach latch are never weakened
  (`AGENTS.md`).

## Failure modes

Code in `simulation/` raises `ValueError`, `TickExecutionUnavailable`,
`RuntimeError`, `TypeError`, most common first.

## Tests

Unit tests are in `tests/unit/simulation/`. Run them with:

```bash
python -m pytest tests/unit/simulation -q
```

## Limitations

Historical simulation depends on the granularity and quality of its inputs.
Bar-only execution cannot recover exact within-bar order. Tick-level execution
is still limited by missing quotes, modeled latency, and assumptions about
broker behavior. Environment termination rules affect what the learner
experiences and must be stated when interpreting a result.

## Diagrams

The simulation UML distinguishes the learning environment transition from the
event-driven replay engine, while showing their shared account/execution rules.

```mermaid
classDiagram
    class TradingEnvironment {
      +reset() Observation
      +step(action) SimulationTransition
    }
    class SimulationTransition {
      +observation
      +reward
      +terminated
      +truncated
      +diagnostics
    }
    class BacktestEngine {
      +run(checkpoint, period) EvaluationLedger
    }
    class MarketData
    class AccountState
    class ExecutionModel {
      +fill(order, quote) Fill
    }
    class FTMOGuardrails {
      +breach_reason(AccountState)
      +check_trade_risk(risk, AccountState)
    }
    class RewardCalculator {
      +compute(previous, current) float
    }
    class EvaluationLedger
    TradingEnvironment --> MarketData : observes
    TradingEnvironment --> FTMOGuardrails : checks
    TradingEnvironment --> ExecutionModel : fills through
    TradingEnvironment --> AccountState : updates
    TradingEnvironment --> RewardCalculator : computes
    TradingEnvironment --> SimulationTransition : returns
    BacktestEngine --> MarketData
    BacktestEngine --> FTMOGuardrails
    BacktestEngine --> ExecutionModel
    BacktestEngine --> AccountState
    BacktestEngine --> EvaluationLedger : records
```

## Implementation reference

The `simulation/` module owns environment transitions and backtesting. Trading
contracts define account and order meaning; market data supplies bars and
quotes.
