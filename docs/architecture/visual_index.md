# Diagrams and figures

Every diagram and published figure on this site, generated from the pages and the figure registry by `tools/documentation/diagram_atlas.py`. Generated diagrams are rendered from the code by [generated views](../reference/generated_views.md); the rest are authored Mermaid or published SVG schematics.

There are 56 Mermaid diagrams (15 classDiagram, 28 flowchart, 1 mindmap, 10 sequenceDiagram, 2 stateDiagram-v2) and 13 registered figures.

## Diagrams

| Diagram | Type | Source |
|---|---|---|
| [Building blocks](building_blocks.md) | `flowchart` | authored |
| [System context](context.md) | `flowchart` | authored |
| [Data flow and runtime composition](data_flow.md) | `flowchart` | authored |
| [Data flow and runtime composition](data_flow.md) | `flowchart` | authored |
| [Package dependency model](dependency_model.md) | `flowchart` | authored |
| [Deployment view](deployment.md) | `flowchart` | authored |
| [Domain model](domain_model.md) | `classDiagram` | authored |
| [Model and policy architecture](model_and_policy_architecture.md) | `flowchart` | authored |
| [Model and policy architecture](model_and_policy_architecture.md) | `flowchart` | authored |
| [Data and feature preparation](runtime/data_and_features.md) | `sequenceDiagram` | authored |
| [Environment step](runtime/environment_step.md) | `sequenceDiagram` | authored |
| [Evaluation runtime](runtime/evaluation.md) | `sequenceDiagram` | authored |
| [Evaluation runtime](runtime/evaluation.md) | `flowchart` | authored |
| [Experiment run](runtime/experiment_run.md) | `sequenceDiagram` | authored |
| [Live and paper execution](runtime/live_execution.md) | `sequenceDiagram` | authored |
| [Training runtime](runtime/training.md) | `sequenceDiagram` | authored |
| [Observations and actions](../concepts/observations_and_actions.md) | `flowchart` | authored |
| [Trade lifecycle: from policy output to account state](../concepts/trade_lifecycle.md) | `flowchart` | authored |
| [PO3 and fair-value-gap entry behavior](../decisions/po3_ifvg_decisions.md) | `stateDiagram-v2` | authored |
| [Quantitative RL Trading System](../index.md) | `flowchart` | authored |
| [Generated views](../reference/generated_views.md) | `flowchart` | generated |
| [Generated views](../reference/generated_views.md) | `mindmap` | generated |
| [Generated views](../reference/generated_views.md) | `classDiagram` | generated |
| [Artifacts module](../reference/packages/artifacts.md) | `flowchart` | authored |
| [Artifacts module](../reference/packages/artifacts.md) | `classDiagram` | authored |
| [Compute module](../reference/packages/compute.md) | `flowchart` | authored |
| [Compute module](../reference/packages/compute.md) | `classDiagram` | authored |
| [Configuration module](../reference/packages/configuration.md) | `flowchart` | authored |
| [Decisioning module](../reference/packages/decisioning.md) | `flowchart` | authored |
| [Decisioning module](../reference/packages/decisioning.md) | `classDiagram` | authored |
| [Evaluation module](../reference/packages/evaluation.md) | `flowchart` | authored |
| [Evaluation module](../reference/packages/evaluation.md) | `classDiagram` | authored |
| [Experiments module](../reference/packages/experiments.md) | `flowchart` | authored |
| [Experiments module](../reference/packages/experiments.md) | `classDiagram` | authored |
| [Features module](../reference/packages/features.md) | `flowchart` | authored |
| [Features module](../reference/packages/features.md) | `classDiagram` | authored |
| [Integrations module](../reference/packages/integrations.md) | `flowchart` | authored |
| [Integrations module](../reference/packages/integrations.md) | `classDiagram` | authored |
| [Learning module](../reference/packages/learning.md) | `flowchart` | authored |
| [Learning module](../reference/packages/learning.md) | `classDiagram` | authored |
| [Live runtime module](../reference/packages/live.md) | `sequenceDiagram` | authored |
| [Live runtime module](../reference/packages/live.md) | `classDiagram` | authored |
| [Market data module](../reference/packages/market_data.md) | `flowchart` | authored |
| [Market data module](../reference/packages/market_data.md) | `classDiagram` | authored |
| [Models module](../reference/packages/models.md) | `flowchart` | authored |
| [Models module](../reference/packages/models.md) | `classDiagram` | authored |
| [Simulation and environment module](../reference/packages/simulation.md) | `sequenceDiagram` | authored |
| [Simulation and environment module](../reference/packages/simulation.md) | `classDiagram` | authored |
| [Trading module](../reference/packages/trading.md) | `stateDiagram-v2` | authored |
| [Trading module](../reference/packages/trading.md) | `classDiagram` | authored |
| [Training module](../reference/packages/training.md) | `flowchart` | authored |
| [Feature causality and normalization](../subjects/data-and-features/feature-causality-and-normalization.md) | `sequenceDiagram` | authored |
| [Trade setups](../subjects/market-structure-and-setups/trade-setups.md) | `flowchart` | authored |
| [Account state, risk, and prop constraints](../subjects/trading-risk-and-execution/account-state-risk-prop-constraints.md) | `flowchart` | authored |
| [Execution, fills, and costs](../subjects/trading-risk-and-execution/execution-fills-costs.md) | `sequenceDiagram` | authored |
| [Project tour](../tutorials/project_tour.md) | `flowchart` | authored |

## Figures

### architecture-overview

![Intended package layering, from configuration and market data through features, simulation, learning, training, and evaluation to artifacts, with live trading connected through the MetaTrader 5 integration.](../_static/figures/architecture-overview.svg)

Intended package layering, from configuration and market data through features, simulation, learning, training, and evaluation to artifacts, with live trading connected through the MetaTrader 5 integration. Shown on [index.md](../index.md).

### artifact-reverification

![A failed attempt is re-admitted under the current artifact validator. The original attempt record is left unchanged, and the result is written to a separate reverification record; the exit status reports admitted or refused.](../_static/figures/artifact-reverification.svg)

A failed attempt is re-admitted under the current artifact validator. The original attempt record is left unchanged, and the result is written to a separate reverification record; the exit status reports admitted or refused. Shown on [evaluation.md](runtime/evaluation.md).

### environment-step-sequence

Policy action, market advancement, intent validation, fill, accounting, reward, and next transition sequence. Shown on [environment_step.md](runtime/environment_step.md).

### evaluation-transition-record

Each evaluation transition connects an observation, action, environment result, reward, next observation, and run record. Shown on [evaluation.md](runtime/evaluation.md).

### feature-availability-timeline

A higher-timeframe candle contributes its final value only after close; earlier M1-close decisions retain the previous completed value. Shown on [feature-causality-and-normalization.md](../subjects/data-and-features/feature-causality-and-normalization.md).

### higher-timeframe-alignment

![A higher-timeframe bar is visible only after it closes: a decision at 10:30 uses the 09:00 H1 bar, which is available from 10:00, and not the 10:00 bar, which is available from 11:00.](../_static/figures/higher-timeframe-alignment.svg)

A higher-timeframe bar is visible only after it closes: a decision at 10:30 uses the 09:00 H1 bar, which is available from 10:00, and not the 10:00 bar, which is available from 11:00. Shown on [feature-causality-and-normalization.md](../subjects/data-and-features/feature-causality-and-normalization.md).

### model-observation-path

Observation values and validity masks enter the registered encoder; action eligibility masks constrain the policy distribution before action decoding. Shown on [model_and_policy_architecture.md](model_and_policy_architecture.md).

### observation-action-flow

Market and account state form the observation; the policy proposes an action that is decoded and either rejected with a reason or executed through the risk and fill path. Shown on [observations_and_actions.md](../concepts/observations_and_actions.md).

### observation-to-order

![Market data and account state form the observation; the policy's decoded action becomes a proposed intent. The account changes only when the environment accepts the intent, and a rejected intent records its reason.](../_static/figures/observation-to-order.svg)

Market data and account state form the observation; the policy's decoded action becomes a proposed intent. The account changes only when the environment accepts the intent, and a rejected intent records its reason. Shown on [observations_and_actions.md](../concepts/observations_and_actions.md).

### system-pipeline

Resolved inputs feed causal features and a simulation loop; the trained policy is replayed for evaluation and its evidence is recorded. Shown on [index.md](../index.md).

### trade-geometry

![A price ladder for a long position: stop below entry defines planned risk per unit, and target above entry defines planned reward per unit.](../_static/figures/trade-geometry.svg)

A price ladder for a long position: stop below entry defines planned risk per unit, and target above entry defines planned reward per unit. Shown on [account-state-risk-prop-constraints.md](../subjects/trading-risk-and-execution/account-state-risk-prop-constraints.md).

### trade-lifecycle

An accepted fill opens a position; each later bar checks protection, updates partial exposure, or closes and reconciles the position. Shown on [trade_lifecycle.md](../concepts/trade_lifecycle.md).

### trade-lifecycle-summary

![A policy action is decoded and checked for eligibility and risk; a rejected action leaves the position unchanged. An accepted action opens a position, which is protected until a stop or target is reached and is then reduced or closed.](../_static/figures/trade-lifecycle.svg)

A policy action is decoded and checked for eligibility and risk; a rejected action leaves the position unchanged. An accepted action opens a position, which is protected until a stop or target is reached and is then reduced or closed. Shown on [trade_lifecycle.md](../concepts/trade_lifecycle.md).
