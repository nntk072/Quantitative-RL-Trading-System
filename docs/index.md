# Quantitative RL Trading System

A research framework for studying reinforcement-learning trading policies through causal market features, explicit trading rules, controlled simulation, and traceable evaluation.

```{warning}
Historical simulation is not a broker guarantee. A smoke run is a software check,
not evidence of trading value. See [Limitations](research/limitations.md).
```

```{figure} _static/figures/architecture-overview.svg
:alt: Intended package layering, from configuration and market data through features, simulation, learning, training, and evaluation to artifacts, with live trading connected through the MetaTrader 5 integration.
:width: 100%

The package layering as the architecture intends it. The [generated dependency model](architecture/dependency_model.md) lists the actual imports and is the authoritative view.
```

::::{grid} 1 2 3 3
:gutter: 2

:::{grid-item-card} Learn
:link: tutorials/README
:link-type: doc
Work through the notebooks, from market data to evaluation.
:::

:::{grid-item-card} Understand the design
:link: concepts/README
:link-type: doc
Causality, market structure, execution, and learning explained in turn.
:::

:::{grid-item-card} Read the architecture
:link: architecture/README
:link-type: doc
Packages, runtime views, and dependency rules.
:::

:::{grid-item-card} Look up contracts
:link: reference/README
:link-type: doc
Configuration, schemas, metrics, commands, and stable contracts.
:::

:::{grid-item-card} Browse the API
:link: api/index
:link-type: doc
The generated reference for every public module.
:::

:::{grid-item-card} Do a task
:link: how-to/README
:link-type: doc
Prepare data, build caches, train, evaluate, and troubleshoot.
:::

:::{grid-item-card} Operate
:link: operations/README
:link-type: doc
Command procedures, compute environments, and the Triton workflow.
:::

:::{grid-item-card} Deploy
:link: deployment/README
:link-type: doc
What a release delivers, the environments it runs in, and the paper-to-live gates.
:::

:::{grid-item-card} Check results
:link: research/README
:link-type: doc
Research questions, findings, methods, and validity limits.
:::

:::{grid-item-card} Reproduce results
:link: research/reproduction/README
:link-type: doc
Reproducibility levels, the result registry, and the evidence audit.
:::
::::

## How the system fits together

```mermaid
flowchart LR
    C[Resolved configuration] --> D[Prepared market data]
    D --> F[Causal features]
    F --> S[Simulation environment]
    S -->|observations and rewards| L[Policy training]
    L -->|actions| S
    L -->|saved policy| E[Evaluation replay]
    F --> E
    E --> A[Run artifacts and report]
    A --> R[Research claims and reproduction]
```

## Choose a path

- **I am new:** [Tutorials](tutorials/README) → [Market data notebook](tutorials/notebooks/01_market_data.ipynb) → [Environment notebook](tutorials/notebooks/04_environment.ipynb).
- **I need exact behavior:** [Reference](reference/README) → [API reference](api/index).
- **I want to check a finding:** [Research questions](research/README) → [Result registry](research/reproduction/result_registry) → [Reproduction](research/reproduction/README).
- **I want the research synthesis:** [Evidence report](research/research_evidence_report), with the current evidence limits and reproduction routes.
- **I want to deploy the system:** [Deployment](deployment/README) → [Delivery](deployment/delivery) → [Paper to live](deployment/paper-to-live).
- **I want to operate the system:** [Operations](operations/README) → [Triton workflow](operations/triton).

## Sections

```{toctree}
:maxdepth: 1
:caption: Sections

tutorials/README
how-to/README
concepts/README
architecture/README
subjects/index
decisions/README
reference/README
api/index
research/README
deployment/README
operations/README
security/README
```

```{toctree}
:hidden:

README
```
