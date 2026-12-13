# Concepts

Concept pages explain the domain and research ideas independently of a
particular source file. Where a topic has a subject guide, that guide is the
one explanation for it and is linked below; the concept pages here hold the
primitives and cross-cutting ideas that no single guide owns. Use references for
exact serialized fields and module guides for package responsibilities.

## Foundations and implementation concepts

- [Partial observability](../subjects/learning/mdp-and-pomdp.md): what a policy can and
  cannot infer from its finite, masked input.
- [Sequence models](../subjects/learning/neural-encoders-and-multitimeframe.md): TCN, GRU, Transformer, and
  multi-timeframe encoder trade-offs in this implementation.
- [PPO rollout geometry](../subjects/learning/ppo-and-rollout-geometry.md): how environment count,
  rollout length, minibatches, and updates interact.
- [SAC](../subjects/learning/sac.md): replay-based learning and supported action-space constraints.
- [Constrained RL](../subjects/learning/constrained-rl.md): optional primal-dual cost learning and
  its separation from hard account guardrails.
- [Market time and validation](data_time_and_validation.md): bar clocks,
  completed-timeframe alignment, purged folds, and cache identity.
- [Trade lifecycle](trade_lifecycle.md): action eligibility through fill,
  management, close, and account reconciliation.
- [Evaluation statistics](../subjects/evaluation-and-research/multiple-testing-cost-stress.md): metric interpretation,
  inference, selection risk, and cost stress.
- [Mathematical notation](math_notation.md): symbols and units used across
  concept and result pages.
- [Simulation/live parity](../subjects/platform-and-operations/live-paper-metatrader.md): shared contracts and
  differences that still require explicit validation.

## Trading and policy concepts

- [Trade setups](../subjects/market-structure-and-setups/trade-setups.md): entry idea, setup timeframe, direction,
  eligibility, and structural ownership.
- [Observations and actions](observations_and_actions.md): what a policy sees
  and how its output becomes a trading intent.
- [Market structure](market_structure.md): causal swings, imbalances, session
  context, and invalidation.
- [Liquidity sweeps](liquidity_sweeps.md): confirmed-level take, bounded
  overshoot, reclaim, and active event state.
- [FVG and IFVG](fvg_ifvg.md): three-bar imbalance geometry, inversion, and
  confirmation timing.
- [PO3 phase state](po3.md): sweep-triggered manipulation/distribution state.
- [SMT divergence](smt.md): paired confirmed swings across instruments.
- [Order blocks](order_blocks.md): displacement-based zone lifecycle and
  validity limits.
- [Execution and costs](../subjects/trading-risk-and-execution/execution-fills-costs.md): quote selection, fills,
  spread, slippage, and accounting boundaries.
- [Risk and account limits](../subjects/trading-risk-and-execution/account-state-risk-prop-constraints.md): position sizing,
  daily and account limits, and hard guardrails.
- [Rewards](../subjects/trading-risk-and-execution/reward-and-attribution.md): how optimization signals relate to account outcomes.
- [Experiment design](../subjects/evaluation-and-research/experiment-design-controls-ablations.md): matched comparisons and evidence
  roles.
- [Reproducibility](reproducibility.md): run identity and result recovery.

Exact contract details are in [reference](../reference/README.md).

```{toctree}
:maxdepth: 1
:caption: Concept guides

configuration_resolution
data_time_and_validation
trade_lifecycle
observations_and_actions
market_structure
liquidity_sweeps
fvg_ifvg
po3
smt
order_blocks
math_notation
reproducibility
```
