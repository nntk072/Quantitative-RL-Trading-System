# Tutorials

Learn the framework in the order a run uses it: inspect bars, build causal
features, decide risk, step the environment, and evaluate outcomes. Each
notebook runs on CPU with bundled, deterministic input and records its outputs.

## Start here

- [Foundations](foundations.md): the problem, observations, algorithms, action
  path, and evidence levels the notebooks assume. Read it first if you are new
  to the problem.
- [End-to-end path](end_to_end_path.md): one joined walkthrough across the
  beginner notebooks.
- [Project tour](project_tour.md): where each package sits in the repository.
- [First reproducible run](first_reproducible_run.md): a bounded command-line
  workflow. Its output demonstrates software wiring, not research performance.

```{toctree}
:maxdepth: 1
:caption: Start here

foundations
end_to_end_path
project_tour
first_reproducible_run
```

## Beginner notebooks

```{toctree}
:maxdepth: 1
:caption: Beginner notebooks

notebooks/01_market_data.ipynb
notebooks/02_causal_features.ipynb
notebooks/03_trading_and_risk.ipynb
notebooks/04_environment.ipynb
notebooks/05_evaluation.ipynb
notebooks/06_walk_forward_validation.ipynb
notebooks/07_action_schema_contract.ipynb
```

## Advanced notebooks

```{toctree}
:maxdepth: 1
:caption: Advanced notebooks

notebooks/advanced/multi_timeframe_features.ipynb
notebooks/advanced/trade_setup_policy.ipynb
notebooks/advanced/tick_execution.ipynb
notebooks/advanced/custom_encoder.ipynb
notebooks/advanced/experiment_comparison.ipynb
notebooks/advanced/ppo_rollout_geometry.ipynb
notebooks/advanced/sac_continuous_policy.ipynb
notebooks/advanced/constrained_reward_signals.ipynb
```
