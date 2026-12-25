# Training · `simulation.environment.trading_environment_factory`

This page contains 1 public callable records owned by `simulation.environment.trading_environment_factory`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `make_env`

**Kind:** function · **Status:** stable · **Owner:** `simulation.environment.trading_environment_factory`

**Purpose:** Construct a configured trading environment and its feature/observation adapters.

**Exact API:** {py:obj}`simulation.environment.trading_environment_factory.make_env` · **Source:** [simulation/environment/trading_environment_factory.py:667](../../../../simulation/environment/trading_environment_factory.py#L667)

**Inputs and outputs:**

- **Args:**

  ```text
  bars: Market bars used by the simulation.
  features: Causal feature frame aligned with bars.
  cfg: Resolved run configuration.
  algo: Learning algorithm name used to select policy settings.
  reward: Reward implementation to construct.
  episodic: Whether episode boundaries reset account state.
  use_vae: Enable the configured VAE observation path.
  vae: Optional fitted VAE used by that path.
  pre_ny_by_date: Optional per-session pre-market context.
  obs_features_mmap: Optional memory-mapped observation feature file.
  tickbook: Optional tick-level execution data.
  arch: Optional encoder architecture identifier.
  futures_admission_provider: Optional per-entry source of exact order, account policy and
      verified futures identities. Required for futures admission.
  futures_execution_profile: Exact instrument, mapping, account and simulator fill profile.
      Required to construct a futures environment.
  ```

- **Returns:**

  ```text
  Configured Gymnasium trading environment.
  ```

**Observed usage:**

1. [test fixture: `test_environment_factories_reject_futures_before_using_legacy_cost_defaults`](../../../../tests/unit/simulation/test_environment/test_futures_execution_admission.py#L45)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_environment_factories_reject_futures_before_using_legacy_cost_defaults() -> None:
    config = _futures_config()

    with pytest.raises(ValueError, match=_PROFILE_REQUIRED):
        build_eval_common(config)

    with pytest.raises(ValueError, match=_PROFILE_REQUIRED):
        make_env(pd.DataFrame(), pd.DataFrame(), config, algo="ppo", reward="dsr")
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/training/index`
