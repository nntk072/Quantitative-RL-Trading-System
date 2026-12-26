# Configuration

Configuration files are the human-authored inputs to runtime behavior. The
`configuration` package loads and validates them; domain packages define what
their keys mean. The resolved configuration recorded with a run is the
execution truth. A default file or catalog entry alone does not prove the
settings used by a checkpoint.

## Configuration sources

| Source | Purpose |
|---|---|
| `config/base/default.yaml` | Default sections for data, sessions, account, execution costs, risk, features, environment, learning algorithms, compute, and output. |
| `config/features/` | Feature-specific overlays. |
| `config/variants/` | Per-variant settings, including risk configuration. |
| `config/experiments.yaml` | Selectable variant matrix and comparison definitions. |
| `config/variant_catalog.yaml` | Classification metadata used to generate the reader-facing model catalog; it is not a runtime settings source. |
| `config/research/` | Registered study contracts and research inputs. |
| `config/experiment_runs/` | The compatibility variant list; new comparisons select a named family from `config/variant_catalog.yaml`. |

One run specification groups a comparison family, its seed set, budget, data
split, and evaluation role. The controller expands every family arm and seed
under one run identity, and the result export writes one row per arm and seed.
Do not create a separate launcher or report for each variant.

The configuration schema rejects unknown or structurally incompatible
settings. Add a new key to its owning configuration section and consumer,
validate it, and add tests for defaults and overrides.

## Important setting groups

| Group | Typical settings |
|---|---|
| `data` | Source files, tick inputs, timezone, split dates, and cache locations. |
| `session` | Decision-window timezone and session boundaries. |
| `account`, `ftmo`, `risk` | Initial capital, hard account limits, sizing mode, and risk values. |
| `costs`, `execution` | Spread, quote source, tick execution, fill behavior, and latency. |
| `features` | Timeframes and optional technical/structure/context features. |
| `env` | Observation/action schema, windows, worker layout, reward, and environment behavior. |
| `encoder`, `agent`, `ppo`, `sac` | Model architecture, algorithm, and learning settings. |
| `quality_execution`, `quality_diagnostics` | Resource scaling and learning-quality diagnostics. |
| `training`, `evaluation`, `output` | Run budget, replay/report behavior, and artifact locations. |
| `live_risk_overrides` | Broker adapter risk settings, which require explicit parity review against simulation settings. |

Use the exact effective configuration saved beside the run when reporting
settings. Defaults may be overridden by a variant, experiment resolver, or
command-line option.

## Observation and action configuration

The base currently selects the discrete action interface and account-state-v1
observation schema unless a resolved variant changes those settings. Other
runs may enable continuous strategy overlays, setup-conditioned actions,
multiple-target coordinates, regime context, or multi-timeframe sequence
branches. Their exact dimensions and meanings are documented in
[observation schemas](../reference/observation_schemas.md) and
[action schemas](../reference/action_schemas.md).

A schema change can invalidate checkpoint compatibility even when tensor
width remains unchanged. Preserve schema metadata in run artifacts.

### Trade-pattern filter

`ftmo.max_room_risk_frac` (default `0.0`, off) caps one trade's risk at this
share of the room left to the nearest hard limit (daily or maximum loss). Risk
shrinks as the account approaches a floor, so stop losses alone cannot breach
it; a gap far beyond the stop still can.

`env.trade_pattern_filter` (default `false`) limits entries to trades that
match at least one entry in `env.allowed_trade_patterns`. Each entry is a
mapping over `setup`, `timeframe`, `direction` (`long`/`short`), `session`
(`first` before 10:30, `middle` to 13:00, `last` from 13:00, America/Chicago),
`h1_trend` (`with`/`against` the trade direction), and `stop_atr` (`[lo, hi)`
stop distance in M15 ATR units, `null` hi means unbounded). A missing key
matches any value. The filter needs `trade_setup_actions: true`, applies after
the stop is chosen, and rejects with `pattern_not_allowed` (counter
`rejected_pattern`). Implementation: `trading/orders/patterns.py`. The
shipped pattern list was picked on 2025 data; use it with
`risk.min_sl_cost_mult: 6`.

## Risk and execution configuration

Risk settings may be expressed as fixed dollar values, equity-relative values,
or a configured dollar band depending on the selected policy and variant.
Execution settings separately define costs and fill sources. Read the
resolved variant file and saved run configuration to determine the units and
effective thresholds. Do not infer them from a key name or a shared default.

`risk.min_sl_cost_mult` (default `0.0`, off) sets a minimum structural stop
distance of that many round-trip costs, where a round-trip cost is the run's
spread plus twice `costs.slippage_points`. The floor is the larger of this and
`risk.min_sl_points`. Stops closer than the floor are filtered, so a farther
structural stop is used or no trade is taken.

Hard account guardrails are enforced by the account/environment path. Learned
risk penalties are an optimization signal and are not a replacement for the
hard checks. Live risk overrides are a separate adapter surface; parity is
not automatic.

## Feature and cache configuration

Feature overlays select which technical, session, structure, and entry-context
families are built. Timeframe lists and completion/alignment rules determine
what is available to a decision. Feature cache identity includes relevant
source data and resolved feature settings; a manual cache-version change by
itself is not sufficient to prove cache compatibility.

Build reusable caches before training where the workflow supports it. Record
the cache identity and input hashes with the run. See
[market data](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/main/market_data/README.md), [features](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/main/features/README.md), and
[reproducibility](reproducibility.md).

The implementation versions are useful invalidation inputs, but cache
compatibility also depends on source and resolved configuration hashes:

| Cache identity | Definition | Current version |
|---|---|---|
| `BAR_CACHE_VERSION` | `market_data/loading/market_data_ingestion.py` | `v5-exchange-session-clock` |
| `FEATURE_CACHE_VERSION` | `features/pipeline/feature_cache_identity.py` | `v58-causal-source-print-availability` |
| `TICK_CACHE_VERSION` | `market_data/loading/ticks.py` | `v8-source-clock-quotes` |

## Inspect a resolved run

1. Identify the configured variant and comparison definition.
2. Resolve the configuration using the repository's loader/experiment entry
   point.
3. Inspect the saved effective config and run manifest, including split,
   costs, risk, model, schemas, reward, seed, and training budget.
4. Confirm that the checkpoint metadata matches the observation and action
   schemas used during evaluation.

Installed commands are listed in the [CLI reference](../reference/cli.md). The
[generated model catalog](../reference/model_variants.md) groups configured comparisons but
does not contain authoritative runtime settings.

For an exact, generated list of dotted keys, defaults, inferred YAML types, and
owning domains, see the [configuration reference](../reference/configuration.md).
