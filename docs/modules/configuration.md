# Configuration module

## Purpose

Configuration selects the data, features, account rules, model, training
procedure, and evaluation behavior for a run. The same setting must not be
silently interpreted differently by training and evaluation.

## Inputs and outputs

| Receives | Produces |
|---|---|
| Defaults, selected variant, run options, and explicit overrides | Validated effective settings consumed by the rest of a run |

## How settings are organized

- `config/base/default.yaml` supplies common defaults.
- `config/experiments.yaml` describes the selectable experiment matrix.
- `config/variants/` contains named model or strategy settings.
- `config/variant_catalog.yaml` groups arms by comparison question and research
  domain.
- A run specification selects one comparison family and supplies its run ID,
  seeds, budget, data split, and evaluation role. Results are grouped by that
  run ID and exported as one row per arm and seed.

The resolved configuration is the effective input after defaults, experiment
selection, and explicit overrides have been combined. Reports should describe
the effective behavior in normal language; the YAML remains the editable
configuration source.

## Configuration flow

```mermaid
flowchart LR
    Defaults[Shared defaults] --> Resolve[Resolve selected variant and overrides]
    Matrix[Experiment selection] --> Resolve
    Variant[Variant settings] --> Resolve
    Run[Run-specific choices] --> Resolve
    Resolve --> Validate[Validate settings and dependencies]
    Validate --> Consumers[Data, features, model, training, evaluation]
```

## Design rules

- A feature or behavior should have one declared setting with one documented
  default.
- Missing optional settings use the documented default. Invalid explicit
  settings should fail early with a useful message.
- Training and evaluation must resolve the same action, reward, risk, and
  execution semantics unless a comparison intentionally changes one of them.
- A research comparison changes one declared factor at a time where possible.
- A named configuration is not proof that a run used it; reports must state
  the resolved behavior, and machine records retain the exact inputs.

## Public API

The [public API reference](../reference/public_api.md) lists each documented
symbol in this package with its signature and source location. The package
defines no console command.

## Configuration

Owns no section of `default.yaml`. It loads and merges settings in
`configuration/configuration_loader.py` and validates them with the schema in
`configuration/schema.py`. Keys and defaults are in the [configuration
reference](../reference/configuration.md). Ownership follows the owner column
there; a shared section is listed under each owner.

## Invariants

- `config/base/default.yaml` is the single source of defaults; a setting is read
  only after its YAML key exists ([AGENTS.md](../../AGENTS.md)).

## Failure modes

Code in `configuration/` raises `ValueError`, `ConfigSchemaError`,
`FileNotFoundError`, most common first.

## Tests

Unit tests are in `tests/unit/configuration/`. Run them with:

```bash
python -m pytest tests/unit/configuration -q
```

## Limitations

Configuration cannot establish that a data feed, fill model, or strategy is
realistic. It describes what the software is asked to do; data checks and
evaluation determine what actually happened.

## Implementation reference

The configuration package loads, merges, resolves, and validates settings.
The user-facing configuration reference is [Configuration](../config.md).
