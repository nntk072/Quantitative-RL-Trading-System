# Training module

## Purpose

Training assembles a declared configuration, prepared market inputs, features,
simulation environments, and a learning algorithm into a recoverable run.

## Inputs and outputs

| Receives | Produces |
|---|---|
| Validated run settings, prepared data/features, simulation environments, and compute resources | Checkpoints, training diagnostics, a run record, and a candidate for evaluation |

## Run lifecycle

```mermaid
flowchart TD
    Config[Select and validate settings] --> Data[Prepare or verify reusable data/features]
    Data --> Envs[Build independent training environments]
    Envs --> Learn[Collect experience and update policy]
    Learn --> Monitor[Record learning, account, and resource diagnostics]
    Monitor --> Save[Checkpoint and run record]
    Save --> More{Training budget remains?}
    More -->|yes| Learn
    More -->|no| Ready[Candidate for evaluation]
```

Training data and reusable feature caches should be prepared before a long run
when the configuration permits. Workers must share read-only prepared inputs
without creating unnecessary per-variant copies. Each environment still needs
independent account state and a correctly isolated random stream.

## What a training result should include

- The model’s training reward and optimization diagnostics.
- Account equity and risk behavior observed during training.
- Trade count, entry and exit behavior, and action/idea diversity.
- Training budget reached, checkpoint recovery status, and any termination
  reason.
- An explicit statement separating a training smoke, bounded benchmark, and
  completed training run.

## Public API

The [public API reference](../reference/public_api.md) lists each documented
symbol in this package with its signature and source location. Console command:
`qrl-train` (`training.cli:main`).

## Configuration

Owns `training`. Shares `quality_diagnostics` with evaluation. Keys and defaults
are in the [configuration reference](../reference/configuration.md). Ownership
follows the owner column there; a shared section is listed under each owner.

## Invariants

- Normalization and fitted state use training rows only
  ([AGENTS.md](../../AGENTS.md)).
- Training does not choose checkpoints or thresholds on the locked report period
  ([validation protocol](../research/validation_protocol.md)).

## Failure modes

Code in `training/` raises `ValueError`, `SystemExit`, `VariantError`,
`RuntimeError`, most common first.

## Tests

Unit tests are in `tests/unit/training/`. Run them with:

```bash
python -m pytest tests/unit/training -q
```

## Limitations

Training behavior is not a final performance estimate. In-sample performance
can change across time, and a saved checkpoint can still fail a full-period or
out-of-sample evaluation. Faster training is valuable only when it preserves
the intended learning and execution semantics.

## Implementation reference

The `training/` module composes the run. `experiments/` selects comparisons;
`compute/` supplies device and worker resources.
