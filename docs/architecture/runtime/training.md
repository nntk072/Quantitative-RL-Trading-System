# Training runtime

Training resolves configuration and input identity, builds environment
workers, then alternates policy rollout collection with learner updates. It
records optimization diagnostics, account behavior, checkpoint state, and run
provenance. See the [training module guide](../../reference/packages/training.md) and
[local package guide](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/main/training/README.md).

```mermaid
sequenceDiagram
    participant C as Configuration resolver
    participant T as Training workflow
    participant D as Data/features
    participant E as Environment workers
    participant L as Learner
    participant A as Artifact store
    C->>T: resolved run settings
    T->>D: verify prepared inputs/cache
    D-->>T: aligned feature inputs
    T->>E: construct independent environments
    loop until declared budget or stop condition
        L->>E: policy for rollout
        E-->>L: transitions and diagnostics
        L->>L: update policy
        L->>A: checkpoint and training record
    end
    T->>A: final run status and provenance
```

Worker concurrency, rollout size, update geometry, and resume behavior are
algorithm- and run-specific. A smoke or throughput probe must be labeled as
such; it is not a full training result.

## Run lifecycle

1. **Resolve.** Load the base configuration and explicit overrides, validate the final tree, and write the resolved configuration. The YAML configuration is the source of truth; avoid hidden Python defaults for user-facing behavior.
2. **Prepare.** Select the declared data split and feature-cache identity. Cache identity includes content inputs, not only a manually incremented version.
3. **Construct.** Build the environment and learner from the resolved config. Record backend, seed, environment shape, and runtime/device metadata.
4. **Train.** Save checkpoints and logs into the run's artifact directory. Do not treat a successful optimizer loop as evidence of generalization.
5. **Finalize.** Write manifests and completion state atomically so a partial run cannot appear complete.
6. **Compare.** Match seeds, data, budgets, and evaluation protocol before attributing a difference to the treatment.

## Practical entry points

Use the [run an experiment guide](../../how-to/run_experiment) for the CLI workflow and the [experiment comparison tutorial](../../tutorials/notebooks/advanced/experiment_comparison.ipynb) to inspect matched run records. The [training module guide](../../reference/packages/training) and [experiment module guide](../../reference/packages/experiments) explain package-specific options.

A short training smoke checks configuration, environment construction, and artifact wiring. It does not establish policy quality. For research decisions, follow [experiment design](../../subjects/evaluation-and-research/experiment-design-controls-ablations), [evaluation methodology](../../research/evaluation_methodology), and the [research validation protocol](../../research/validation_protocol).

The curated [workflow API guide](../../api/domains/workflows) links to generated training, experiment, and artifact references.
