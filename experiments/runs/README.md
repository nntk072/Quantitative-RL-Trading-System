# Experiment-run lifecycle

`experiments/runs/` owns run identity, status, resume/recovery records, and
handoff between resolved variants, training, evaluation, and summaries. It
coordinates attempts; it does not change the scientific meaning of a variant
or the simulator's execution rules.

Before a run starts, the resolver and manifest should capture selected
variants, seeds, data/cache identity, source revision, budget, and effective
configuration. Recovery validates these fields and checkpoint lineage before
resuming. A new scientific factor or changed resolved setting requires a new
run identity; an infrastructure retry may remain within the same run only
when its fingerprint is unchanged and attempt history is preserved.

Focused tests are under `tests/unit/experiments/`; cross-package worker
lifecycle checks are under training and integration suites. See the
[experiment package guide](../README.md),
[reproducibility](../../docs/concepts/reproducibility.md), and
[run an experiment](../../docs/how-to/run_experiment.md).

## Evidence-gated admission

Use `run_admission.validate_admission_receipt()` when a run must prove that its
registered identity and required preflight gates match before dispatch. The
caller supplies its expected identity and required gate statuses; the shared
module checks the receipt schema and exact matches. Keep study-specific gate
names and identity fields in the study's registered plan; each required gate
must also reference an existing evidence file with its matching SHA-256. Cover
the shared receipt contract in `tests/unit/experiments/test_run_admission.py`.

## Module size exceptions

| `survival_run_dispatcher.py` | Owns multi-phase fit scheduling under a frozen per-arm/per-GPU capacity lock and Slurm drain budget. Existing variant execution does not model dependent fit work units or these allocation rules. Keep only the campaign coordinator here; identities, admission receipts, checkpoints, and durable run-state contracts stay in shared modules for reuse. |

## UML module view

```mermaid
classDiagram
    class OrchestrationModule
    class ExecutionModule
    class StateStoreModule
    class CheckpointsModule
    class ArtifactValidationModule
    class RunAdmissionModule
    class StatusModule
    class ExperimentRunRecord
    OrchestrationModule ..> ExecutionModule : controls lifecycle
    ExecutionModule ..> StateStoreModule : records attempts
    ExecutionModule ..> CheckpointsModule : validates lineage
    ArtifactValidationModule ..> CheckpointsModule : checks artifacts
    ExecutionModule ..> RunAdmissionModule : checks run admission
    StatusModule ..> ExperimentRunRecord : reports state
```
