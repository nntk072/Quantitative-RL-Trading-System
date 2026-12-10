# Experiment-run lifecycle

`experiments/runs/` owns run identity, status, resume/recovery records, and
handoff between resolved variants, training, evaluation, and summaries. It
coordinates attempts; it does not change the scientific meaning of a variant
or the simulator's execution rules.

Each attempt records the variant's registry `resume_id` in its provenance. An
interrupted attempt's checkpoint is reused only when its recorded `resume_id` is
the one the resumed job resolves to; a backend or performance-profile change
therefore refuses the checkpoint and the attempt restarts from the parent input
or from scratch. Jobs whose variant has no complete registry identity are not
reused from an interrupted attempt.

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

## Task graph (offline, not yet launch-wired)

`task_graph.py` validates immutable task specs (ingest through publish), rejects
cycles and unknown or duplicate identifiers, and deduplicates identical arms by
an idempotency key over kind, parameters, required inputs and dependency keys.
`task_state.py` holds the state machine, leases and the controller-owned
`run_state.json`, which is refused when it belongs to another frozen graph.
`task_commit.py` is the worker side: a result is committed only after its outputs,
`manifest.json` and `_COMPLETE.json` verify. `task_controller.py` is the single
writer; it takes a file lock, reconciles, applies the retry policy, propagates
failures, dispatches within capacity and a deadline, and offers a dry resolve
through `python -m experiments.runs.task_controller resolve`. `task_dispatch.py`
adapts the controller's launcher seam to a `DispatchSink`: it builds each
attempt's request and starts nothing itself. No sink is bound to the worker
queue, and the production launch path in `execution.py` does not use the
controller. The live switch waits for its owner and a live run, as recorded in
the EXECUTION-DAG ledger entry.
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
