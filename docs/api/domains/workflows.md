# Workflow APIs

Training creates policy artifacts from a resolved experiment configuration; evaluation rolls a declared provider through a defined protocol; artifact services preserve run identity and outputs; experiment services manage variants, provenance, recovery, and comparisons.

## Contracts and lifecycle

Resolve and persist configuration before execution. Bind data/cache identity, source revision, and seed to the run. Training artifacts should be marked incomplete until finalization has written required outputs and a manifest. Evaluation should validate the policy schema, use the declared split/protocol, and record the transition series from which metrics are computed. Experiment comparison should match budgets and evaluation conditions before making treatment claims.

The package boundary separates run orchestration from scientific interpretation. A completed run is not automatically a successful result; a report should state evidence level, missing inputs, and limitations. The [current research evidence status](../../research/README) tracks reproducibility status.

## Entry points

Read [training and experiments](../../architecture/runtime/training), [evaluation and artifacts](../../architecture/runtime/evaluation), the [evaluation tutorial](../../tutorials/notebooks/05_evaluation.ipynb), and [experiment design](../../subjects/evaluation-and-research/experiment-design-controls-ablations). Generated references: {doc}`training <../generated/training/index>`, {doc}`evaluation <../generated/evaluation/index>`, {doc}`experiments <../generated/experiments/index>`, and {doc}`artifacts <../generated/artifacts/index>`.
