---
trigger: model_decision
description: "Use for Triton experiment-run status reporting, results reporting, and the train plus eval workflow."
---

# Triton / Slurm — experiment runs

### Experiment run status reporting

When the user asks for experiment run status, or when a meaningful experiment run
transition, failure, recovery, or resource blocker occurs, generate the report
with `experiments/runs/status.py` instead of composing its tables
from memory. For example:

```bash
PYTHONPATH=. .venv-x86/bin/python experiments/runs/status.py \
  outputs/experiment_runs/<experiment-run-id> --job-id <slurm-job-id> \
  --supervisor <persistent-tmux-session>
```

Use `.venv-arm/bin/python` instead on `aarch64` GPU nodes; keep the status query
on the login node as it starts no computation or Slurm step.

The `--job-id` and `--supervisor` options may be omitted when automatic
discovery identifies one allocation and tmux session. If allocation discovery
is ambiguous, pass the live job ID from `squeue`; never resolve ambiguity by
guessing. Include the generated report in the user update without reordering
or rewriting its table rows. Add a short explanation only for findings the
report cannot encode. Do not send routine unchanged polling updates. The report
distinguishes observed facts from planned assignments and marks unavailable
measurements instead of guessing.

Include these tables:

1. **Allocation summary:** Slurm job ID and state, allocated nodes, requested
   and granted GPU/CPU/host-RAM resources, start time, elapsed time, walltime
   limit, estimated remaining time/end time, and any pending successor's ID,
   dependency, and state. Include the experiment_run/supervisor name and run
   fingerprint when known. Reconcile live Slurm state with the supervisor,
   worker logs, manifest, and checkpoint timestamps before calling a run
   finished or a worker active.
2. **Per-node resources:** one row per allocated node with node name, GPU type
   and allocated GPU IDs/count, sampled GPU utilization and VRAM used/total
   when the sampler records total capacity (otherwise say `total unavailable`),
   CPU allocated/total and free (plus experiment run CPU request/worker slots where
   available), host RAM allocated/total and free, and manager readiness plus
   active worker count. Include the sample time/source for utilization values.
3. **Per-variant progress:** include every configured variant, including
   pending, running, failed, completed, and evaluation states. Sort by ladder
   rung in this order: `a0`, `a1`, `a2`, `a3`, `a4a`, `a4b`; within each rung,
   list the canonical base, PO3/IFVG, then distribution family variants in the
   experiment run's declared order. Use the exact variant name from the resolved
   config/manifest. Columns should cover status/phase, assigned node and GPU
   (or planned assignment if not started), attempt, elapsed time, latest
   logged timestep versus target, latest valid checkpoint and its timestamp,
   and concise failure/recovery detail. Do not imply that logged timesteps are
   checkpointed or that a checkpoint passed evaluation.

The reporter uses `squeue`/`scontrol`, experiment run manifests, worker logs,
checkpoints, and existing per-node sampler CSVs. It creates no Slurm jobs or
steps and never queries a GPU by starting a diagnostic allocation. Keep any
unavailable field visible in the generated report; do not silently infer it.
The report keeps variants in ladder order even when worker placement or
completion order differs.

### Experiment run results reporting

Use one reporting path for live progress and another for terminal results:

1. **Live or evaluating experiment run:** generate and include the `status.py`
   report above. State plainly whether each variant is training, evaluating,
   or complete. Reaching the timestep target or finding a checkpoint does not
   mean evaluation finished or results are final.
2. **Terminal experiment run:** use the generated
   `reports/experiment_run_results_summary.md` and adjacent `.json` from
   `experiments/runs/reporting.py`. The controller creates these after
   workers finish. If they are absent after the experiment run is terminal, generate
   them once with:

   ```bash
   PYTHONPATH=. .venv-arm/bin/python experiments/runs/reporting.py \
     --experiment-run-dir outputs/experiment_runs/<experiment-run-id>
   ```

   Use the architecture-matched project venv. Run this report-only fallback in
   the existing GPU-node session; it summarizes saved artifacts and does not
   train or re-evaluate models. Link both files in the user update.
3. Start each results update with this compact header, filling unavailable
   fields as `unavailable` rather than guessing:

   ```text
   Experiment run: <id> | fingerprint <fingerprint> | <steps>/variant | seed(s) <...>
   Protocol: action mode <...> | action seed(s) <...> | execution seed(s) <...>
   Data: train <start–end> | test <start–end> | evidence role <...>
   State: training <...> | evaluation <...> | disposition <pilot/final/report-only/...>
   ```

   Then link the generated result Markdown and JSON. Use the generated
   per-variant table for returns, PnL, trade count, drawdown, Sharpe, profit
   factor, survival, gate status, and evidence links. Preserve every variant
   and failure row in ladder order; do not rank or silently omit zero-trade,
   failed, incomplete, or low-activity outcomes.
4. Label training metrics as in-sample and test metrics by their declared
   report/evidence role. Keep reported checkpoint names distinct from verified
   checkpoint hashes and successful evaluations. A pilot or partial timestep
   budget must be called a pilot, not a full result.
5. For stochastic equity exports, state replay count and common seed set,
   show individual paths with the pointwise median and 25th–75th percentile
   band, and link the equity, drawdown, and per-seed outcome figures. Describe
   the median as a summary curve, not an actual replay. Report outcome spread
   across seeds; do not use one seed or the median curve alone to imply
   generalization.

6. When the user asks for per-variant trade detail, generate the artifact-backed
   detail pack with `scripts/research/analysis/evaluation/report_variant_details.py`
   from the completed experiment run directory. It writes `reports/variant_details.md`,
   `.json`, and `reports/variant_details_figures/`, with each variant's resolved setup, training parameters and
   learning-curve summaries, figure links, train/test entry setup, exits by
   outcome, SL/TP/risk breakdowns, and up to five representative winning,
   losing, and breakeven trades. It generates per-variant/split figures for
   entry-level outcomes, setup mix, exits by winning/losing/BE outcome, SL and
   TP reference use, and stop/target/risk distributions. A typical-trade
   contact sheet shows the selected trade records, with links to saved
   per-trade market charts when those were exported. The contact sheet is not
   itself a candlestick chart. Default trade examples come from testing;
   `--example-split both` includes both splits. BE uses an explicit BE exit
   reason or net PnL within the stated `--be-tolerance` (default one account-
   currency unit). “Typical” means closest to that outcome group's median net
   PnL, not cherry-picked extremes. The script reads saved files only; missing
   columns/artifacts remain unavailable, and it does not load a checkpoint or
   perform another evaluation. Link the generated files and state only a compact
   interpretation in chat; do not reproduce the report's tables manually.

   ```bash
   PYTHONPATH=. .venv-arm/bin/python \
     scripts/research/analysis/evaluation/report_variant_details.py \
     --experiment-run-dir outputs/experiment_runs/<experiment-run-id>
   ```

   Use the architecture-matched project venv and an existing GPU-node session
   for this experiment run report command, consistent with the artifact inspection
   rules above.

Do not recreate the generated metrics table by hand. Add only a short plain-
language interpretation and the distinctions the generated artifacts cannot
encode; keep unavailable protocol or evidence fields explicit.


## Train + eval

- `training.runner.training` already runs train **and** eval in one process.
- Prefer one invocation inside an existing (or user-approved) GPU shell.
- After train finishes, leave the GPU bash / tmux window running.

