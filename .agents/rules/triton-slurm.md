---
trigger: model_decision
description: "Use for Triton Slurm allocation, compute-node work, training, evaluation, monitoring, or GPU/CPU resource operations."
---

# Triton / Slurm (GPU) — agent rules

Triton cluster. **Canonical workdir:** `/scratch/work/nguyenl37/Quantitative-RL-Trading-System`.

Slurm operations and maintained entry points are documented in the
[`compute/slurm` guide](../../compute/slurm/README.md).

## Where the Triton rules live

Read the topic file for your task. Each file holds the full rule text for its topic.

| Topic | File |
|---|---|
| Access, authorization, tmux and srun workflow, login versus GPU hosts | [slurm/access-and-authorization.md](slurm/access-and-authorization.md) |
| Allocation preflight, limits, GPU families, time, memory and CPU, node facts | [slurm/allocation-and-availability.md](slurm/allocation-and-availability.md) |
| GPU inventory and queueing | [slurm/gpu-inventory-and-queueing.md](slurm/gpu-inventory-and-queueing.md) |
| MIG slices | [slurm/mig-slices.md](slurm/mig-slices.md) |
| Experiment run status, results, train and eval | [slurm/experiment-runs.md](slurm/experiment-runs.md) |
| Historical measurements (reference only, not rules) | [slurm-measurements](../reference/slurm-measurements.md) |
