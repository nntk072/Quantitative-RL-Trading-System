---
trigger: model_decision
description: "Historical Triton Slurm measurements (a 2026-10 H200 probe and an 18-variant matrix). Reference only, not current rules."
---

# Triton / Slurm — historical measurements

Reference only: past measurements, not current rules. Current rules are in [triton-slurm.md](../rules/triton-slurm.md).

## Historical two-trainer H200 probe (2026-10-14)

This profile documents a past probe, not a standing allocation instruction.
Apply the current per-node inventory, 60-second wait limit, A100-or-better
NVIDIA fallback, environment compatibility, and allocation-approval rules
above.

Idea 1 (`po3_ifvg`) and Idea 2 (`distribution`) at `n_envs=64` share **one**
H200. Run `bash scripts/compute/slurm/two_trains_one_h200.sh` after the user says to
allocate. Do not probe other sizes first.

| Knob | Value | Do not try first |
|------|--------|------------------|
| GPU | `--gpus=h200:1` | `h200:2`, `gh200:2` while those GPUs are already taken |
| Mem | **`--mem=900G`** | 1024G, 1200G, 1400G (they stay PENDING) |
| CPU | **`--cpus-per-task=64`** | 96 |
| Time | **`--time=6:00:00`** | 12h on this shape (historically stayed PENDING) |
| Envs | `QUANT_RL_MAX_N_ENVS=64` | Leaving the cap unset: 900G selects 128 workers and OOMs |

If a request remains pending after 60 seconds, stop polling and treat that
resource shape as unavailable for immediate work, even if Slurm shows a later
estimated start. Inspect eligible A100-or-better NVIDIA alternatives from
fresh live per-node CPU/RAM/GPU inventories. Leave pending requests untouched,
never cancel an existing experiment run or unrelated job, and do not create an
overlapping duplicate.

Second train: a new tmux window that **`ssh`s the compute node**. That shell
joins the same job (`SLURM_JOB_ID` is set). `srun --overlap` / `srun --jobid=`
fails here with `Insane message length`. Do not retry overlap.

For this research experiment run, prefer one GH200 on each of two different nodes. If
that layout is unavailable, the user permits both GH200s on one eligible node
within the aggregate cap. If `AllocTRES` shows the requested GH200s occupied,
do not submit that shape or keep waiting on it. Apply the one-minute limit above, inspect per-node state
for eligible A100-or-better NVIDIA alternatives, then follow the allocation
approval and no-overlap rules.

## Historical 18-variant matrix measurements

The profiles below record prior measurements, not current request instructions
or authorization. The current one-minute wait and alternative-selection rules
above, per-node inventory, one-GH200-per-node experiment run shape, and explicit
approval requirement take precedence. Do not reproduce an old allocation shape
without a fresh forecast and approval.

The historical matrix launcher has been retired. The measurements below are
records only; they do not describe a supported command or current allocation
shape. Follow the current experiment-run documentation before starting work.

| Mode | Allocation | Trainers | `n_envs` |
| --- | --- | ---: | ---: |
| 1 | 1 GPU, 12h, 900G | 4 on one GPU | 32 |
| 2 | 2 GPUs on one node, 6h, 900G | 2 per GPU | 32 |
| 3 | 1 GPU on each of 2 nodes, 6h, 900G per node | 2 per node | 64 |
| 4 | 1 GPU on each of 2 nodes, 6h, 600G per node | 2 per node | 32 |

The old launcher, variant list, output layout, and continuation behavior have
been retired. Do not use the historical commands or assume those paths exist;
new runs must use the current registered experiment configuration and the
documented run-artifact contract.

These points were measured on Triton on 2026-10-08. Treat them as historical
benchmark evidence only; they do not override the current research allocation
shape or the one-minute alternative-selection rule above:

- The working four-trainer shape is **one `gpu-grace-h200-141g` allocation**:
  `--gpus=gh200:2 --mem=900G --cpus-per-task=128 --time=6:00:00`.
  Run two trainers on each GPU and set `QUANT_RL_MAX_N_ENVS=32` for every
  trainer. Four `n_envs=64` trainers exceed the node's approximately 1.1 TB
  RAM; four `n_envs=32` trainers reached PPO startup successfully.
- `--exclusive` reserves the whole node. On H100 nodes this reports/reserves
  all 192 CPUs even when `--cpus-per-task` is lower. Omit `--exclusive` when
  sharing is intentional. Two independent one-GPU allocations can target
  different nodes, but each allocation may still wait for priority.
- A node can be physically mixed and still have no free GPU. Check
  `AllocTRES`, not only CPU/RAM (`gpu45` showed all four H100 GPUs allocated
  while CPU/RAM remained free).
- Use live `AllocTRES` and per-node inventory to determine GPU availability. A
  pending job with `Reason=Priority` is not a malformed request.
- The project's `.venv-x86` uses `torch==2.14.0+cu130`, which does not contain
  kernels for V100 compute capability 7.0. The isolated `.venv-v100` built on
  2026-10-16 uses `torch==2.14.0+cu126`, Python 3.12, SB3 2.9.0, Gymnasium
  1.3.0, and NumPy 2.2.6; `torch.cuda.get_arch_list()` includes `sm_70`, the
  detected capability is `(7, 0)`, and a 1024×1024 CUDA matmul succeeded.
  `uv pip check` reported all installed packages compatible. This verifies the
  environment and basic CUDA execution only; it does not yet establish
  representative trainer compatibility or throughput.
- H100/H200/B300 hardware may be compatible, but availability is separate from
  compatibility. Select an eligible partition and a matching environment for
  the GPU actually allocated; do not substitute a GPU family based on model
  name or presumed speed.

