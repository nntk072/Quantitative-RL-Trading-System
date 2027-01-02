---
trigger: model_decision
description: "Use before choosing or requesting a Triton allocation: preflight, wait limits, GPU families, counts, time, memory, CPU, node and storage facts, and priority alternatives."
---

# Triton / Slurm — allocation and availability

## Before allocating (after user OK) — check availability

On the **login node**, pick resources from what is actually free on each
candidate node. Before requesting a multi-node job, inspect every requested node
individually. Record CPU allocated/idle, total/free/allocated host memory, and
configured/allocated/used GPU type and count; a node being `MIXED` or having
free CPUs/RAM does not prove that the required GPU is available.

```bash
# Per-node partition, CPU, RAM, state, and configured GPU inventory
sinfo -N -p gpu-a100-80g,gpu-amd,gpu-h100-80g,gpu-h200-141g-short,gpu-h200-141g-m,gpu-grace-h200-141g,gpu-b300-288g-short \
  -o '%N %P %T %C %m %e %G'
# For each candidate node, inspect CPUAlloc/CPUTot, AllocMem/RealMemory,
# FreeMem, CfgTRES, AllocTRES, and GresUsed. Then inspect users' jobs/steps.
scontrol show node <candidate-node>
squeue -w <candidate-node> -o '%.18i %.10u %.12P %.20j %.8T %.10M %.24R'

# Queue pressure (optional)
squeue -p gpu-a100-80g,gpu-amd,gpu-h100-80g,gpu-h200-141g-short,gpu-h200-141g-m,gpu-grace-h200-141g,gpu-b300-288g-short -o '%.18i %.9P %.2t %.8N' | head
```

Check every intended node with `scontrol show node`; `sinfo`'s aggregate
partition line is not enough for CPU/RAM/GPU sizing. If available GPU usage is
not exposed in Slurm fields, inspect it only through an existing allocation or
authorized shell; never create a diagnostic `srun` step for the check. Confirm
partition `MaxTime`, account/QOS eligibility, node architecture, and the
matching environment before choosing wall-clock/resources.

### One-minute allocation wait limit and GPU-family fallback

Before every real GPU allocation attempt, inspect each candidate node's GPU,
CPU, and host-RAM availability as described above. Never use
`srun --test-only`. The user requires the agent to spend
no more than **60 seconds waiting or polling** for an eligible allocation.
For `srun`/`salloc`, use Slurm's immediate timeout (`--immediate=60`) where
supported; the allocation attempt itself must return within 60 seconds. Never
leave a blocking terminal/PTY waiting longer. If the selected invocation does
not support an immediate limit, use an equivalent Slurm-native bounded request
or do not issue it. Do not repeatedly poll or resubmit the same unavailable
request after the minute expires. For submitted jobs, stop polling for a start
after 60 seconds. Once Slurm grants
the allocation, the training or other authorized work may run for its full
requested walltime; the one-minute limit is not a runtime limit.

### User's current allocation shape and cutoff preference

For this research work, first reuse any current user allocation. If none exists,
inspect each candidate node's allocated/free CPUs, host RAM, and GPU type/count
before requesting. Default to **one GH200 for a task** when its workload fits
within that allocation. If one GH200 with up to 12 hours is sufficient, run all
variants and plotting/evaluation stages for that task in the same allocation;
run sequentially when necessary. Do not request another allocation when that
is enough. If the current allocation is shorter and needs more time, the user
authorizes extending it when Slurm permits or queuing one 1-GH200 successor
before it ends with a dependency that guarantees no overlap. Keep only one
GH200 active for the task at any time. Use two GH200s only when the user
directly asks for that shape or approves it after seeing a concrete estimate.

When the user explicitly requests a multi-GPU allocation, prefer, in order:

1. Two GPUs on different nodes, one GPU per node.
2. Two GPUs on the same node when the two-node shape is unavailable.
3. One GPU on each node with 64 CPUs and 512 GiB per node, or one GPU on one
   node with 64 CPUs and 900 GiB, when that shape best fits the task and
   eligible inventory.

The user's allocation budget is at most **12 GH200 GPU-hours per request**:
request up to 12 hours with one GH200, or up to 6 hours with two GH200s when
two GPUs are explicitly requested. Keep the existing GH200 aggregate cap;
prefer one GPU on `gpuarm1` and one on `gpuarm2`, but two on one node are
permitted if the preferred two-node shape is unavailable. A shorter bounded
task may request less when that is sufficient, but do not exceed the GPU-hour
budget. A follow-on request is allowed only as one dependency-queued GH200
successor when the current shorter allocation cannot finish the task; do not
queue another successor or overlap GH200 allocations.
Do not request resources that are already provided by a reusable allocation.
Smaller validation or inspection work should share that allocation instead of
creating another Slurm job/step.

**Live per-node inventory decides whether to request a GPU.** When a fresh
inventory shows a compatible GPU is idle, proceed with one real `srun` for the
planned sustained task (using `--immediate=60`). Do not create a short
diagnostic job: bundle checks/work into the planned allocation and comply with
the 120-second short-step rule. If a new request does not start within 60
seconds, leave it pending, stop polling it, report its state, and inspect
eligible alternatives without creating an overlapping request. If no
compatible GPU is idle, report the live inventory rather than using a
schedulability forecast.

If the request has not started by then, stop waiting and treat that resource
shape as unavailable for immediate work. Stop polling it and search for an
eligible alternative. Before considering each alternative, inspect every
candidate node's allocated/free CPUs, host RAM, and configured/allocated GPU
inventory. Do not repeatedly poll, submit a duplicate, or create an overlapping
replacement. This timeout does **not**
authorize cancellation of an existing training/experiment_run job. The user's
current direction is to preserve pending jobs as well; stop polling after the
one-minute cutoff, then inspect alternatives using fresh per-node CPU/RAM/GPU
checks without canceling or overlapping the pending request.

This timer starts when a request is eligible to run. Preserve any successor
already pending under the no-cancellation rule. The user authorizes one
dependency-queued, one-GH200 continuation when the current shorter allocation
needs more time; create it before the current allocation ends and ensure the
dependency prevents overlap. Do not add a successor when one 12-hour
one-GH200 allocation is sufficient.

When the preferred GPU family is unavailable within the limit, search for a
compatible NVIDIA GPU **no lower than A100**. Candidate families are A100,
H100, H200, GH200, and B300 when the specific node and partition can satisfy
the job. Compare predicted start time and measured end-to-end makespan, not
model names alone. For current research work, the user has explicitly excluded
MI210; historical MI210 validation and benchmark records remain evidence only
and do not authorize future MI210 use. NVIDIA alternatives require their
matching CUDA/PyTorch environment and representative-kernel validation. If no
eligible candidate is available, report the resource block and continue
independent work; do not silently drop below the GPU floor.
Respect the current research cap of two GH200s across active and pending jobs; it
does not apply to other families. Do not switch a live or dependency-queued job
to another family by submitting an overlapping replacement.

### GPU family and partition limits

The following is the Triton configuration observed on **2026-10-16** using
`sinfo` and `scontrol`; node availability is transient. GPU counts are
configured partition capacity, not a promise that those GPUs are free. Always
query `sinfo`, `squeue`, `scontrol show node`, and account/QOS before a real
request. The two-GH200 aggregate cap is specific to the current research
experiment run; it does not limit other GPU families.

| GPU family | VRAM / CUDA capability | Triton partition(s) | Partition MaxTime / MaxNodes | Project request guidance |
|---|---|---|---|---|
| V100 | 16 or 32 GiB / 7.0 | `gpu-v100-16g`, `gpu-v100-32g`; `gpu-interactive` is 32 GiB | 5d / max one node; interactive 4h / max one node | Representative nodes: 32 CPUs/375 GiB (`gpu35`); DGX 80 CPUs/516 GiB (`dgx1`, `dgx5`). The 2026-10-16 two-trainer probe used 1 V100, 16 CPUs, and 192 GiB requested RAM; it averaged 13 FPS per trainer at `n_envs=64`. The post-run profiler query did not finish; treat this as preliminary, not an experiment run throughput guarantee. Use `.venv-v100`; `.venv-x86` cu130 lacks `sm_70`. |
| A100 | 80 GiB / 8.0 | `gpu-a100-80g` | 5d / max one node | Representative node `gpu11`: 96 CPUs/515 GiB. Choose card count from benchmark and node capacity; no GH200-derived cap. |
| H100 | 80 GiB / 9.0 | `gpu-h100-80g`, `gpu-h100-80g-short` | 5d or 2d / max one node | Representative node `gpu45`: 192 CPUs/990 GiB. Match runtime and environment/kernel support to the selected partition. |
| H200 | 141 GiB / 9.0 | `gpu-h200-141g-m`, `gpu-h200-141g-short` | 8h or 2d / max one node | Representative node `gpu50`: 128 CPUs/1,980 GiB; full nodes expose up to 8 GPUs. Measure concurrency and request supported node resources. |
| H200 partitioned | 71 GiB slice (H200 3g.71gb) / 9.0 | `gpu-h200-71g-ia` | 8h / max one node | `gpu49`: 128 CPUs/1,980 GiB and up to 8 71-GiB slices alongside 4 full H200s. Treat a slice as a partitioned GPU. Other 18/35-GiB IA partitions were not configured in this snapshot. |
| GH200 | 141 GiB / 9.0 | `gpu-grace-h200-141g` | 5d / max two nodes | Current research-run user cap: **2 GH200 total across active and pending allocations**, normally one per node on two nodes. This is not the cluster's installed capacity and does not cap other GPU families. |
| B300 | 288 GiB / 10.3 | `gpu-b300-288g-short` | 2d / max one node | Representative node `gpu64`: 256 CPUs/3,000 GiB. Verify framework support and measured throughput before choosing it. |
| AMD MI100 / MI210 | 32 GiB MI100 / 64 GiB MI210, ROCm (not CUDA) | `gpu-amd` | 5d / max one node | `gpuamd1`: 16 CPUs/250 GiB, 1 MI100 + 2 MI210. Requires ROCm-compatible PyTorch/runtime; CUDA environments do not apply. |

These capability/partition values describe the configured server at the
snapshot date. Refresh them from Triton before changing allocation guidance.

### GPU count

Pick **1 or 2** GPUs from the job, not from habit. Login (`login4`: 40 CPUs,
250 GB RAM, no GPU) cannot run `n_envs=64`. A PO3 worker is budgeted at 4 GB;
64 workers OOM at 256 GB, so one 64-env train needs about **512 GB**.

This 512 GB guidance is for the default `env.data_source: frames` path. The
opt-in shared bundle path was measured separately on a GH200 (2026-10-09) with
`scripts/research/benchmarks/measure_shared_ppo_memory.py`: TCN PPO at `n_envs=64` processed
10,240 steps over five iterations at about **3,811 FPS**, with PyTorch peak
allocated/reserved VRAM of **261/302 MiB**. A sampled two-trainer run used about
**2.2 GiB total** in `nvidia-smi` (about 1.09 GiB per process). An 18-trainer
projection is roughly **19–20 GiB VRAM**; budget at least **30 GiB** until an
18-trainer run confirms it. These short probes do not establish full-run host
RAM requirements, so keep the 512 GB frames-path allocation guidance. Do not
present the 18-trainer projection as a direct measurement.

| Job | GPUs | Typical request | Why |
|-----|------|-----------------|-----|
| One model (one TCN / GRU / Transformer, 20M) | **1** | Example GH200: `--gpus=gh200:1 --mem=512G --cpus-per-task=48 --time=12:00:00` | GH200 example only; size CPU/RAM/time for the chosen family, partition, and measured workload. |
| Six-run matrix (overlay then baseline, three archs) | **2 GH200** | `--gpus=gh200:2 --mem=900G --cpus-per-task=128 --time=6:00:00` | Historical GH200 shape only. The GH200 experiment run cap does not set V100/A100/H100/H200/B300 caps. Check the [experiment-run documentation](../../../docs/reference/experiment_runs.md) and registered configuration before use. |
| 18-trainer full-split screen (experiment-run-specific) | **2 total, one per node** | GH200: `--nodes=2 --ntasks=2 --cpus-per-task=48 --gpus-per-node=gh200:1 --mem=512G --time=6:00:00` | Current active allocation shape: 18 workers across two nodes (9/node), 5 CPUs/worker, `n_envs=64`, shared bundle. Keep this distinct from two GPUs on one node; recheck cgroup memory and controller placement before reuse. |
| V100 throughput probe (2026-10-16 user-authorized) | **1 V100, 2 trainers** | Actual probe: `gpu35`, `--gres=gpu:v100:1 --mem=192G --cpus-per-task=16 --time=4:00:00` | One V100 shared by two matched throughput workers. Benchmark-only; not research evidence or a validated general V100 cap. |

Choose a GPU family based on availability and compatible runtime, not a global
preference. `.venv-x86` cu130 supports H100/H200 but not V100; use the separate
V100 environment only after its CUDA kernels and real GPU operation pass the
preflight below. The six-run matrix's two-GH200 shape remains specific to that
experiment run.

Setup x86 env once on an x86 node: `tools/setup-venv-x86`. Inside any GPU
shell: `source scripts/compute/slurm/activate_venv.sh` (picks `.venv-arm` or `.venv-x86`).

### Time / mem / CPUs

| Knob | 1 GPU (one model) | 2 GPU (six-run) |
|------|-------------------|-----------------|
| Time | **`--time=12:00:00`** when using one GH200 and the partition allows it. | **`--time=6:00:00`** when using two GH200s. |
| Mem | **`--mem=512G`** for one `n_envs=64` train. Steady use is ~300G; this feature set peaked ~473G. 256G OOMs at worker start. | **`--mem=900G`** (stay under the ~1.1 TB node). Same 900G figure for two trains on **one** H200 — see below. |
| CPUs | **`--cpus-per-task=48`** | **`--cpus-per-task=128`** (node has 144) |
| Tasks | `--ntasks=1` | `--ntasks=1` |

CPU-only allocations (no GPU): request `--time=12:00:00`, one per session, from
the named persistent tmux session. Reuse a running CPU allocation before
requesting another. Size `--cpus-per-task` and `--mem` to the live node inventory.

Example, one TCN, GH200 free, user OK (one-GPU request, up to 12h):

```bash
srun --partition=gpu-grace-h200-141g --gpus=gh200:1 --time=12:00:00 \
  --mem=512G --ntasks=1 --cpus-per-task=48 --pty bash
```

Prefer the two-GH200 layout with one GH200 per node. If the two-node shape is
unavailable, the user permits a two-GH200 allocation on one eligible node,
subject to the aggregate cap and the 12-GH200-GPU-hour request budget. Follow
the live per-node inventory and scheduler forecast before constructing either
shape.

`attach_or_alloc.sh` follows the same priority when it allocates (override with
`PARTITION` / `GPUS` / `TIME` / `MEM` / `CPUS` env vars).

### Reducing a running allocation's memory

- For a running job, the Slurm man page allows only a reduction of
  `MinMemoryNode`. Use MB: `scontrol update JobId=<id> MinMemoryNode=<MB>`
  (`32768` for 32 GB).
- Change only the job id the user names. Read `scontrol show job <id>` (the
  `TRES` `mem=` value) and `scontrol show node <node>` (`AllocMem`) before and
  after.
- Set the new value above the job's measured peak, from `sstat` or the worker
  logs, with margin. Reduce while the allocation is idle or after the peak is
  measured. A value below current use could kill running steps.
- Confirm that `mem=` shows the new value and that the node's `AllocMem` fell by
  the same amount. Record the new value in the run notes. A raised request needs
  a new allocation.


### Node architecture, environments and storage

Read the [Triton operations guide](../../../docs/operations/triton.md)
before environment installation or diagnosis. It covers ARM64/x86_64
selection, persistent Lustre versus ephemeral node storage, uv/venv checks,
runtime profiling, process I/O symptoms, and reproducibility. Preserve
current jobs and worktree changes.

Before submitting a substantive shell to a GPU node, verify its entrypoint is
native to that node. On the current GH200 login path, `/home/nguyenl37/.local/bin/uv`
is an x86_64 executable and fails with `Exec format error` on aarch64 even after
the ARM64 venv is activated. On GH200, use the activated venv's `ruff` and
`python -m pytest` directly; use the documented node-local staging procedure
for full-tree Mypy. Do not submit a job whose first command can fail on an
architecture-mismatched tool before reaching the substantive workload. If an
early exit does occur, preserve its log, diagnose on login, and do not resubmit
until the command is corrected; short-job count must remain zero.

### Mypy startup on Lustre

When `mypy --version` hangs in the architecture-matching venv, inspect
the process/I/O state and follow
[`docs/operations/triton.md`](../../../docs/operations/triton.md).
Node-local staging passed a 355-file full-tree check on aarch64/GH200
(2026-10-11); x86_64 staging is documented but not yet verified.
Do not skip the full-tree type gate, alter production environments, or
allocate extra Slurm steps merely to diagnose startup latency.


### GPU allocation preflight: live inventory, then real request

Before requesting, inspect `squeue -u "$USER"`, then inspect each candidate
with `scontrol show node <node>` and `sinfo -N`. Record the GPU family/count
and actual allocation, CPU allocated/free, and host RAM allocated/free. Choose
only a compatible idle GPU and request the planned resources directly with
`srun --immediate=60` from a named tmux session. Do not use `srun --test-only`
or other scheduler forecasts. If the request is still pending at 60 seconds,
leave it untouched, stop polling, and inspect alternatives without submitting
an overlapping allocation. Reuse an existing allocation whenever possible.


### Compare priority and GPU alternatives before waiting

For CPU-heavy PPO experiment runs, minimize estimated total completion time:
scheduler wait plus measured training runtime. Do not select GH200 by default
if another supported family can start sooner and meets the workload's CPU, RAM,
VRAM, CUDA, architecture, environment and walltime requirements.

Inspect account eligibility with `sacctmgr show assoc user=$USER
format=Account,Partition,QOS` and partition limits with
`scontrol show partition <partition>`. Choose alternatives from fresh live
node inventories, then make one bounded real request from tmux if authorized.

Use `scontrol show node <node>` to distinguish configured GPUs (`CfgTRES`)
from allocated GPUs (`AllocTRES`). A `MIXED` node state does not mean a GPU is
free. Verify the environment on the requested architecture and use a
representative training benchmark before increasing trainer concurrency.
