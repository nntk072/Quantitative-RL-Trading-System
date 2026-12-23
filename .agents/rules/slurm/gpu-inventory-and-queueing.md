---
trigger: model_decision
description: "Use before choosing, requesting, queueing, or reporting GPU availability on Triton Slurm."
---

# GPU allocation inventory

Before any GPU request, queue change, or statement about GPU availability, run the
read-only inventory on the login node:

```bash
python3 scripts/compute/slurm/node_inventory.py --partition <partition>
```

Rules:

1. Run it first. It only reads Slurm state and does not submit, cancel, or modify
   jobs, so it needs no approval. Run it again after any submission or cancellation.
2. Read `GPU FREE / TOTAL`, the pending-request list, and the node's free CPU and RAM
   together. A free GPU with higher-priority requests ahead of you does not start now.
3. Treat `NEXT GPU FREE` as a running job's time-limit estimate, not a start time.
   Do not use `sbatch --test-only`, `srun` probes, or a guessed start time as evidence.
4. Request a partition, not a node. Do not pin a job with `-w` or `--nodelist` unless
   the user names the node; a pinned job can start only on that node and loses every
   other free GPU.
5. Match the GRES to the resource: a whole-GPU request (`gpu:h200:1`) never matches a
   MIG slice (`gpu:h200_3g.71gb:1`). Use the slice name from the node record, and
   submit to the partition that owns it.
6. Check reservations before counting a GPU as free: `scontrol show node <node>` and
   `scontrol show reservation`. A reserved GPU, such as the `llmgw` reservation on
   `gpu49`, is not available to other accounts.
7. Match the job to the partition's time limit: `sinfo -p <partition> -o "%l"` for the
   maximum and `squeue -j <id> -o "%l"` for the job's limit.
8. After every `sbatch`, wait at least 60 seconds, then read the state and the reason
   with `squeue -j <id> -o "%T %r"`. A 20-second check is not enough: a job pending
   with `Priority` or `Resources` can start within minutes. Decide only on `RUNNING`,
   or on a reason that will not clear.
9. Read the pending reason before attributing a wait to CPU or RAM. Pending `Priority`
   means queue order; `Resources` means the scheduler has not found space; check the
   node's free CPU and RAM only when the reason points to them.
10. Find what is ahead with `squeue -p <partition> -t PENDING -r -o "%Q %u %i %r"`,
    sorted by priority. Use `-r` so array tasks count separately.
11. Keep one queued request per run. Check `squeue -u $USER` before submitting, and
    cancel a duplicate only after the replacement is `RUNNING`, and only with the
    user's approval to cancel that job id. To change a pending request, use
    `scontrol update JobId=<id>` (`Partition`, `TimeLimit`, `TresPerNode`) before
    cancelling and resubmitting; cancelling loses the queue place.
12. Do not cancel a job you submitted in the same turn before the 60-second check.
13. Run a background waiter for `RUNNING` when waiting for a queued job. Stop it with
    `TaskStop` once its jobs are cancelled or started.
14. When the user has authorized taking a free GPU, submit at once, confirm `RUNNING`
    after the 60-second check, and report the inventory numbers and job ids used.
15. Report times in the cluster's timezone (EET) and label estimates as estimates.
16. Hold a GPU for as long as the partition allows (the maximum time limit) in a
    named, persistent tmux session on the login node, and run all work on that
    allocation. Do not take a short GPU job or a single-use GPU run that cannot be
    reused afterwards; one GPU for one short evaluation wastes a queue place.
17. If a GPU request gives no `RUNNING` state or result within 1 minute, read the
    pending reason and the queue ahead of it (rules 8–10), state the reason in the
    reply, and retake the GPU with the corrected request. Do not repeat the same
    request silently.
18. Do not state that a GPU is free unless the node record shows it
    (`scontrol show node <node>` with `AllocTRES`); the `node_inventory.py` free count
    alone is not enough.
19. When a GPU is lost to other accounts, say so and keep the pending request queued
    until the user decides; do not cancel it without the user's approval (rule 11).

Slurm allocation rules, caps, and the tmux and `srun` workflow remain in
[triton-slurm.md](../triton-slurm.md).
