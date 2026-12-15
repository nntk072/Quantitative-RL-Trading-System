---
trigger: model_decision
description: "Use before submitting to a MIG slice partition (gpu-h200-71g-ia): own slot limit, RAM sizing, memory units, failure triage, resume, speed, startup, and checkpoints."
---

# GPU allocation — MIG slices

1. Check your own MIG slot before submitting to `gpu-h200-71g-ia`. The `gpu-mig`
    QOS allows one job per user (`MaxJobsPerUser=1`), so a second slice job waits
    with `QOSMaxJobsPerUserLimit`. Run `squeue -u $USER -p gpu-h200-71g-ia` first,
    and put all work for one slice into one allocation.
2. Report your own running count on `gpu-mig` next to `GPU FREE`. A free slice is
    not usable while your slot is taken.
3. Size RAM from the controller's guard before requesting an allocation:
    `workers × 35 × 1.35 + 64 GiB` (six workers → 350 GiB). Keep CPU within the
    partition's range. `gpu-h200-71g-ia` accepted 16–64 CPUs with `--test-only`,
    which is a configuration check, not timing evidence.
4. Give `scontrol` memory in MB, for example `MinMemoryNode=360448`. `352G` is
    rejected.
5. When a job ends within minutes (exit −15, "allocation boundary"), run
    `sacct -j <id> -o State,ExitCode,Reason,Elapsed` and read the worker log before
    resubmitting. Do not resubmit the same request blind.
6. Resume only the same run. If the commit, worker count, or inputs changed, use a
    new run id, or pass `--resume-fingerprint-override-reason` and record the
    reason in the run notes.
7. Judge speed from the step lines in the worker logs (`total_timesteps`, `fps`,
    `time_elapsed`), which print about every 100,000 steps. Do not use `sstat` GPU
    fields, which read 0, or `--test-only` results, as timing evidence.
8. Wait for the first step line before judging a slice. On the candidate run, six
    workers on one slice logged their first line (98,304 steps, about 470 s of
    training) about eight minutes after PPO started.
9. Set periodic checkpointing in the run spec before submitting, so an 8-hour
    limit leaves a resume point. The candidate checkpoints every 1,000,000 env
    steps.
