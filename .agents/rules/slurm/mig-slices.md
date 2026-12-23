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
10. Training never is the main command of a batch job. Hold one persistent
    allocation for the session with a holder batch job (its script only keeps the
    allocation alive, for example `while true; do sleep 60; done`, until its time
    limit). Every training run is an srun step inside that holder:
    `srun --jobid=<holder> --overlap --ntasks=1 <command>`. Each srun step must be
    launched inside its own named tmux session on the login node, for example
    `tmux new-session -d -s qrl-<run> "srun ... > <log> 2>&1; echo STEP_EXIT=\$? >> <log>"`,
    never from a plain shell and never inside an existing session of another run.
    The srun client is what holds the step; if its shell is lost (laptop off,
    SSH drop), the step ends with it. tmux keeps the client alive, and the session
    is reattached with `tmux attach -t qrl-<run>`. Record the session name and the
    log path with the run.
11. Stop training at any time without releasing the GPU: send SIGTERM to the
    training step only, for example
    `srun --jobid=<holder> --overlap pkill -TERM -f "experiments.cli main run"`.
    The holder and its allocation keep running. Never run `scancel` on the holder
    or the training job unless the user names that job id.
12. Change a config or restart the same training by launching a new step in the
    same holder after the old step has exited (check with `pgrep -f`). Do not
    submit a second holder while one is running: the `gpu-mig` QOS allows one job
    per user, so the second waits with `QOSMaxJobsPerUserLimit`.
13. Move from a running batch training job to a holder once: submit the holder
    with `sbatch --dependency=afterany:<training job>`, so it starts the moment
    the training job ends. This is the only allocation hand-off allowed.
14. Delete a stopped run's output only after its step has exited, and only after
    the user has said to delete it.
