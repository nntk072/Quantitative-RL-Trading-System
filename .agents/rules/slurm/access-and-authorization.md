---
trigger: model_decision
description: "Use for Triton access rules: working directory, Slurm authorization, tmux and srun workflow, and login versus GPU hosts."
---

# Triton / Slurm — access and authorization

## WorkDir

- All training, evaluation, and agent edits for this repository must use
  `/scratch/work/nguyenl37/Quantitative-RL-Trading-System` (real scratch path).
- Use this checkout's real scratch path for GPU commands; do not redirect work
  to another historical Aalto checkout.
- Do **not** treat a WSL or laptop checkout as the live Triton tree.

## Slurm authorization, execution and preservation

- The user has granted standing authorization for necessary research GPU work.
  Reuse an existing allocation first. When none is available, inspect each
  candidate node's live GPU inventory, CPU allocation/free count, and host RAM
  allocation/free amount using `squeue`, `sinfo`, and `scontrol show node`.
- **Never use `srun --test-only`**, scheduler forecasts, or dry-run variants of
  `srun` to check availability. Inspect live node inventory, then make the
  planned substantive request directly.
- **Run pytest only on a CPU or GPU allocation, never on the login node.**
  Reuse an existing allocation first. If none exists, `srun --immediate=60`
  from a tmux session; only when resources are not granted within 60 seconds
  may pytest run on the login node. See `testing-rules.md`, "Where pytest runs".
- **Run every new `srun` from a named, persistent tmux session on the login
  node.** Start or attach to that tmux session first, then issue the bounded
  `srun` there. Do not launch `srun` directly from a transient Codex/SSH
  terminal. Reuse an existing allocation through its existing tmux shell.
  Use `--immediate=60`; stop waiting/polling after 60 seconds and leave a
  pending request untouched while inspecting alternatives.
- **CPU work uses one 12-hour allocation per session.** For CPU-only work,
  request one allocation with `--time=12:00:00` from the named persistent tmux
  session, and run every later CPU check (pytest, lint, mypy, build) in that
  same shell. Reuse a CPU allocation that is already running before requesting
  another. Do not request short CPU allocations one check at a time. The
  12-hour value is the walltime of the allocation; the 60-second `--immediate`
  wait below governs only how long to wait for a grant.
- **Never run `scancel`.** Preserve active and pending jobs and allocations,
  including when training ends or a request waits too long. Never use
  `REPLACE=1`. Only change this rule if the user explicitly revises it later.
- Keep the research aggregate cap of 2 GH200 GPUs and budget of at most 12
  GH200 GPU-hours per request. Do not exceed one GH200 per node for the
  two-node layout.
- For one task, default to one GH200 allocation. If one GH200 for up to 12
  hours can finish the task, run all its variants and evaluation stages there;
  do not request another allocation for that task. If the current allocation is
  shorter and needs more time, the user authorizes extending it when Slurm
  permits or queuing one 1-GH200 successor before it ends with a dependency
  that prevents overlap. Never run more than one GH200 for this task at once.
  Use two GPUs only when the user directly asks for or approves that shape.

Triton emails when many jobs last &lt; ~120s. Prefer one long shell (hours),
never a burst of short diagnostic jobs.

### Long-running task wait cadence

For an active training, evaluation, or allocation, estimate the current stage's
remaining duration before choosing when to check again. Use observed throughput
or prior measured durations, then compare the estimate with the live Slurm
time-limit and leave enough margin to verify checkpoint/output completion
before expiry. If independent research work remains, continue it while compute
runs. If there is nothing independent to do, wait toward the estimated stage
completion instead of polling repeatedly; use no more than 10 planned checks
per stable stage. Add an intermediate check only when expected to catch a
failure, checkpoint boundary, allocation transition, or explicit progress
signal. Prefer a persistent supervisor's completion notification or another
wait-for-output mechanism when available. Report meaningful transitions and
blockers, not unchanged polling results. When no independent work remains,
make one measured completion estimate and wait toward that window instead of
spending tokens on repeated short polls or unchanged status updates. Never cancel or replace active or
pending jobs to simplify monitoring. This cadence applies after an allocation
starts; the separate 60-second limit for waiting on a new allocation request
still applies.

For a stable task expected to run longer than 30 minutes, do not check more
often than every 15 minutes. Prefer a 30-minute wait when the measured finish
estimate is at least 30 minutes away; when the task should finish sooner, wait
once for that estimated window and then verify. Do not emit repeated user-facing
updates for unchanged state. If monitoring delegation is explicitly authorized,
reuse the Resource Monitoring Engineer for timed checks rather than creating a
task-named polling agent.

### Short-job / step monitor hard gate

The cluster monitoring rule is operationally strict: a job or step with an
elapsed time below **120 seconds** counts as short. Repeated short jobs/steps
can trigger an account warning even when they are launched under one parent
allocation or spread across nodes. Treat the reported situation (20 or more
short jobs/steps, especially across two or more nodes) as a launch-control
failure, not as an acceptable cost of experiment run startup. Recent examples were
job `20982346` (46 seconds, 2 steps across 2 nodes) and job `20982372` (110
seconds, 22 steps across 2 nodes); these are incident evidence, not acceptable
templates for future launches.

Validation job `21019023` is another launch-control incident: it exited after
49 seconds because a mutating `ruff format` command included
`config/base/default.yaml`. Ruff reformatted four Python files before
rejecting the YAML input; lint, Mypy, and pytest never ran. Preserve its log and
the resulting source changes. GPU validation launchers must use
`ruff format --check .` for the gate, and any corrective formatter invocation
must target Python files only (or the repository root), never a mixed-language
list.

Before starting or resuming any experiment run, benchmark, test batch, or supervisor,
inspect its launch path and establish the maximum number of Slurm jobs/steps it
can create, including retries, health checks, worker fan-out, and shutdown. The
default permitted count of **new short Slurm jobs/steps is zero**. Do not use
one `srun` per worker, variant, retry, test, monitor, or node-local command.
Run short commands directly in the login shell when CPU-only and permitted, or
inside an already-running allocation without creating another Slurm step.
For multi-node work, use only the already allocated node shells/persistent
supervisors; do not fan out short steps across nodes. If the design cannot meet
this rule, do not launch it: first change the launcher to a bounded number of
persistent long-lived steps or direct child processes, then verify the topology
before resuming. A parent job lasting hours does not make its short child steps
compliant.

Read-only GPU status is always allowed on a node of an allocation you hold:
`nvidia-smi`, including its `--query-gpu` forms. A single check does not count
toward the short-step limit. Run it from the allocation's persistent shell or a
separate monitoring pane; open one new `srun` step only when neither exists.
Never loop it per worker, never fan it out, and never reset or change GPU state.

After launch, inspect `squeue`/`sacct` step records and supervisor logs from the
login node. If unexpected steps appear or any worker repeatedly exits before
120 seconds, stop submitting/retrying work, preserve logs and allocation state,
and diagnose the launcher. Do not cancel the allocation. Never attempt to evade the monitor by
keeping a short command alive artificially; use a genuine persistent task or
run the command inside an existing shell.

When an interactive GPU shell sources `scripts/compute/slurm/activate_venv.sh`, note
that the helper enables Bash `errexit`. A nonzero nested `srun --overlap` can
therefore terminate the interactive shell and release its parent allocation.
For a long worker step whose failure should leave the allocation available for
diagnosis or follow-up, capture the step status with an `if ...; then ...;
else status=$?; ...; fi` branch, preserve the exact failure in its log, and
return to the allocation shell. Do not hide the worker error or retry it
automatically; inspect the trace and step topology first.

### Default workflow (no new job)

1. `bash scripts/compute/slurm/status.sh` (or `find_gpu_session.sh`) on login and
   inspect `squeue` for the user's actual allocation.
2. If a GPU tmux/`srun` allocation already exists, reuse it for the work;
   don't create another `srun` for a small task that fits there. Run required
   commands on that allocation node rather than x86 login.
3. If no user allocation exists, inspect per-node resources before selecting
   and requesting the next suitable allocation. The user's standing
   authorization in this conversation allows actual `srun` use when a suitable
   GPU is idle; use the live inventory and request the authorized work directly.

### Allowed without asking

- Login SSH: edit files, `git`, `grep`/`rg`, read `outputs/` logs.
- `squeue -u $USER`, `status.sh`, `find_gpu_session.sh` (inspect only).
- Availability probes on login (see below) — these are **not** jobs.
- `tmux capture-pane` / list sessions; send commands into an **existing**
  GPU pane.

### Requires explicit user confirmation in-chat

- `bash scripts/compute/slurm/attach_or_alloc.sh` when it would start a new alloc.
- Extra GPU jobs for “quick” pytest / ruff / mypy / CUDA smoke when no
  reusable shell exists (prefer asking for one long alloc, or login-only
  x86-safe tools).

### Still forbidden

- One Slurm job per run, replay, variant, key, verification, or retry. Queue the
  whole batch inside one long job (up to the partition limit) that runs its items
  in sequence, or inside one persistent supervisor. Submit a new job only after the
  previous one has ended and the new work is a separate resource request, and
  never to re-run a check that a running job already performs.
- Any loop/burst that submits short Slurm jobs or steps, including one `srun`
  per variant, retry, test, or monitor. A task expected to take under 120s must
  run as an ordinary command inside an already-running allocation; it must not
  create a new job or step.
- Launching an experiment run worker through a separate Slurm step for every variant
  when a persistent supervisor or direct child process can run it inside the
  existing allocation. Pack workers into the fewest long-lived steps required
  for GPU binding; do not turn each queue poll or retry into a step.
- **Experiment run worker dispatch:** `experiment_run_controller.py --worker-nodes ...`
  constructs one `srun --overlap` command per worker. It is allowed only when
  the allocation starts one persistent `experiment_run_worker_dispatch.py --manager`
  on each node and prepends `scripts/compute/slurm/worker_bin` to `PATH`, so
  each worker request is handled as a direct child process rather than a Slurm
  step. The GH200 supervisor must pass through
  `experiment_run_srun_gh200_guard.sh`; direct controller invocation without the
  managers and shim is forbidden. Before any experiment run, inspect the launch
  topology and confirm there is one long-lived manager per node, no per-worker
  `srun` steps, and no short-step retry fan-out.
- Rapid automatic retry after a worker exits early. Preserve its log, let the
  supervisor record the failure, inspect the cause, then resume through the
  experiment run controller only after confirming that the retry is a sustained run.
- Parallel one-off benchmark jobs on multiple nodes for work that fits the
  current allocation. Prefer one allocation, one sampler, and a fixed benchmark
  window long enough to include warm-up and steady-state throughput.
- Any use of `scancel`, including job-specific cancellation and `REPLACE=1`.
- Experiment run launchers and supervisors must not call `scancel` automatically on
  rollover, successful completion, retry, or shutdown. They must preserve the
  current allocation and its evidence. If an allocation is unavailable after
  the one-minute limit, stop that request and do not automatically resubmit the
  same shape; inspect alternatives and current per-node resources first.
- Using `srun` for login-node checks (`ls`, log tails, plain `grep`).
- GPU count limits are **partition and workload specific**, not global. Follow
  the per-family caps in the table below; check Slurm availability and account
  limits before each request. For the current research experiment run, the user has set
  a hard aggregate cap of **2 GH200 GPUs total across all active allocations**
  and **2 per allocation request**. Count GPUs across jobs and nodes, including
  pending jobs that could overlap. For example, requesting 1 GH200 on gpuarm1
  plus 2 on gpuarm2 (or 2 on gpuarm1 plus 1 on gpuarm2) is forbidden because
  the combined total is 3. Prefer one GH200 per node across two nodes; if that
  shape is unavailable, two GH200s on one eligible node are allowed within the
  same aggregate cap. This cap
  does not apply to V100 or other GPU families.
- Before any GH200 request, inspect all active and pending experiment run jobs with
  `squeue` and `scontrol show job`. Never request more than 2 GH200 in one job,
  combine allocations to run more than 2 simultaneously, or request a 2-GH200
  allocation on one node plus any additional GH200 on another. A dependency
  prevents overlap but does not itself authorize follow-on GPU time. Do not
  queue a successor for the same task when one allocation is sufficient; ask
  the user before requesting another allocation if the first cannot finish.
  Do not create multiple
  pending successors or submit an unchained overlapping request. Confirm the
  dependency and aggregate requested GRES in `scontrol show job`; no more than
  2 GH200s may be allocated concurrently.


## Reuse (when a GPU shell already exists)

1. Confirm via `status.sh` / `find_gpu_session.sh`.
2. `tmux send-keys` into that pane; activate the **arch-matching** venv only
   **inside** the GPU bash.
3. Run train/eval/tests there. Leave the shell open when finished.


## Login node vs GPU

Login-node SSH: `ls`, `cat`, `tmux capture-pane`, `squeue`, `sinfo`, edits,
`grep`, log tails, inspect-only `scripts/compute/slurm/*.sh`.

Never `source` the wrong-arch venv on login (`.venv-arm` is aarch64-only). Use
`scripts/compute/slurm/activate_venv.sh` only inside the GPU bash.

Use a suitable existing GPU-node allocation for research computation whenever the
workload can use a GPU. Training, evaluation, feature construction, and similar
memory/CPU-intensive work must never run directly on the normal x86 login host
or in login tmux. For CPU-only work, inspect a candidate CPU node's live CPU and
host-RAM inventory, obtain any required approval, and run one substantive
bounded `srun` from a named persistent login tmux session requesting enough
CPUs and RAM, with `--time=12:00:00` (see the CPU allocation rule above). Execute the workload inside that CPU-node allocation; login tmux
is only the launch/monitor shell. Preserve logs and outputs on scratch.

Full repository test runs, coverage collection, mutation testing, and other
multi-minute CPU validation must run inside a CPU-node Slurm allocation, not on
the login host. Prefer one allocation and run the complete selected test command
as a direct process in its allocation shell; do not create one Slurm step per
test file or worker. A focused check expected to finish within 120 seconds may
run on login only when it is demonstrably lightweight and the active workflow
permits it. Record the allocation, command, and test summary in the task log.

### Persistent tmux session cleanup

Review `tmux list-sessions` at task start or finish when the session list has
grown. Before retiring a session, inspect every pane's process tree and current
Slurm jobs; a shell prompt alone does not prove that its allocation or task is
finished. Keep sessions with running commands, active allocations, or uncertain
ownership. Retire only sessions whose panes are idle and have no child processes
or associated live jobs. Capture useful terminal output to the owning role's
ignored `logs/agents/<role_name>/` directory before retiring it. Reuse a suitable
existing session for new work, and preserve the session running the current task.

