# Plan addendum 01: scope, measurement acceptance and decided items

Status: amendment to `ARCHITECTURE_MODERNIZATION_PLAN.md` (2026-11-25). The original plan is unchanged.
Decision references point to `logs/agents/architect/2026-12-03_goal/DECISIONS.md` (gitignored, local).

## 1. Measurement acceptance (replaces "sustained" wording)

A measurement item is accepted by one bounded run inside a Slurm allocation, not by a sustained soak:

- One allocation, one process or one step, with at least 60 minutes of sampled series where the item is about time-varying behaviour (memory, state).
- One complete pass for one-shot items (inventory read, stage-then-verify, heartbeat sample).
- No repeated allocations or multi-hour runs unless the item names a soak explicitly (BATCHED-ENVIRONMENT item 2 is the only one that does).
- Counts and timings are recorded with the allocation ID and host; no market values.

Items affected: RESOURCE-RUNTIME (per-task working set, R2c), EXECUTION-DAG (B2 heartbeat, B3 inventory), ARTIFACT-STORE (item 6 stage-then-verify).

## 2. CPU-only remaining work (in scope now)

| Package | Remaining CPU item | Acceptance under this addendum |
|---|---|---|
| RESOURCE-RUNTIME | Per-task working set over a 60-minute sampled run | One allocation, 60-minute series (in progress: job 22067819) |
| EXECUTION-DAG | B2 heartbeat, B3 inventory | Covered by the same allocation series |
| ARTIFACT-STORE | Item 6 stage-then-verify | One complete pass on the allocation (done once; recorded) |
| ENGINE-REUSE-TRIAL | Nautilus parity re-run | Done: 8 scenarios, 390 of 390 steps identical (decision 38). Install provenance still needs owner confirmation |
| NATIVE-DECISIONING | Rust session-clock port reading `ny_tz_transitions_v1.json` | Code and fixture-equality tests; not started |
| EXPERIMENT-CATALOG | Legacy design-identity rule | Done: 38 legacy names keep pre-B1 IDs; regression tests pass (decision 45; 146 tests) |

## 3. Owner decisions already recorded (do not re-ask)

- Session calendar: `config/ny_session_schedule.csv` (decision 19, provider confirmation still open).
- Time-zone table: recorded tzdata transitions (decision 20).
- Query path: DuckDB read path (decision 21; supersedes decision 12).
- Calendar, registry and kernel defaults: no default changes (decisions 23, 34, 46).
- Production: paper and mock scope only; no broker (decision 47).
- SCIENTIFIC-RELEASE 20M campaign: not authorized this round (decision 48).
- Control plane: schema applied to PostgreSQL, exercised (decision 49). Monitoring: stdlib endpoint, no Prometheus or Grafana (decision 50).

## 4. GPU-gated (out of scope for the CPU plan)

- NATIVE-TOOLCHAIN: aarch64 wheel build on a GH200 node.
- BATCHED-ENVIRONMENT item 8b: cross-platform build on an aarch64 host.
- LEARNER-CONTRACT: CUDA device-side guard.
- ROLLOUT-BUFFERS, LEARNER-OPTIMIZATION, PERFORMANCE-BASELINE: GPU timing runs.
- RESOURCE-RUNTIME item O3: thread sweep and NUMA placement on GH200.
- EXECUTION-DAG item B1c: end-to-end run on a GH200 allocation.
- INTEGRATED-BENCHMARK: timed 2M-transition runs.

## 5. Ledger

Package statuses in `work_package_ledger.json` are not changed by this addendum. A package moves to accepted only when every acceptance item in its section has evidence under the rules above.
