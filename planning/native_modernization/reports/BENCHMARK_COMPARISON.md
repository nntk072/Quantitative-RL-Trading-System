# Benchmark comparison

## Current head 2f3daa12 (2026-12-02)

No benchmark was run on this head. The timing statements below come from earlier ledger rows on earlier heads. A new benchmark needs an allocation through the resource operator (see BLOCKER_INVENTORY.md).


Generated from work_package_ledger.json on 2026-11-27 (head 27e470a2 or later; regenerate after any ledger change). Do not edit by hand; regenerate from the ledger.

Status: NOT RUN for any benchmark gate. Nothing in this file is a speedup, throughput or memory claim unless it cites a ledger row.

Packages: 35. accepted 5, partial 0, blocked 30, rejected 0, not applicable 0.

Packages gated on a benchmark, with their status:
- PERFORMANCE-BASELINE: blocked (gate BENCH). Needs a benchmark allocation (GPU for learner workloads) and a frozen train-only workload; depends on SEMANTIC-ORACLE.
- PERFORMANCE-POLICY: accepted (gate BENCH). none for the offline policy (lead sign-off recorded in promotion_matrix.md). Threshold calibration and every candidate decision need PERFORMANCE-BASELINE measurements: one GH200 allocation, which needs explicit user auth
- ENGINE-REUSE-TRIAL: blocked (gate OFFLINE/BENCH). OWNER (4) Nautilus stepped multi-lane batching parity (N lanes in one engine, fed in global time order): approval to install nautilus_trader into .venv-x86 for a parity comparison; ALLOCATION 1. BENCH benchmark leg (stag
- DATA-INGESTION: blocked (gate OFFLINE/BENCH). DATA: the full pre-2026 source CSV set, for full CSV-to-Parquet parity and full-scale cold and warm I/O and RAM. Nothing else is outstanding for DATA-INGESTION.
- DATA-QUERY: blocked (gate OFFLINE/BENCH). ALLOCATION 4: Benchmark of Polars scan vs DuckDB vs current path. Not run. Proposed: batch-skl, 8 CPUs, 1 h, via the operator spool. Blocks the benchmark acceptance criterion and therefore accepted status.; OWNER 5: duck
- FEATURE-KERNELS: blocked (gate OFFLINE/BENCH). ALLOCATION: ledger row: full pre-2026 window run not executed ; ALLOCATION: ledger row: native default promotion needs verified qrl_native and reproducible wheel ; OWNER: ledger row: zigzag and default-backend decisions
- SHARED-DATA-ABI: accepted (gate OFFLINE/BENCH). none: accepted; the 1/2/4/8 memory scaling ran in operator allocation 21884904 (both data sources exit 0). Steady tree PSS at 8 envs: frames 11540 MiB, bundle 9033 MiB; per-worker PSS about 449 vs 96 MiB; per-env pickled
- NATIVE-ENVIRONMENT: blocked (gate OFFLINE/BENCH). OWNER 1: Decide the unit model (lot step and tick conversion and rounding), the sizing reference price, the structure-column ABI in Dataset, and whether repeated-payout sizing is in scope.; OWNER 3: Decide survival-mode 
- BATCHED-ENVIRONMENT: blocked (gate OFFLINE/BENCH). ALLOCATION 1. Throughput and thread-count sweep (batch sizes 1, 8, 64, 512; thread counts 1, 2, 4, 8, allocated): one bounded CPU-only Slurm allocation on the Triton CPU partition requested through the resource operator 
- ROLLOUT-BUFFERS: blocked (gate OFFLINE/BENCH). ALLOCATION: entry item 2: throughput, memory and pinned vs pageable transfer on GH200 ; OWNER: entry item 1: not wired into PPO or SAC collectors ; OWNER: entry item 5: zero-copy CPU-array-to-tensor path
- LEARNER-OPTIMIZATION: blocked (gate OFFLINE/BENCH). Needs GPU allocations (MI210 or GH200) for timed runs; owner approval for any GPU hours beyond the default single-GPU task.
- RESOURCE-RUNTIME: blocked (gate OFFLINE/BENCH). ALLOCATION: entry O1: live inventory and real signal path ; ALLOCATION: entry O2: launch topology and sacct step count ; ALLOCATION: entry O3: thread-count sweep, p95 usage, NUMA and GH200 placement ; ALLOCATION: entry R
- EVALUATION-ENGINE: blocked (gate OFFLINE/BENCH). ALLOCATION: entry item 11: benchmark of the evidence path ; OWNER: entry item 2b: rollout ledgers, inference reference, external comparator ; OWNER: entry item 3: decision, order, fill, risk and exit-reason tables in sch
- INTEGRATED-BENCHMARK: blocked (gate BENCH). Needs benchmark allocations and owner approval for the timed 2M-transition runs, after all upstream packages.

Measured results that exist are in the ledger rows of the accepted packages, not here. SHARED-DATA-ABI carries its memory-scaling numbers (operator allocation 21884904). PERFORMANCE-POLICY is accepted for its offline policy only; no candidate has been timed.
