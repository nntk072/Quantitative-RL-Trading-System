# Benchmark comparison

Generated from work_package_ledger.json on 2026-11-27 (head 27e470a2 or later; regenerate after any ledger change). Do not edit by hand; regenerate from the ledger.

Status: NOT RUN for any benchmark gate. Nothing in this file is a speedup, throughput or memory claim unless it cites a ledger row.

Packages: 35. accepted 5, partial 13, blocked 17, rejected 0, not applicable 0.

Packages gated on a benchmark, with their status:
- PERFORMANCE-BASELINE: blocked (gate BENCH). Needs a benchmark allocation (GPU for learner workloads) and a frozen train-only workload; depends on SEMANTIC-ORACLE.
- PERFORMANCE-POLICY: accepted (gate BENCH). none for the offline policy (lead sign-off recorded in promotion_matrix.md). Threshold calibration and every candidate decision need PERFORMANCE-BASELINE measurements: one GH200 allocation, which needs explicit user auth
- ENGINE-REUSE-TRIAL: partial (gate OFFLINE/BENCH). Item (4) needs the owner approval named in its owner_need. Items 1 and 2 need one CPU Slurm allocation through the resource operator. Nothing was installed, pushed, opened as a PR or merged. No network was used.
- DATA-INGESTION: blocked (gate OFFLINE/BENCH). DATA: the full pre-2026 source CSV set, for full CSV-to-Parquet parity and full-scale cold and warm I/O and RAM. Nothing else is outstanding for DATA-INGESTION.
- DATA-QUERY: partial (gate OFFLINE/BENCH). Offline. Flock probe ran two small Python processes on the login host; no srun, sbatch, scancel or heavy compute. Full-tree mypy and ruff were run as required by the commit rules.
- FEATURE-KERNELS: blocked (gate OFFLINE/BENCH). ALLOCATION: ledger row: full pre-2026 window run not executed ; ALLOCATION: ledger row: native default promotion needs verified qrl_native and reproducible wheel ; OWNER: ledger row: zigzag and default-backend decisions
- SHARED-DATA-ABI: accepted (gate OFFLINE/BENCH). none: accepted; the 1/2/4/8 memory scaling ran in operator allocation 21884904 (both data sources exit 0). Steady tree PSS at 8 envs: frames 11540 MiB, bundle 9033 MiB; per-worker PSS about 449 vs 96 MiB; per-env pickled
- NATIVE-ENVIRONMENT: partial (gate OFFLINE/BENCH). None for the offline items closed here. Items 1, 3, 4 need owner decisions listed in blocker. Item 9 needs one bounded Slurm CPU allocation via the resource operator.
- BATCHED-ENVIRONMENT: partial (gate OFFLINE/BENCH). Blockers 1, 2, 3 (CPU set part) and 8b need a bounded CPU Slurm allocation through the resource operator (no srun, sbatch or scancel by this stream). Blocker 3 (affinity crate) and blocker 4 (rust-numpy) need owner appro
- ROLLOUT-BUFFERS: blocked (gate OFFLINE/BENCH). ALLOCATION: entry item 2: throughput, memory and pinned vs pageable transfer on GH200 ; OWNER: entry item 1: not wired into PPO or SAC collectors ; OWNER: entry item 5: zero-copy CPU-array-to-tensor path
- LEARNER-OPTIMIZATION: blocked (gate OFFLINE/BENCH). Needs GPU allocations (MI210 or GH200) for timed runs; owner approval for any GPU hours beyond the default single-GPU task.
- RESOURCE-RUNTIME: blocked (gate OFFLINE/BENCH). ALLOCATION: entry O1: live inventory and real signal path ; ALLOCATION: entry O2: launch topology and sacct step count ; ALLOCATION: entry O3: thread-count sweep, p95 usage, NUMA and GH200 placement ; ALLOCATION: entry R
- EVALUATION-ENGINE: blocked (gate OFFLINE/BENCH). ALLOCATION: entry item 11: benchmark of the evidence path ; OWNER: entry item 2b: rollout ledgers, inference reference, external comparator ; OWNER: entry item 3: decision, order, fill, risk and exit-reason tables in sch
- INTEGRATED-BENCHMARK: blocked (gate BENCH). Needs benchmark allocations and owner approval for the timed 2M-transition runs, after all upstream packages.

Measured results that exist are in the ledger rows of the accepted packages, not here. SHARED-DATA-ABI carries its memory-scaling numbers (operator allocation 21884904). PERFORMANCE-POLICY is accepted for its offline policy only; no candidate has been timed.
