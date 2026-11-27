# Blocker inventory (main-native, 2026-11-27)

Generated from work_package_ledger.json on 2026-11-27 (head 27e470a2 or later; regenerate after any ledger change). Do not edit by hand; regenerate from the ledger.

Packages: 35. accepted 5, partial 13, blocked 17, rejected 0, not applicable 0.

Every package that is not accepted, with its exact remaining need from the ledger. A package is blocked only where its step needs an owner approval, a Slurm allocation, captured external data, or a production or scientific gate.


## blocked

| Package | Gate | Remaining need (authorization_or_resource) |
|---|---|---|
| PERFORMANCE-BASELINE | BENCH | Needs a benchmark allocation (GPU for learner workloads) and a frozen train-only workload; depends on SEMANTIC-ORACLE. |
| NATIVE-TOOLCHAIN | OFFLINE | Slurm CPU allocation on a GH200 aarch64 node for the wheel build (one srun) |
| DATA-SCHEMAS | OFFLINE | ALLOCATION: entry item 1: full pre-2026 tick reconciliation ; DATA: entry item 2: US100.cash and US500.cash session calendars ; DATA: entry item 3: instrument registry export ; OWNER: entry item 4: trading-role decision on bar-derived quotes ; OWNER: entry item 6: duplicate and source-revision policy |
| DATA-INGESTION | OFFLINE/BENCH | DATA: the full pre-2026 source CSV set, for full CSV-to-Parquet parity and full-scale cold and warm I/O and RAM. Nothing else is outstanding for DATA-INGESTION. |
| FEATURE-KERNELS | OFFLINE/BENCH | ALLOCATION: ledger row: full pre-2026 window run not executed ; ALLOCATION: ledger row: native default promotion needs verified qrl_native and reproducible wheel ; OWNER: ledger row: zigzag and default-backend decisions |
| ROLLOUT-BUFFERS | OFFLINE/BENCH | ALLOCATION: entry item 2: throughput, memory and pinned vs pageable transfer on GH200 ; OWNER: entry item 1: not wired into PPO or SAC collectors ; OWNER: entry item 5: zero-copy CPU-array-to-tensor path |
| LEARNER-OPTIMIZATION | OFFLINE/BENCH | Needs GPU allocations (MI210 or GH200) for timed runs; owner approval for any GPU hours beyond the default single-GPU task. |
| RESOURCE-RUNTIME | OFFLINE/BENCH | ALLOCATION: entry O1: live inventory and real signal path ; ALLOCATION: entry O2: launch topology and sacct step count ; ALLOCATION: entry O3: thread-count sweep, p95 usage, NUMA and GH200 placement ; ALLOCATION: entry R2c: memory.current includes reclaimable page cache ; ALLOCATION: entry R8b: per-request scratch bandwidth not modelled ; OWNER: entry R1: shim waits with no deadline ; OWNER: entry R2b: runner does not export EXPERIMENT_RUN_WORKER_MEMORY_BYTES |
| EXECUTION-DAG | OFFLINE | ALLOCATION: decision prose B7: writer lock on shared scratch ; ALLOCATION: entry B1c: end-to-end offline adapter run on GH200 ; ALLOCATION: entry B2: real probe and heartbeat (sacct) ; ALLOCATION: entry B3: live capacity from read_inventory() ; OWNER: entry B1-live: switch execution main to TaskController ; OWNER: entry B4: cache identity verifies ARTIFACT-STORE manifests and DATA-SCHEMAS fingerprint ; OWNER: entry B5: ScientificOutcome mapping to evaluation outcome records ; OWNER: entry B6: transient-I/O classification for retries |
| ARTIFACT-STORE | OFFLINE | ALLOCATION: entry item 6: stage-local-then-verify before allocation exit ; DATA: entry item 10: no-evidence-loss audit on real trees ; OWNER: entry item 3: typed attempt and run manifest schema ; OWNER: entry item 4: checkpoint manifest and safetensors ; OWNER: entry item 5: unsafe pickle in learning/rl/resume.py ; OWNER: entry item 7: storage backend interface ; OWNER: entry item 8: typed retention classes ; OWNER: entry item 9b: durable checkpoint validation |
| EVALUATION-ENGINE | OFFLINE/BENCH | ALLOCATION: entry item 11: benchmark of the evidence path ; OWNER: entry item 2b: rollout ledgers, inference reference, external comparator ; OWNER: entry item 3: decision, order, fill, risk and exit-reason tables in schema v1 ; OWNER: entry item 6: execution cost, latency and ambiguity stress variants ; OWNER: entry item 7: DuckDB or Polars aggregation equivalence |
| INTEGRATED-BENCHMARK | BENCH | Needs benchmark allocations and owner approval for the timed 2M-transition runs, after all upstream packages. |
| SCIENTIFIC-RELEASE | OFFLINE | Owner authorization and frozen design for any 20M campaign; not started. |
| LIVE-CONTRACT | PRODUCTION | Owner approval to start production work; paper and mock mode only; no broker connection. |
| PRODUCTION-CONTROL-PLANE | PRODUCTION | Owner approval to start production work; depends on RESULT-REGISTRY and LIVE-CONTRACT. |
| OPERABILITY | PRODUCTION | Owner approval to start production work; depends on LIVE-CONTRACT and PRODUCTION-CONTROL-PLANE. |
| FINAL-PRODUCT-APPLICATION | PRODUCT | Owner approval for the product gate and a qualified offline engine. |

## partial

| Package | Gate | Remaining need (authorization_or_resource) |
|---|---|---|
| ENGINE-REUSE-TRIAL | OFFLINE/BENCH | Item (4) needs the owner approval named in its owner_need. Items 1 and 2 need one CPU Slurm allocation through the resource operator. Nothing was installed, pushed, opened as a PR or merged. No network was used. |
| DATA-QUERY | OFFLINE/BENCH | Offline. Flock probe ran two small Python processes on the login host; no srun, sbatch, scancel or heavy compute. Full-tree mypy and ruff were run as required by the commit rules. |
| CAUSAL-FEATURE-GRAPH | OFFLINE | none for the offline items; item (9d) and the new session-gate item need an owner decision (FVG retest timestamp z-score values; causal min_bars_per_session). No allocation. |
| NATIVE-DOMAIN | OFFLINE | Offline only. Owner decision needed for the two OWNER rows above. |
| NATIVE-EXECUTION | OFFLINE | Offline only: local fixtures, no network, no market-data read beyond the committed example, no srun, sbatch or scancel. Item 12 benchmark remains ALLOCATION (not run). |
| NATIVE-DECISIONING | OFFLINE | Offline only. No srun, sbatch, scancel, GPU or market-data read beyond the local fixtures. Benchmarks (items 4, 11) remain ALLOCATION. |
| NATIVE-ENVIRONMENT | OFFLINE/BENCH | None for the offline items closed here. Items 1, 3, 4 need owner decisions listed in blocker. Item 9 needs one bounded Slurm CPU allocation via the resource operator. |
| BATCHED-ENVIRONMENT | OFFLINE/BENCH | Blockers 1, 2, 3 (CPU set part) and 8b need a bounded CPU Slurm allocation through the resource operator (no srun, sbatch or scancel by this stream). Blocker 3 (affinity crate) and blocker 4 (rust-numpy) need owner approval for a registry fetch; no network was used. The OWNER decision on the event archive needs no resource. Nothing was pushed, opened as a PR, merged or committed to main or main-native. |
| LEARNER-CONTRACT | OFFLINE | Offline CPU only. No srun, sbatch or scancel. No GPU, checkpoint or market-data read. No change to PPO or SAC behaviour, default algorithm, checkpoint format or action schema. |
| EXPERIMENT-CATALOG | OFFLINE | Offline only. No training, no srun, sbatch, salloc or scancel. Behaviour change: pre-wave interrupted attempts restart (OWNER item above). |
| RESULT-REGISTRY | OFFLINE | Offline only for items 1, 2 and 6. Items 1b, 3, 4 and 5 need the owners named above. Item 7 needs one bounded allocation through the resource operator. |
| RESEARCH-STATISTICS | OFFLINE | Offline only. No data read, no run, no 2026 reporting period selection. Item 8 still needs one bounded allocation through the resource operator. |
| EVIDENCE-GENERATION | OFFLINE | Items 1 and 3 need production qrl.evidence_manifest.v1 manifests from an owner-named run. Item 2b needs the lead's format decision. |

## Rust gates on the integrated tree (not a package blocker)

clippy and cargo test cannot link on the spool node pht53 (no C linker). Exact need: one CPU allocation on a node with cc or gcc, through the resource operator, or an explicit owner override to run on the login host.
