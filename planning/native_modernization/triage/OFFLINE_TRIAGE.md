# Offline triage of the 21 partial native-modernization packages

Base: `main-native` at 301e60ea. Scope: every open item of each `partial` row in `work_package_ledger.json`.
Sources per package: the ledger row, `ledger_entries/<ID>.json` where it exists, the plan section in `ARCHITECTURE_MODERNIZATION_PLAN.md`, and the goal log `logs/agents/architect/2026-11-26_goal/DECISIONS.md`.

Classes (one per item):

- **OFFLINE**: testable on the login host with no external input. The module is named in the table.
- **OWNER**: needs an owner approval or decision (dependency declaration, production or scientific gate, trading-role semantics, live-path edit, schema or policy choice).
- **ALLOCATION**: needs a Slurm allocation through the resource operator. Partition, CPUs or GPUs and time are given; sizes marked *proposed* are not in the ledger.
- **DATA**: needs captured external data that is not in the repository.
- **DECIDED**: already answered by a recorded lead decision (quoted in the reason).

Packages without a ledger entry file (items come from the ledger row only): DATA-SCHEMAS, DATA-INGESTION, FEATURE-KERNELS, NATIVE-DOMAIN, LEARNER-CONTRACT.

## Summary by package

| Package | OFFLINE | OWNER | ALLOCATION | DATA | DECIDED | Total |
|---|---:|---:|---:|---:|---:|---:|
| ENGINE-REUSE-TRIAL | 2 | 5 | 2 | 1 | 0 | 10 |
| DATA-SCHEMAS | 2 | 2 | 1 | 2 | 0 | 7 |
| DATA-INGESTION | 1 | 0 | 1 | 0 | 0 | 2 |
| DATA-QUERY | 6 | 1 | 1 | 0 | 0 | 8 |
| CAUSAL-FEATURE-GRAPH | 6 | 0 | 2 | 0 | 0 | 8 |
| FEATURE-KERNELS | 0 | 2 | 1 | 0 | 0 | 3 |
| NATIVE-DOMAIN | 1 | 2 | 0 | 0 | 0 | 3 |
| NATIVE-EXECUTION | 6 | 3 | 1 | 2 | 1 | 13 |
| NATIVE-DECISIONING | 7 | 2 | 2 | 0 | 0 | 11 |
| NATIVE-ENVIRONMENT | 9 | 0 | 1 | 0 | 1 | 11 |
| BATCHED-ENVIRONMENT | 4 | 2 | 3 | 0 | 1 | 10 |
| LEARNER-CONTRACT | 1 | 3 | 1 | 0 | 0 | 5 |
| ROLLOUT-BUFFERS | 3 | 2 | 1 | 0 | 0 | 6 |
| RESOURCE-RUNTIME | 2 | 2 | 5 | 0 | 0 | 9 |
| EXECUTION-DAG | 2 | 3 | 3 | 0 | 1 | 9 |
| EXPERIMENT-CATALOG | 1 | 4 | 0 | 0 | 0 | 5 |
| ARTIFACT-STORE | 3 | 6 | 1 | 1 | 0 | 11 |
| RESULT-REGISTRY | 3 | 3 | 1 | 0 | 0 | 7 |
| EVALUATION-ENGINE | 7 | 4 | 1 | 0 | 1 | 13 |
| RESEARCH-STATISTICS | 0 | 7 | 1 | 0 | 2 | 10 |
| EVIDENCE-GENERATION | 1 | 2 | 0 | 0 | 0 | 3 |
| **Total** | **67** | **55** | **29** | **6** | **7** | **164** |

## Items by package

### ENGINE-REUSE-TRIAL

Source: ledger entry file.

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| 1 | BENCH timing leg (reps 20, batch 1 to 32) | ALLOCATION | CPU node, 1 task, 8 CPUs, 16 GiB, 60 min (ledger). Partition batch-skl (used in prior runs). Request via resource operator. |
| 2 | PERFORMANCE-BASELINE dependency | ALLOCATION | Needs item 1 allocation plus a frozen train-only workload (ledger). Upstream blocked. |
| 3 | Stable Nautilus 1.x not installable here | OWNER | Needs glibc 2.35+ host or clang. Conflicts with the manylinux_2_34 baseline in DECISIONS 2026-11-26 (manylinux). Owner picks toolchain. |
| 4 | Nautilus stepped multi-lane batching | OFFLINE | Touches: `planning/native_modernization/engine_reuse (phase scheduler)`. Feed lane quotes in global time order. Probe P7 fails today. |
| 5 | Native Rust port of minimal engine | OFFLINE | Touches: `native/ workspace (new engine crate)`. Offline port. NATIVE-TOOLCHAIN offline part is delivered, so dependency rule applies (DECISIONS 2026-11-26 dependency rule). |
| 6 | Breach-liquidation branch unreachable | OWNER | Owner decides: keep as defensive path or remove. |
| 7 | SimulationBackend not in repository | OWNER | Adoption in simulation/ is an owner decision. Recorded as open in DECISIONS 2026-11-26 (engine decision). |
| 8 | Explicit tape support for TradingEnv | OWNER | New action path in simulation/environment needs owner decision. Recorded as open in DECISIONS 2026-11-26 (engine decision). |
| 9 | Backtrader or LEAN as second comparator | OWNER | Owner decides whether Backtrader runs as second comparator. LEAN not installed. |
| 10 | Captured broker quotes for CFD parity | DATA | No captured broker quotes in repo. Fixtures are synthetic. Owner must supply quotes. |

### DATA-SCHEMAS

Source: ledger row only (no entry file).

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| 1 | Pre-2026 tick reconciliation (about 56M rows) | ALLOCATION | Bounded CPU srun is allowed (DECISIONS 2026-11-26 DATA-SCHEMAS (a)). Proposed: batch-skl, 8 CPUs, 2 h. Pre-2026 rows only. |
| 2 | US100.cash and US500.cash session calendars | DATA | Authoritative session calendars are not in repo. Owner or provider export needed. |
| 3 | Instrument registry export (US100.cash, US500.cash) | DATA | Not in repo. Owner or provider export needed. |
| 4 | Untagged CostModel.bar_quote | OWNER | Trading-owner-role decision on tagging bar-derived quotes (DECISIONS 2026-11-26 DATA-SCHEMAS (d), open defect). |
| 5 | Normalized-event schema not frozen | OFFLINE | Touches: `market_data/arrow_schemas.py`. Freeze schema and validators. NATIVE-EXECUTION item 4 waits on it. Open in DECISIONS 2026-11-26 DATA-SCHEMAS entry, not in ledger blocker. |
| 6 | Source-revision and correction policy | OWNER | Policy decision; plan requires an explicit duplicate and correction policy. Open in DECISIONS 2026-11-26 DATA-SCHEMAS entry, not in ledger blocker. |
| 7 | Schema migration (backward-readable or explicit migration) | OFFLINE | Touches: `market_data/arrow_schemas.py and tests/unit/market_data`. Versioned schemas and migration tests. Open in DECISIONS 2026-11-26 DATA-SCHEMAS entry, not in ledger blocker. |

### DATA-INGESTION

Source: ledger row only (no entry file).

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| 1 | Acceptance tests not recorded | OFFLINE | Touches: `market_data/ (ingestion loader and CLI); tests/unit/market_data`. Run and record tests on fixtures. No network. |
| 2 | I/O benchmark for offline part (cold/warm I/O, RAM) | ALLOCATION | Ledger says none, but a benchmark is heavy work the login-host rule forbids. Proposed: batch-skl, 8 CPUs, 1 h, via operator. |

### DATA-QUERY

Source: ledger entry file.

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| 1 | Quote-quality view has no quote partitions | OFFLINE | Touches: `market_data/dataset_sql.py and quote publisher in market_data/`. DATA-INGESTION publishes bars only. Build publisher and view on fixtures. Full-window run needs DATA-SCHEMAS item 1. |
| 2 | Feature-coverage view has no feature-row publisher | OFFLINE | Touches: `market_data/dataset_sql.py and feature-row publisher`. Build publisher and view on fixtures. |
| 3 | Ledger and run-metrics views | OFFLINE | Touches: `market_data/dataset_sql.py`. Needs ARTIFACT-STORE and RESULT-REGISTRY offline items first (package order only). |
| 4 | Benchmark Polars scan vs DuckDB vs current path | ALLOCATION | Proposed: batch-skl, 8 CPUs, 1 h, via operator spool. |
| 5 | duckdb not declared in dependency files | OWNER | Owner approval to declare duckdb 2.0.1 in pyproject.toml, requirements.txt and uv.lock. DECISIONS 2026-11-26 (DATA-QUERY round 2): not declared until approved. |
| 6 | public_api --check fails (native_abi.py:154 docstring) | OFFLINE | Touches: `market_data/native_abi.py docstrings; docs/reference/public_api.*`. Docstring-only fix and API doc regeneration. File belongs to SHARED-DATA-ABI (accepted); edit is docstring only. |
| 7 | Advisory flock not verified on Lustre | OFFLINE | Touches: `market_data/dataset_sql.py (writer_lock)`. Light two-process flock check under /scratch/work from login host. No allocation (same as EXECUTION-DAG B7). |
| 8 | research_tools CLI exposes only Arrow views | OFFLINE | Touches: `research_tools/ CLI`. Add DuckDB views to the CLI. |

### CAUSAL-FEATURE-GRAPH

Source: ledger entry file.

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| 3 | Content-addressed node output store missing | OFFLINE | Touches: `features/pipeline/feature_matrix_builder.py, feature_graph.py`. Split families into node functions; store keyed by node content hash. |
| 4 | Bounded parallel branch execution missing | OFFLINE | Touches: `features/pipeline/`. Needs item 3 first. Shared-frame builder has no independent branches. |
| 5 | Streaming kernels only for EMA and ATR | OFFLINE | Touches: `features/technical/streaming.py`. Incremental kernel per family (window indicators, swing/structure, HTF) with min_periods and warm-up. |
| 7 | Batch-vs-streaming equivalence only for EMA and ATR | OFFLINE | Touches: `tests/unit/features`. Equivalence tests per kernel. Closes with item 5. |
| 9 | Undeclared off-by-default blocks (PO3, FVG, SMT, order blocks, sweeps, PD, ctx, candidate geometry, session OHLC) | OFFLINE | Touches: `features/pipeline/feature_registry.py`. Declared schema plus fixture-verified test for each block. |
| 11 | Any cfg.features change rebuilds whole matrix | OFFLINE | Touches: `features/pipeline/`. Per-node reuse. Needs item 3. |
| 12 | Real-usage feature build on full pre-2026 window (DECISIONS real-usage rule) | ALLOCATION | srun on target node class, CPU batch-skl, proposed 8 CPUs. Record job id per DECISIONS 2026-11-26 real-usage rule. |
| 13 | Frozen evidence using prev_day_* must be rerun | ALLOCATION | prev_day fix is ratified (DECISIONS 2026-11-26). Rerun is CPU work via operator before reporting as current. |

### FEATURE-KERNELS

Source: ledger row only (no entry file).

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| 1 | Full pre-2026 window check not run | ALLOCATION | CPU batch-skl; CPUs and time not recorded (proposed 8 CPUs). Owner runs from tmux qrl-feature-kernels-cpu (DECISIONS 2026-11-26 wave 1 results). |
| 2 | Zigzag and default-backend decisions open | OWNER | Owner decides after item 1 result (DECISIONS 2026-11-26 wave 1 results: stay open). |
| 3 | Native default promotion | OWNER | Production default gate. Needs verified qrl_native and reproducible wheel; x86 wheel exists (DECISIONS manylinux decision). |

### NATIVE-DOMAIN

Source: ledger row only (no entry file).

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| 1 | Property tests and differential traces not recorded | OFFLINE | Touches: `native/domain tests; native/python/tests/test_position_parity.py`. cargo test runs offline. Add property and differential tests. |
| 2 | DailyLossGuard doc vs latch-first behaviour | OWNER | Risk-contract wording. DECISIONS 2026-11-26 NATIVE-DOMAIN defects (1) recommends a doc fix; owner confirms. Breach-at-floor rule (DECISIONS 2026-11-26) applies. |
| 3 | remaining_daily_capacity OverflowError on deep breach | OWNER | Contract decision: zero or error on deep breach (DECISIONS 2026-11-26 NATIVE-DOMAIN defects (2)). Reproducer recorded. |

### NATIVE-EXECUTION

Source: ledger entry file.

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| 1 | End-to-end equivalence with event_driven_backtest.py | OFFLINE | Touches: `simulation/backtest/event_driven_backtest.py vs native/execution oracle`. Needs feature rows and decision callbacks. Fixture feature frames suffice. |
| 2 | Known divergence D1 (final-bar decision fill) | DECIDED | Keep both sides as they are; record D1 for the trading role; Python backtester unchanged. Trading-role follow-up stays open. Decision: DECISIONS 2026-11-26 'D1 kept, not changed'. |
| 3 | Recorded broker reconciliation not implemented | DATA | No captured broker execution report in tracked repo. Fabricated fills not allowed. |
| 4 | MarketEventSource adapters (Arrow/Parquet, MT5 CSV) | OFFLINE | Touches: `native/execution trait and adapters`. Canonical event schema not frozen (DATA-SCHEMAS item 5). |
| 5 | Feature availability and action/fill clock validation | OFFLINE | Touches: `native/execution; feature availability (CAUSAL-FEATURE-GRAPH)`. Clock checks against feature rows. Offline. |
| 6 | Latency model not implemented | DATA | No captured latency evidence in repo to calibrate. Structure could be built, but would be uncalibrated. |
| 7 | Run manifest persistence into artifacts | OFFLINE | Touches: `native/execution ExecutionConfig::manifest(); artifacts/ (ARTIFACT-STORE area)`. Manifest producer exists. Persistence touches ARTIFACT-STORE area. |
| 8 | Limit and stop-entry pending orders | OWNER | Trading-role semantics. No reference primitive; an unreferenced fill rule is unverified semantics. |
| 9 | Margin, trade-risk guardrails, FTMO budget, daily-loss breach latch | OWNER | Risk-semantics port from trading/risk/guardrails.py needs trading-role review. DailyLossGuard defects open (NATIVE-DOMAIN 2 and 3). |
| 10 | Partial entry and multi-fill average entry not in differential | OWNER | Python reference has no partial entry model. Adding one is a trading-semantics decision. |
| 11 | PyO3 binding for execution crate not built | OFFLINE | Touches: `native/python`. x86 build on login host, as the existing x86 wheel (manylinux_2_34). |
| 12 | Benchmark of ExecutionEngine::process throughput | ALLOCATION | Proposed: batch-skl, 8 CPUs, 1 h, via operator. Fixture and generated tapes. |
| 13 | test_documentation_contracts fails (native_abi.py missing from public API inventory) | OFFLINE | Touches: `docs/reference/public_api.json, public_api.md`. Regenerate inventory. Module accepted in SHARED-DATA-ABI. |

### NATIVE-DECISIONING

Source: ledger entry file.

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| 1 | ABI boundary not used (SchemaId, batch constructors, typed buffers) | OFFLINE | Touches: `native/domain/src/abi/ (present on main-native); native/python`. SHARED-DATA-ABI is accepted (DECISIONS 2026-11-26). Port decoders onto the ABI. |
| 2 | Batch parity at reset and step not done | OFFLINE | Touches: `native/python tests`. BATCHED-ENVIRONMENT and NATIVE-ENVIRONMENT are on main-native (DECISIONS 2026-11-26). |
| 3 | Historical checkpoint compatibility or explicit migration rejection | OFFLINE | Touches: `native decisioning boundary`. Implement explicit migration refusal (acceptance allows it). No checkpoint file tracked in repo. |
| 4 | Observation and account-state v2 port; preallocated arrays | ALLOCATION | Port allowed only where a benchmark justifies it (plan rule). Proposed: batch-skl, 8 CPUs, via operator. |
| 5 | Candidate-geometry gather and entry candidate lifecycle not ported | OFFLINE | Touches: `simulation/environment/candidate_geometry_observation.py (port)`. NATIVE-ENVIRONMENT is on main-native. |
| 6 | Overlay direction and intensity gating not decoded | OFFLINE | Touches: `decisioning ActionRuntime._decode_strategy_action (port)`. Port decode. Tapes need feature-row fixtures. |
| 7 | Feature-driven eligibility tested with seams only | OFFLINE | Touches: `tests (trade-setup env tapes)`. Replace test seams with a real feature-frame fixture. |
| 8 | PyO3 binding for decisioning not built | OFFLINE | Touches: `native/python`. x86 wheel build on login host (manylinux_2_34). |
| 9 | Python fail-open decode (out-of-range action maps to hold) | OWNER | Owner of simulation/environment decides (DECISIONS 2026-11-26 NATIVE-DECISIONING). |
| 10 | Mask polarity divergence (Python >0, native binary) | OWNER | Owner of simulation/environment aligns Python or accepts the fail-closed divergence. |
| 11 | Performance not measured (decode_action allocates a Vec) | ALLOCATION | Benchmark via operator. Proposed: batch-skl, 8 CPUs, 1 h. |

### NATIVE-ENVIRONMENT

Source: ledger entry file.

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| 1 | Trade-level parity: Discrete(20) decoding, compute_lots sizing, FTMO guardrails, structural SL/TP | OFFLINE | Touches: `native/environment (port); simulation/environment/action_runtime.py as reference`. Porting work. No allocation. |
| 2 | DSR reward not ported | OFFLINE | Touches: `native environment reward module`. Default reward_mode is dsr. |
| 3 | Breach and terminal path (breach penalty, terminated, survival mode) | OFFLINE | Touches: `native environment`. Port keeps hard floor and breach latch unchanged. |
| 4 | Feature-channel preparation, NaN handling, validity channels, entry-state one-hot | OFFLINE | Touches: `native environment (feature input)`. Porting work. |
| 5 | Divergence D1 inherited from NATIVE-EXECUTION | DECIDED | Same D1 decision: keep both sides; record for trading role. Decision: DECISIONS 2026-11-26 'D1 kept, not changed'. |
| 6 | Python terminal liquidation convention not compared | OFFLINE | Touches: `simulation/environment _liquidate_position_at_episode_end (reference); native tests`. Comparison tests. |
| 7 | Python open_pnl convention (broker unrealised) not verified | OFFLINE | Touches: `simulation/environment reference; native tests`. Verification test against Python reference. |
| 8 | Snapshot/restore via PyO3, multi-episode traces, reward components, diagnostics levels | OFFLINE | Touches: `native environment; PyO3 binding`. Expose and test. |
| 9 | Env step throughput (PERFORMANCE-POLICY) not measured | ALLOCATION | One bounded Triton CPU allocation, batch-skl, 8 CPUs (proposed), via operator. |
| 10 | Gymnasium and SB3 adapters out of scope here | OFFLINE | Touches: `native/python adapters (same work as BATCHED-ENVIRONMENT item 5)`. Counted here as listed in the ledger blocker; same work as BATCHED-ENVIRONMENT item 5. |
| 11 | Session clipping exercised only by synthetic fixtures | OFFLINE | Touches: `tests against real TradingEnv with feature-frame fixture`. Session is an eligibility mask; do not drop bars. |

### BATCHED-ENVIRONMENT

Source: ledger entry file.

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| 1 | Throughput and thread-count sweep | ALLOCATION | One bounded CPU allocation, Triton CPU partition batch-skl, 8 CPUs (proposed), 2 h (proposed). Batch sizes 1,8,64,512; threads 1,2,4,8,allocated. Via operator. |
| 2 | Soak memory and data-race stress | ALLOCATION | Same allocation as item 1. Duration cap set in the request; RSS sampled; threads 1 and allocated. |
| 3 | Process-wide Rayon pool with CPU-set assignment | OWNER | Affinity crate absent from offline cargo cache. Adding it is a dependency declaration (owner approval). CPU-set check later needs item 1. |
| 4 | Zero-copy NumPy arrays (rust-numpy) | OWNER | rust-numpy absent from offline cargo cache. Dependency declaration needs owner approval. |
| 5 | Gymnasium vector, SB3 VecEnv and TorchRL adapters | OFFLINE | Touches: `native/python adapters; learning/ integration`. No adapter code yet. Use truncated=True on last-bar transition. |
| 6 | Worker panic not converted to failed outcome | OFFLINE | Touches: `native batch (native/ batch.rs)`. Needs unwind-safe state design. |
| 7 | Diagnostics levels and typed sparse diagnostics batch | OFFLINE | Touches: `native batch.rs; Python API`. Inherited from NATIVE-ENVIRONMENT item 8. |
| 8a | Upstream register: rayon still 'cloned, not evaluated' | OFFLINE | Touches: `planning/native_modernization/upstream_reuse_register.md`. Documentation record update. |
| 8b | Cross-platform builds (aarch64 and x86_64) not produced | ALLOCATION | aarch64 build needs GH200 host: GH200 partition, gh200:1, 48 CPUs, 512G (proposed, as RESOURCE-RUNTIME O1), via operator. |
| 9 | Full-tree mypy gate exit 1 (seven errors) | DECIDED | Fixed in 06e6cb32. Re-run full-tree mypy to clear the ledger blocker. Decision: DECISIONS 2026-11-26 BATCHED-ENVIRONMENT (partial). |

### LEARNER-CONTRACT

Source: ledger row only (no entry file).

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| 1 | Production checkpoint format decision | OWNER | Owner decision (ledger authorization). Also blocks ARTIFACT-STORE item 4. |
| 2 | GPU timing run (owned by LEARNER-OPTIMIZATION) | ALLOCATION | GPU: GH200 partition, gh200:1, 48 CPUs, 512G (proposed), via operator. LEARNER-OPTIMIZATION is blocked upstream. |
| 3 | PPO old log-prob in eval mode vs new in train mode (dropout) | OWNER | Learner owner decides which mode old log-probs use. Finding, not fixed; test pins current behaviour. |
| 4 | masks_prevalidated() skips eligibility check (latent) | OFFLINE | Touches: `learning/rl/transition_contract.py`. Not reachable in current call graph. Add guard and test. |
| 5 | Masked category log-prob is -3.4e38, not -inf (latent) | OWNER | Contract change (finite sentinel vs -inf) changes tapes. Learner owner decides. |

### ROLLOUT-BUFFERS

Source: ledger entry file.

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| 1 | Not wired into PPO or SAC collectors; no learner-update integration test | OWNER | Changes learning path. Needs separately approved change (ledger). |
| 2 | GH200 transfer and CPU memory measurements | ALLOCATION | One GH200 GPU allocation (gh200:1, 48 CPUs, 512G, proposed) plus one CPU allocation. Explicit user authorization (ledger). |
| 3 | SAC ring replay buffer and sample equivalence | OFFLINE | Touches: `learning/rl (SAC replay storage)`. Offline per ledger authorization. |
| 4 | Batched ledger and telemetry writes with backpressure | OFFLINE | Touches: `typed rollout store and telemetry writer`. Offline per ledger authorization. |
| 5 | Zero-copy CPU array to tensor path | OWNER | Learner-side decision and measurement (ledger). |
| 6 | Learner and collector double-buffering | OFFLINE | Touches: `typed rollout store`. Offline per ledger. Collector wiring stays under item 1 approval. |

### RESOURCE-RUNTIME

Source: ledger entry file.

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| O1 | Live inventory and real signal path (SIGTERM, CUDA_VISIBLE_DEVICES, read_inventory) | ALLOCATION | GH200 partition (confirm with read-only sinfo), gh200:1, 48 CPUs, 512G, time per attach_or_alloc.sh. Explicit user authorization (triton-slurm rule). |
| O2 | Launch topology and sacct step count | ALLOCATION | Same allocation as O1. Read-only sacct afterwards. |
| O3 | Thread sweep, p95 CPU and RAM, NUMA, GH200 placement, pinned vs pageable | ALLOCATION | Same allocation as O1. Benchmark defined by ml_engineer. Explicit user authorization. |
| R2b | Runner does not export EXPERIMENT_RUN_WORKER_MEMORY_BYTES | OWNER | Runner edit belongs to experiment-run owner (ml_engineer). Outside package edit scope. |
| R2c | memory.current includes reclaimable page cache | ALLOCATION | Confirm working-set measure on a live node with full page cache (O1 allocation). Policy follows the measurement. |
| R1 | Shim waits for result with no deadline | OWNER | Lifetime policy (deadline or heartbeat) is an architect or lead decision. |
| R4 | public_api --check fails on 18 docstring gaps in native_abi.py | OFFLINE | Touches: `market_data/native_abi.py; public API docs`. Docstring-only. File is from SHARED-DATA-ABI (accepted). |
| R8a | ResourceRequest lacks dependency, expected wall time, checkpoint margin | OFFLINE | Touches: `compute/slurm resource contracts`. Schema fields offline. Dependency and timing are owned by EXECUTION-DAG. |
| R8b | Scratch bandwidth per request needs measurement | ALLOCATION | Small on-node probe of node-local disk inside O1 allocation. |

### EXECUTION-DAG

Source: ledger entry file.

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| B1a | Launcher adapter over compute/slurm/worker_dispatch.py | OFFLINE | Touches: `experiments/orchestration task_controller; compute/slurm/worker_dispatch.py`. Adapter tested with fake dispatch. No change to execution.main. |
| B1b | Production controller does not use task graph (rewire execution.main) | DECIDED | Do not rewire in this pass. Wait for owner-approved allocation check and ml_engineer owner. Decision: DECISIONS 2026-11-26 'EXECUTION-DAG partial, not wired'. |
| B1c | End-to-end proof of TaskController with real Launcher | ALLOCATION | GH200 partition, gh200:1, 48 CPUs, 512G (proposed), via attach_or_alloc.sh, inside that shell only. Explicit user authorization. |
| B2 | Real process probe and heartbeat | ALLOCATION | Same allocation as B1c. Read-only sacct afterwards. |
| B3 | Capacity supplied by caller, not live inventory | ALLOCATION | Same allocation as B1c. Run read_inventory() inside the shell. |
| B4 | Cache identity not tied to artifact stores | OWNER | Needs DATA-SCHEMAS logical dataset fingerprint (data_scientist_engineer) and ARTIFACT-STORE manifest verification (evidence owner). |
| B5 | ScientificOutcome not mapped to evaluation outcome records | OWNER | EVALUATION-ENGINE owner decides the mapping before any evaluate node is wired. |
| B6 | Retry policy does not classify transient I/O | OWNER | Policy decision (architect). |
| B7 | flock and rename on Lustre scratch unverified | OFFLINE | Touches: `experiments/orchestration (controller.lock, publication)`. Light two-process flock and rename check under /scratch/work/nguyenl37 from login host. No allocation (ledger). |

### EXPERIMENT-CATALOG

Source: ledger entry file.

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| B1 | Base config not in design identity (38 of 45 variants) | OWNER | Changes design_id of 38 existing variants. Owner approval (recorded open in ledger). CLAUDE.md cache identity rule applies. |
| B2 | Implementation identity covers hand-declared modules only | OWNER | Widening module lists changes design_id of existing variants. Owner approval. |
| B3 | Incomplete identities planned without refusal | OWNER | Refusal is a policy decision. Current test plans a missing-checkpoint run. |
| B4 | Optuna adapter not implemented (optional) | OFFLINE | Touches: `experiments/variants; config YAML`. Optional in plan. Declare sampler seed, budget and objective in YAML first. |
| B5 | resume_id not consumed by any executor | OWNER | Wiring into training runner and checkpoint reuse changes the live training path (ml_engineer). |

### ARTIFACT-STORE

Source: ledger entry file.

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| 1 | Logical dataset fingerprint not implemented | OFFLINE | Touches: `artifacts/identity.py`. Digest over DATA-SCHEMAS validators (delivered). |
| 2 | Typed attempt and run manifest schema | OWNER | Cross-owner schema change (evaluation and training owners). |
| 3 | Chunked Parquet ledgers with compaction | OFFLINE | Touches: `artifacts/ ledger writer; EVALUATION-ENGINE chunk writer`. Chunked ledger exists on main-native (DECISIONS 2026-11-26 EVALUATION-ENGINE). |
| 4 | Checkpoint manifest (full resume vs inference) and safetensors | OWNER | Learner owner declares format (same decision as LEARNER-CONTRACT item 1). |
| 5 | Unsafe pickle in learning/rl/resume.py (lines 109, 141) | OWNER | Owned by learning. Replacing pickle changes resume format (DECISIONS 2026-11-26 ARTIFACT-STORE defect). |
| 6 | Stage local then verify durable copy before allocation exit | ALLOCATION | Needs live node-local Slurm allocation (operator). Small staging probe. |
| 7 | Formal storage backend interface | OWNER | Ledger defers until a second backend. Build now or defer is a lead decision. |
| 8 | Typed retention classes (checkpoint, cache, log) | OWNER | Retention policy decision. |
| 9a | Reanalysis from retained artifacts | OFFLINE | Touches: `evaluation/reanalysis`. Fixture artifacts. Ownership stays with evaluation. |
| 9b | Durable checkpoint validation | OWNER | No validator in artifacts package. Learning owner. |
| 10 | No evidence loss demonstrated on real trees | DATA | Owner evidence roots on scratch (run outputs) not in repo. Heavy scan needs CPU allocation. |

### RESULT-REGISTRY

Source: ledger entry file.

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| 1 | Not wired into producers (experiment runner, training runner) | OWNER | Edits live runner paths (ml_engineer and compute owners). Ledger calls it offline; same rule as EXECUTION-DAG B1b applies. |
| 2 | code_identity is caller-declared, not verified | OFFLINE | Touches: `experiments/registry (code_identity)`. Compute source tree hash and verify. No typed manifest needed for a tree hash. |
| 3 | Query CLI not on qrl-experiment entrypoint | OWNER | Lead entrypoint decision. |
| 4 | duckdb not declared in dependency files | OWNER | Owner approval (DECISIONS 2026-11-26 DATA-QUERY round 2). Same as DATA-QUERY item 5. |
| 5 | flock writer lock verified on local disk only | OFFLINE | Touches: `market_data.dataset_sql.writer_lock`. Light two-process check from login host on target filesystem. |
| 6 | CSV, JSON, Markdown reports not regenerated from registry query | OFFLINE | Touches: `reporting/ and experiments/registry`. Regenerate from one Table. |
| 7 | Rebuild cost not benchmarked | ALLOCATION | Proposed: batch-skl, 8 CPUs, 1 h, via operator. |

### EVALUATION-ENGINE

Source: ledger entry file.

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| 1 | Batched independent episodes and batch-vs-serial parity | OFFLINE | Touches: `evaluation/rollout`. BATCHED-ENVIRONMENT is on main-native (DECISIONS 2026-11-26). |
| 2a | Decision tape, deterministic inference, independent baselines, rollouts writing chunked v1 ledger | OFFLINE | Touches: `evaluation/rollout; evaluation ledger writer`. Baselines: always-no-trade and random eligible. |
| 2b | Backtrader or external comparator with matched assumptions | OWNER | Owner decides comparator scope (DECISIONS engine decision names NautilusTrader offline comparator). |
| 3 | Full event ledger (decision, order, fill, risk, exit-reason tables) | OWNER | Shared schema v1 change. Needs NATIVE-ENVIRONMENT and EXECUTION owners. |
| 4 | Reconciliation against account path not implemented | OFFLINE | Touches: `evaluation/; existing reconciliation module`. Implement reconciliation against existing account-state trace. |
| 5 | No converter from legacy run artifacts to v1 ledger | OFFLINE | Touches: `evaluation/ converter`. Fixture-based converter test only; real run artifacts are not used offline (ledger). |
| 6 | Predeclared stress variants (cost, latency, ambiguity) | OWNER | Stress parameters are a scientific design decision, frozen before outcomes. |
| 7 | Vectorised aggregation in DuckDB or Polars not decided | OWNER | Open design choice. Switching needs owner decision plus equivalence test. |
| 8 | No chunk compaction of small files | OFFLINE | Touches: `evaluation ledger writer (compaction utility)`. Compaction utility and test. |
| 9 | Logical dataset fingerprint and content-addressed chunk storage | OFFLINE | Touches: `evaluation ledger; artifacts BlobStore`. Ledger chunks should go through BlobStore. Fingerprint from ARTIFACT-STORE item 1 (offline). |
| 10 | Dependency on NATIVE-ENVIRONMENT episode traces (snapshot, multi-episode) | OFFLINE | Touches: `native environment trace export (NATIVE-ENVIRONMENT item 8)`. Engine reads ledger format only. No change here until NATIVE-ENVIRONMENT item 8 lands. |
| 11 | Performance benchmark of full evidence path | ALLOCATION | Proposed: batch-skl, 8 CPUs, 1 h, via operator. |
| 12 | Research-tools catalog tests (10 failures) on base | DECIDED | Catalog inventory is source of truth; profile lists synced. Re-run tests to confirm. Decision: DECISIONS 2026-11-26 EVALUATION-ENGINE (catalog sync). |

### RESEARCH-STATISTICS

Source: ledger entry file.

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| 1 | Independent review of research claims not done | OWNER | Lead assigns an independent read-only reviewer. A package cannot accept its own claims. |
| 2 | No check that prior reset numerical claims are not reused | OWNER | Lead names the register source and digests (ledger owner need). |
| 3 | Sensitivity analyses (cost, regime, exposure, no-trade) | OWNER | Needs predeclared stress variants (EVALUATION-ENGINE item 6, scientific decision) and chunked ledger outputs. |
| 4 | SciPy not declared (NumPy-only code) | OWNER | Dependency declaration in pyproject.toml and uv.lock needs owner approval. |
| 5 | Validators not wired into any pipeline; design-record location open | OWNER | Lead decides design-record location (proposed config/research/designs/). Wiring follows. |
| 6 | Existing empirical studies have no design record | OWNER | Research lead and user freeze each design before outcomes are inspected (scientific gate). |
| 7 | Reconciled evidence producer missing | OWNER | Depends on ARTIFACT-STORE typed manifest (item 2, owner) and EVALUATION-ENGINE reconciliation (item 4). |
| 8 | Engineering throughput benchmarks not run | ALLOCATION | One bounded allocation via resource operator. Proposed: batch-skl, 8 CPUs, 1 h. |
| 9 | RESULT-REGISTRY test failures in scope | DECIDED | Attempt-identity fix integrated as 573c3f9a; 82 registry tests pass on main-native. Decision: DECISIONS 2026-11-27 'RESULT-REGISTRY attempt-identity fix integrated'. |
| 10 | Registry base commit reference | DECIDED | Cite 23cc4dd6 (registry code). f13c8f0b is not on main-native. Decision: DECISIONS 2026-11-27 'RESULT-REGISTRY SHA to cite is 23cc4dd6'. |

### EVIDENCE-GENERATION

Source: ledger entry file.

| Item | Open item | Class | Reason or need |
|---|---|---|---|
| 1 | No evidence bundle from production manifests | OWNER | Blocked on producer wiring (RESULT-REGISTRY item 1, owner class; RESEARCH-STATISTICS item 5). |
| 2 | Figure export (LaTeX and plotting) not exercised | OFFLINE | Touches: `reporting/ render module; tests`. Add a test that renders a real figure. |
| 3 | Reconciliation against real manifests not run | OWNER | Depends on item 1 (producer wiring, owner class). |

## OFFLINE items with no owner or data dependency

Every OFFLINE item has no owner approval or external data need. Some depend on offline work in another package, which is package order, not an owner or data need (named in the reason).

- ENGINE-REUSE-TRIAL: 4, 5
- DATA-SCHEMAS: 5, 7
- DATA-INGESTION: 1
- DATA-QUERY: 1, 2, 3, 6, 7, 8
- CAUSAL-FEATURE-GRAPH: 3, 4, 5, 7, 9, 11
- NATIVE-DOMAIN: 1
- NATIVE-EXECUTION: 1, 4, 5, 7, 11, 13
- NATIVE-DECISIONING: 1, 2, 3, 5, 6, 7, 8
- NATIVE-ENVIRONMENT: 1, 2, 3, 4, 6, 7, 8, 10, 11
- BATCHED-ENVIRONMENT: 5, 6, 7, 8a
- LEARNER-CONTRACT: 4
- ROLLOUT-BUFFERS: 3, 4, 6
- RESOURCE-RUNTIME: R4, R8a
- EXECUTION-DAG: B1a, B7
- EXPERIMENT-CATALOG: B4
- ARTIFACT-STORE: 1, 3, 9a
- RESULT-REGISTRY: 2, 5, 6
- EVALUATION-ENGINE: 1, 2a, 4, 5, 8, 9, 10
- EVIDENCE-GENERATION: 2

## Notes

- ALLOCATION sizes marked proposed are a starting point for the resource operator. The ledger does not give CPUs or time for most benchmarks.
- Two ledger statements are contradicted by the goal log. DATA-INGESTION says no authorization is needed for its I/O benchmark, but a benchmark is heavy work. The real-usage rule in DECISIONS 2026-11-26 names CAUSAL-FEATURE-GRAPH (item 12), which the ledger does not list as a blocker.
- DATA-SCHEMAS items 5 to 7 come from the goal log (DECISIONS 2026-11-26 DATA-SCHEMAS entry), not from the ledger blocker. Its feature-row schema is delivered per the later report in the same log.
- NATIVE-DECISIONING item 1 is now offline work: SHARED-DATA-ABI is accepted and `native/domain/src/abi/` is on main-native.
- ENGINE-REUSE-TRIAL item 3 conflicts with the manylinux_2_34 baseline decision. Nautilus 1.x needs glibc 2.35+.
- Items listed twice on purpose: NATIVE-ENVIRONMENT item 10 and BATCHED-ENVIRONMENT item 5 (Gymnasium and SB3 adapters) are in both ledger blockers.
