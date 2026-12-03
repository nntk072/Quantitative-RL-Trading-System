# Partial package audit (architect)

Scope: every ledger row with status `partial` (21 packages), classified per open item. No code was changed and `work_package_ledger.json` was not edited. The lead applies the proposed statuses.

Basis: ledger `planning/native_modernization/work_package_ledger.json` (base_sha 6755417e), entries under `ledger_entries/`, plan sections of `ARCHITECTURE_MODERNIZATION_PLAN.md`, and `logs/agents/architect/2026-11-26_goal/DECISIONS.md` from main-native. Source worktree HEAD: 5e95e0a2 (detached worktree of main-native). The ledger row or entry text was used as the record; source was spot-checked for module names only.

## Classification rules applied

- OFFLINE: code, fixture, test or doc work that runs on the login host with no external input and no named approval. Owner-routed code work (another role's module) is OFFLINE with the routing named in the reason.
- OWNER: needs a named decision or approval: dependency declaration, scientific or production gate, trading-role or contract decision, format or schema choice, or an owner-named live switch.
- ALLOCATION: needs a Slurm allocation through the resource operator (partition, CPUs or GPUs, time as stated).
- DATA: needs captured external data that is not in the repository.
- DONE: the entry shows the item closed with evidence and still lists it (or the ledger row lists it and the entry closes it).
- Status: any OFFLINE item means `partial`. Otherwise `blocked`, with authorization_or_resource listing each exact need.
- Overrides of entry labels (reason stated in each row): DATA-QUERY items 2 and 3 (OWNER to OFFLINE, owner-routed code); RESOURCE-RUNTIME R2b kept OWNER because it activates live RAM admission; NATIVE-EXECUTION item 4 (dependency on DATA-SCHEMAS item 5 is stale, so OFFLINE); LEARNER-CONTRACT decision-prose hazards classified from prose.

## Summary

| Package | Ledger status now | Proposed status | OFFLINE items | Class counts |
|---|---|---|---|---|
| ENGINE-REUSE-TRIAL | partial | partial | 3 | ALLOCATION 2, DATA 1, OFFLINE 3, OWNER 4 |
| DATA-SCHEMAS | partial | blocked | 0 | ALLOCATION 1, DATA 2, OWNER 2 |
| DATA-INGESTION | partial | partial | 1 | ALLOCATION 1, OFFLINE 1 |
| DATA-QUERY | partial | partial | 2 | ALLOCATION 3, OFFLINE 2, OWNER 1 |
| CAUSAL-FEATURE-GRAPH | partial | partial | 8 | OFFLINE 8, OWNER 1 |
| FEATURE-KERNELS | partial | blocked | 0 | ALLOCATION 2, OWNER 1 |
| NATIVE-DOMAIN | partial | partial | 3 | OFFLINE 3, OWNER 1 |
| NATIVE-EXECUTION | partial | partial | 1 | ALLOCATION 1, DATA 2, DONE 4, OFFLINE 1, OWNER 7 |
| NATIVE-DECISIONING | partial | partial | 1 | ALLOCATION 3, OFFLINE 1, OWNER 2 |
| NATIVE-ENVIRONMENT | partial | partial | 6 | ALLOCATION 1, OFFLINE 6, OWNER 1 |
| BATCHED-ENVIRONMENT | partial | partial | 5 | ALLOCATION 3, OFFLINE 5, OWNER 2 |
| LEARNER-CONTRACT | partial | partial | 2 | ALLOCATION 1, OFFLINE 2, OWNER 2 |
| ROLLOUT-BUFFERS | partial | blocked | 0 | ALLOCATION 1, DONE 3, OWNER 2 |
| RESOURCE-RUNTIME | partial | blocked | 0 | ALLOCATION 5, OWNER 2 |
| EXECUTION-DAG | partial | blocked | 0 | ALLOCATION 4, OWNER 4 |
| EXPERIMENT-CATALOG | partial | partial | 3 | OFFLINE 3, OWNER 2 |
| ARTIFACT-STORE | partial | blocked | 0 | ALLOCATION 1, DATA 1, OWNER 6 |
| RESULT-REGISTRY | partial | partial | 3 | ALLOCATION 1, DONE 1, OFFLINE 3, OWNER 2 |
| EVALUATION-ENGINE | partial | blocked | 0 | ALLOCATION 1, DONE 1, OWNER 4 |
| RESEARCH-STATISTICS | partial | partial | 1 | ALLOCATION 1, DONE 1, OFFLINE 1, OWNER 7 |
| EVIDENCE-GENERATION | partial | partial | 3 | OFFLINE 3 |

Totals: 21 partial packages, 42 OFFLINE items. Proposed blocked (7): DATA-SCHEMAS, FEATURE-KERNELS, ROLLOUT-BUFFERS, RESOURCE-RUNTIME, EXECUTION-DAG, ARTIFACT-STORE, EVALUATION-ENGINE. Proposed partial (14): ENGINE-REUSE-TRIAL, DATA-INGESTION, DATA-QUERY, CAUSAL-FEATURE-GRAPH, NATIVE-DOMAIN, NATIVE-EXECUTION, NATIVE-DECISIONING, NATIVE-ENVIRONMENT, BATCHED-ENVIRONMENT, LEARNER-CONTRACT, EXPERIMENT-CATALOG, RESULT-REGISTRY, RESEARCH-STATISTICS, EVIDENCE-GENERATION.

## Proposed authorization_or_resource for blocked packages

- **DATA-SCHEMAS**: Slurm CPU allocation for item 1 (full pre-2026 tick reconciliation, about 56M rows, one bounded allocation via the resource operator); owner or provider export of US100.cash and US500.cash session calendars (item 2); owner or provider instrument registry export for US100.cash and US500.cash (item 3); trading-role decision on tagging bar-derived CostModel.bar_quote quotes (item 4); owner confirmation of the duplicate and source-revision policy (item 6).
- **FEATURE-KERNELS**: Slurm CPU allocation for the full pre-2026 window run (owner runs it from tmux qrl-feature-kernels-cpu; not the 2026 reporting interval); owner decision on the zigzag and default-backend settings after that run; GH200 aarch64 wheel build through the resource operator (NATIVE-TOOLCHAIN) before native default promotion.
- **ROLLOUT-BUFFERS**: Owner approval for the separately approved learning-path change that wires the collectors (item 1); one GH200 GPU allocation and one CPU allocation through the resource operator with explicit user authorization (item 2); a learner-side decision on the zero-copy path (item 5).
- **RESOURCE-RUNTIME**: User authorization and one GH200 allocation (1 GPU, 48 CPUs, 512G) via scripts/compute/slurm/attach_or_alloc.sh after read-only sinfo, for O1 to O3, R2c and R8b; ml_engineer approval to export EXPERIMENT_RUN_WORKER_MEMORY_BYTES in the runner (R2b); architect policy decision on a shim deadline or heartbeat (R1).
- **EXECUTION-DAG**: ml_engineer approval for the live switch of experiments/runs/execution.py main to TaskController (B1-live); user authorization and one GH200 allocation (1 GPU, 48 CPUs, 512G) for B1c, B2 and B3; a two-node allocation check for the scratch writer lock (B7); owner decisions for B4 (cache identity against ARTIFACT-STORE manifests), B5 (ScientificOutcome mapping) and B6 (transient-I/O retry policy).
- **ARTIFACT-STORE**: Owner decisions on: typed attempt and run manifest schema (item 3); checkpoint manifest and safetensors (item 4); the unsafe pickle migration in learning/rl/resume.py (item 5); storage backend interface (item 7); typed retention classes (item 8); durable checkpoint validation (item 9b). One node-local Slurm allocation through the operator for stage-local-then-verify (item 6). Real owner evidence roots for the no-evidence-loss audit (item 10).
- **EVALUATION-ENGINE**: Owner decisions on: rollout ledgers, deterministic inference reference and external comparator (item 2b); schema v1 tables (item 3); execution cost, latency and ambiguity stress variants (item 6); the aggregation engine for the equivalence test (item 7). One bounded Slurm CPU allocation through the resource operator for the evidence-path benchmark (item 11).

## Per-package items

### ENGINE-REUSE-TRIAL — proposed `partial` (OFFLINE items: 3)

Source: ledger_entries/ENGINE-REUSE-TRIAL.json blocker (10 items).

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| entry item 1: benchmark leg | ALLOCATION | Timing run (--reps 20; minimal, nautilus, existing; batch sizes 1,2,4,8,16,32) needs one CPU-only compute node (1 task, 8 CPUs, 16 GiB, 60 min, batch-skl proposed) named and started by the resource operator. This stream may not run srun, sbatch or scancel. | partial |
| entry item 2: plan dependencies blocked | ALLOCATION | Clears only when NATIVE-TOOLCHAIN (GH200 aarch64 wheel allocation) and PERFORMANCE-BASELINE (GH200 allocation plus frozen train-only workload) close. Not a standalone task. | partial |
| entry item 3: Nautilus 1.x not testable on this host | OWNER | Needs an approved toolchain change: a host with glibc 2.35+ (1.230.0 and 1.231.0 need manylinux_2_35 wheels; host is glibc 2.34) or an approved clang install for the sdist. Owner approval, not offline work and not an allocation. | partial |
| entry item 4: Nautilus stepped multi-lane batching parity | OFFLINE | Two engines in one process do not reproduce the reference (probe P7). A phase scheduler that feeds lane quotes in global time order is code work in planning/native_modernization/engine_reuse (nautilus adapter and probes). | partial |
| entry item 5: native Rust port of the minimal engine | OFFLINE | NATIVE-TOOLCHAIN's blocker is the aarch64 wheel only. Its offline Cargo workspace passes fmt, clippy, test and build on the login host, so a new native crate under native/ plus engine_reuse/contract.py can be built and tested offline. | partial |
| entry item 6: breach-liquidation branch unexercised and unreachable | OWNER | Owner decision: keep as a defensive path or remove it (unreachable under the fixed-stop capacity gate). | partial |
| entry item 7: SimulationBackend placement | OWNER | Owner decision on adopting SimulationBackend (defined only in engine_reuse/contract.py) in simulation/. | partial |
| entry item 8: explicit tape for TradingEnv | OWNER | Owner decision: explicit-tape support needs a new action path in simulation/environment, which changes that module's interface. | partial |
| entry item 9: Backtrader as second comparator (optional) | OFFLINE | Optional follow-up the owner may want. Backtrader is already in the repository (simulation/backtest/cross_validation/backtrader_runner.py), so the comparator can run offline. LEAN stays unrun. | partial |
| entry item 10: captured broker quotes | DATA | CFD parity needs captured broker quotes from the owner. The repository has only synthetic fixtures (120-bar tape, micro scenarios). | partial |

### DATA-SCHEMAS — proposed `blocked` (OFFLINE items: 0)

Source: ledger_entries/DATA-SCHEMAS.json blocker (5 items). Items 5 and 7 are closed with fixture evidence per the entry decision and are not listed, so they get no row..

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| entry item 1: full pre-2026 tick reconciliation | ALLOCATION | About 56M rows. Needs one bounded CPU allocation through the resource operator. Not run. | blocked |
| entry item 2: US100.cash and US500.cash session calendars | DATA | Calendars are not in the repository. Owner or provider export is required. | blocked |
| entry item 3: instrument registry export | DATA | Registry export for US100.cash and US500.cash is not in the repository. | blocked |
| entry item 4: trading-role decision on bar-derived quotes | OWNER | Trading-role decision on tagging bar-derived CostModel.bar_quote quotes (DECISIONS 2026-11-26 DATA-SCHEMAS (d)). | blocked |
| entry item 6: duplicate and source-revision policy | OWNER | The append-only policy is implemented. The owner has not confirmed it. | blocked |

### DATA-INGESTION — proposed `partial` (OFFLINE items: 1)

Source: no ledger entry; ledger row blocker only.

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| ledger row: acceptance evidence (tests) not recorded | OFFLINE | Record the acceptance tests for partitioned Parquet publish from commit 3cee4264 (module market_data/, tests in tests/unit/market_data). The plan names idempotent rerun, interrupted publish and CSV-to-Parquet parity. Existing market_data suites (319 passed in the DATA-QUERY entry) may cover part of this; the lead records the mapping. | partial |
| ledger row: I/O benchmark for the offline part | ALLOCATION | Cold and warm I/O and RAM measurement must run inside a bounded compute allocation, not on the login host. | partial |

### DATA-QUERY — proposed `partial` (OFFLINE items: 2)

Source: ledger_entries/DATA-QUERY.json blocker (6 items, residual labels as written).

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| entry item 4: Polars scan vs DuckDB vs current path benchmark | ALLOCATION | Not run. Proposed batch-skl, 8 CPUs, 1 h through the operator spool. Blocks the benchmark acceptance criterion. | partial |
| entry item 5: duckdb 2.0.1 not declared | OWNER | duckdb is installed in .venv-x86 and imported by market_data/dataset_sql.py but not declared in pyproject.toml, requirements.txt or uv.lock. Owner approval is needed to declare it (shared with RESULT-REGISTRY item 4). | partial |
| entry item 1 (residual): full-window quote run | ALLOCATION | Quote publisher and view are tested on fixtures only. A full-window run needs DATA-SCHEMAS item 1 (pre-2026 tick reconciliation allocation). | partial |
| entry item 2 (residual): feature-row publisher not wired | OFFLINE | Wire the publisher into the production feature build (features/pipeline build path and market_data publisher). The entry routes it to the CAUSAL-FEATURE-GRAPH owner and labels it OWNER. Reclassified OFFLINE: it is code with no decision or approval named. Route to that owner. | partial |
| entry item 3 (residual): ledger and run-metric views read episode-ledger chunks | OFFLINE | Switch the view source to the RESULT-REGISTRY projection. The entry labels it OWNER because it depends on RESULT-REGISTRY item 1. Reclassified OFFLINE because RESULT-REGISTRY item 1 is OFFLINE, so this becomes code work after it. | partial |
| entry item 7 (residual): writer-lock contention across two hosts | ALLOCATION | Needs a two-node run. Both probe processes ran on login5. The single-host two-process check on Lustre already passed (DATA-QUERY tests_executed, flock_lustre_probe.log). | partial |

### CAUSAL-FEATURE-GRAPH — proposed `partial` (OFFLINE items: 8)

Source: ledger_entries/CAUSAL-FEATURE-GRAPH.json blocker (items 3, 4, 5, 7, 9a to 9d, 11 open).

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| entry item 3: node store covers only 11 technical families | OFFLINE | Swing/structure, session levels, HTF structure and distance, prev-day, sweep velocity, London distance, NY session and opt-in blocks are computed in sequential shared-frame stages. Code in features/pipeline/technical_node_store.py and feature_matrix_builder.py. Check with the default matrix identity (2880x400) and the all-opt-in identity (2880x1963). | partial |
| entry item 4: parallel execution limited to technical nodes | OFFLINE | Extend the bounded build_workers path (max 4) beyond technical nodes in features/pipeline. Code work. | partial |
| entry item 5: streaming kernels missing for ADX, swing/structure, session levels, HTF blocks | OFFLINE | Add kernels with min_periods and warm-up equivalence in features/technical/streaming.py (sources: indicators.py, structure.py, swings.py, htf_sweeps.py). | partial |
| entry item 7: no batch-vs-streaming equivalence for ADX, swing/structure and HTF kernels | OFFLINE | Tests in tests/unit/features. Closes with item 5. | partial |
| entry item 9a: reclaim_then_ifvg PO3 lifecycle not declared | OFFLINE | Declare the 152 extra columns and the reordered TF blocks in features/pipeline/opt_in_nodes.py. PO3 state nodes are withheld in that mode. Verify against the all-opt-in build. | partial |
| entry item 9b: vwap not declared (data-dependent, needs session_id) | OFFLINE | Declare the data-dependent output in features/pipeline/opt_in_nodes.py (session_stage). | partial |
| entry item 9c: leading-run classes of H4 and D1 need a longer fixture | OFFLINE | Use a longer synthetic or training-only fixture. Must not use the exposed 2026 reporting interval. | partial |
| entry item 9d: FVG retest timestamp columns z-scored | OWNER | Value defect. The fix changes opt-in values and cache identity, so the lead decides it (DECISIONS and entry item 9d). | partial |
| entry item 11: cfg.features change misses whole-matrix cache; per-node reuse incomplete | OFFLINE | Per-node reuse for the non-technical families depends on item 3. Code in the features/pipeline cache identity and node store. | partial |

### FEATURE-KERNELS — proposed `blocked` (OFFLINE items: 0)

Source: no ledger entry; ledger row blocker only.

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| ledger row: full pre-2026 window run not executed | ALLOCATION | Owner runs the full-window check in a Slurm allocation (tmux qrl-feature-kernels-cpu). Not run. | blocked |
| ledger row: zigzag and default-backend decisions | OWNER | Owner decision that depends on the full-window result (DECISIONS 2026-11-26 wave 1 results). | blocked |
| ledger row: native default promotion needs verified qrl_native and reproducible wheel | ALLOCATION | NATIVE-TOOLCHAIN's remaining blocker is the GH200 aarch64 wheel build. The x86 wheel reproduces locally, but the ledger requires the aarch64 build through the operator. | blocked |

### NATIVE-DOMAIN — proposed `partial` (OFFLINE items: 3)

Source: no ledger entry; ledger row blocker plus DECISIONS.md 2026-11-26 NATIVE-DOMAIN entry (line 31).

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| ledger row: property tests not recorded | OFFLINE | Conservation, nonnegative quantities, closed-position consistency, invalid inputs, round-trip serialization (plan acceptance). Add cargo tests in the native/domain crate (qrl-domain, 35 tests pass now). | partial |
| ledger row: differential traces not recorded | OFFLINE | Hand-calculated and differential traces against the Python reference. native/python/tests/test_position_parity.py exists; extend it to trading/account and trading/risk references. | partial |
| ledger row: DECISIONS item (1) DailyLossGuard doc | OFFLINE | The doc says a failing call leaves the guard unchanged, but observe_equity (native/domain/src/risk.rs) latches the breach first. DECISIONS says fail-closed is correct, so fix the doc. Doc-only change. | partial |
| ledger row: DECISIONS item (2) remaining_daily_capacity overflow | OWNER | Contract decision: the documented zero-once-breached contract is violated by OverflowError on deep breach (native/domain/src/lib.rs; native/python/src/lib.rs). Owner decides the contract. Recorded, not changed. | partial |

### NATIVE-EXECUTION — proposed `partial` (OFFLINE items: 1)

Source: ledger_entries/NATIVE-EXECUTION.json blocker (entry numbering, 11 items). Ledger row items 5, 7, 11, 13 are closed per the entry offline_items and listed below as DONE..

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| entry item 1: end-to-end residual outside the compared scope | OWNER | Guardrail breaches, daily-loss latch, limit entries, partial and averaged entries, tick-backed and randomized-latency fills, payout paths. The owner decides which paths are in equivalence scope. The compared scope is closed (tests/unit/native_execution/test_backtest_equivalence.py, 9 pass). | partial |
| entry item 2: D1 final-bar decision fill | OWNER | Trading-role decision. The backtester records no order at the final bar; native records accepted then cancelled. | partial |
| entry item 3: recorded broker reconciliation | DATA | No captured broker execution report in the tracked repository. | partial |
| entry item 4: MarketEventSource adapters (Arrow/Parquet, MT5 CSV) | OFFLINE | Only SliceSource exists. The entry says this waits on DATA-SCHEMAS item 5, but the DATA-SCHEMAS entry records item 5 closed with fixture evidence, so the dependency is stale. Build on market_data/arrow_schemas.py (mt5_export_to_bars) inside native/execution and market_data. | partial |
| entry item 5: latency model | DATA | No captured latency evidence to calibrate a model. The manifest states none_modelled_next_event. | partial |
| entry item 6: limit and stop-entry pending orders | OWNER | Trading-role semantics. No reference primitive exists. | partial |
| entry item 7: margin, trade-risk guardrails, FTMO budget, daily-loss latch | OWNER | Risk-semantics port needs trading-role review, and NATIVE-DOMAIN items 2 and 3 are open. | partial |
| entry item 8: partial entries and multi-fill average entry | OWNER | Not in the Python reference. Adding it is a trading-semantics decision. | partial |
| entry item 9: ExecutionEngine::process throughput benchmark | ALLOCATION | Not run. One bounded Triton CPU allocation (batch-skl, 8 CPUs, 1 h proposed) through the resource operator. | partial |
| entry item 10: divergence D4 market-entry slippage | OWNER | run_backtest applies tick_fill_slippage_points; native and oracle entries have no slippage. Trading role decides. | partial |
| entry item 11: divergence D5 session-end exit convention | OWNER | Backtester closes at the last NY bar close quote; native fills at the open quote of the first event at or after the forced time. Trading role decides. | partial |
| ledger item 5 (closed): feature availability and action/fill clock | DONE | Entry offline_items 5 closed: check_decision_clock in native/execution/src/clock.rs (5 unit tests), native/execution/tests/feature_clock.rs (2 property tests), tests/unit/native_execution/test_feature_clock.py (6 tests). | partial |
| ledger item 7 (closed): run manifest persistence | DONE | Entry offline_items 7 closed: ExecutionManifest canonical JSON (native/execution/src/config.rs, 2 manifest tests) and tests/unit/native_execution/test_manifest_persistence.py (5 tests). | partial |
| ledger item 11 (closed): PyO3 binding for the execution crate | DONE | Entry offline_items 11 closed: native/python/tests/test_execution_binding.py; the wheel built and native python tests pass (133 passed in wave 3). | partial |
| ledger item 13 (closed): pre-existing docs contract failure | DONE | Entry decision: closed in wave 3; the check already passes on this base (public_api --check exit 0). | partial |

### NATIVE-DECISIONING — proposed `partial` (OFFLINE items: 1)

Source: ledger_entries/NATIVE-DECISIONING.json blocker (6 items). Items 1, 2, 3, 6 and 7 are closed per the entry decision and not listed..

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| entry item 5: environment-state steps not ported | OFFLINE | place_strategy_order protective menus, session-calendar close and start, tick-book bar_quotes lookup, entry_idea_context zone construction, trade_setup_candidate_event_identities, per-slot assembly of build_candidate_geometry_observation, and switching TradingEnv to the native EntryStateMachine (simulation/entry_state.py). Each needs a recorded state snapshot fixture, which is offline. | partial |
| entry item 8: x86 manylinux_2_34 maturin wheel build and import | ALLOCATION | Heavy compute through the resource operator. Binding source and cdylib build are verified. | partial |
| entry item 4: observation and account-state v2 benchmark | ALLOCATION | Needs a benchmark (batch-skl, 8 CPUs) through the operator. | partial |
| entry item 9: fail-open Python decode | OWNER | The simulation/environment owner decides the fail-open decode. | partial |
| entry item 10: Python mask polarity | OWNER | The simulation/environment owner aligns the Python mask polarity or accepts the fail-closed divergence. | partial |
| entry item 11: performance benchmark | ALLOCATION | batch-skl, 8 CPUs, 1 h through the operator. | partial |

### NATIVE-ENVIRONMENT — proposed `partial` (OFFLINE items: 6)

Source: ledger_entries/NATIVE-ENVIRONMENT.json blocker (items 1 to 7 and 9). Item 8 is closed per the entry item_status (PyO3 snapshot and restore) and is not listed..

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| entry item 1: trade-level parity not ported | OFFLINE | Discrete(20) decoding (simulation/environment/action_runtime.py), compute_lots sizing, FTMO guardrails, structural SL/TP. Port in native/environment and check against environment_differential_v1.json. | partial |
| entry item 2: DSR daily-loss soft band | OFFLINE | Needs day-boundary account state. The core, year and trailing bands are ported in native/environment/src/reward.rs. | partial |
| entry item 3: breach latch residuals | OFFLINE | Survival mode, EOD and intraday floor ratchets, daily-loss guardrail in native/environment/src/env.rs. | partial |
| entry item 4: entry-state one-hot not ported | OFFLINE | Needs the entry state machine port (simulation/entry_state.py), the same work as NATIVE-DECISIONING item 5. | partial |
| entry item 5: divergence D1 inherited | OWNER | Trading-role follow-up is open (see NATIVE-EXECUTION D1). | partial |
| entry item 6: _liquidate_position_at_episode_end not compared | OFFLINE | simulation/environment/step_accounting_runtime.py against the kernel terminal close. Needs position paths from item 1. | partial |
| entry item 7: Python open_pnl not verified on position tapes | OFFLINE | Verified only on hold-only tapes (test_real_trading_env_anchor.py). Needs item 1. | partial |
| entry item 9: env step throughput not measured | ALLOCATION | One bounded Triton CPU allocation (batch-skl, 8 CPUs proposed) through the resource operator. | partial |

### BATCHED-ENVIRONMENT — proposed `partial` (OFFLINE items: 5)

Source: ledger_entries/BATCHED-ENVIRONMENT.json blocker (9 items).

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| entry item 1: throughput and thread-count sweep | ALLOCATION | Batch sizes {1,8,64,512}, thread counts {1,2,4,8,allocated}, complete rollout. One bounded CPU allocation on the Triton CPU partition through the resource operator; record the CPU set and RAM. | partial |
| entry item 2: soak memory stability and data-race stress | ALLOCATION | Same allocation as item 1, with a duration cap in the request and RSS sampling. | partial |
| entry item 3: process-wide Rayon pool with assigned CPU set | OWNER | Needs an affinity dependency (crate, registry fetch) or an approved platform call; no unsafe code is permitted. The offline cargo cache has no affinity crate, so the dependency declaration is an owner approval. Confirming the CPU set also needs item 1. | partial |
| entry item 4: zero-copy NumPy arrays | OWNER | rust-numpy is absent from the offline cargo cache. Declaring it is a dependency declaration that needs owner approval and a registry fetch. | partial |
| entry item 5: Gymnasium vector, SB3 VecEnv and TorchRL adapters | OFFLINE | Not written. Adapter code with truncated=True on the last-bar transition as the terminal observation. Offline, no allocation. | partial |
| entry item 6: worker panic as a fault domain | OFFLINE | A panic inside a row propagates through Rayon instead of becoming a per-row failed outcome. Needs unwind-safe state handling in the batch module of native/environment. Offline. | partial |
| entry item 7: diagnostics levels and sparse diagnostics batch | OFFLINE | full, standard and benchmark levels and a typed sparse batch are not implemented; drain returns ledger entries only. Offline, in native/environment. | partial |
| entry item 8a: upstream register record for rayon | OFFLINE | planning/native_modernization/upstream_reuse_register.md still says cloned, not evaluated. Documentation update. | partial |
| entry item 8b: aarch64 and x86_64 cross-platform builds | ALLOCATION | Needs an aarch64 host (GH200 node) through the resource operator. No cross toolchain is present. | partial |
| entry item 9: full-tree mypy gate | OFFLINE | 7 pre-existing errors in tests/unit/compute/test_thread_limits.py, test_device_granted_memory.py and test_worker_admission.py. Fix the test typing offline and rerun full-tree mypy. | partial |

### LEARNER-CONTRACT — proposed `partial` (OFFLINE items: 2)

Source: no ledger entry; ledger row blocker and decision prose (latent hazards listed as not fixed).

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| ledger row: production checkpoint format decision | OWNER | Named owner decision. Overlaps ARTIFACT-STORE item 4. | partial |
| ledger row: GPU timing run owned by LEARNER-OPTIMIZATION | ALLOCATION | A GPU allocation through the operator. Not in LEARNER-CONTRACT's own acceptance; it stays with LEARNER-OPTIMIZATION (blocked there). | partial |
| decision prose: PPO old log-probs in eval mode, new in train mode (dropout on) | OWNER | Importance ratio is not 1 at unchanged weights (log-ratio std 6.9e-4 on an untrained policy; trained checkpoints not measured). The learning owner decides dropout handling in collection versus update. Pinned by test_train_mode_dropout_changes_the_stored_action_log_prob. | partial |
| decision prose: masks_prevalidated skips the eligibility check | OFFLINE | Latent hazard, not reachable through the current call graph: an all-masked row gives uniform mass over invalid categories. Add the check or a guard and a test in learning/rl/hybrid.py (validated by update_graph.py and host_mask_check.py). | partial |
| decision prose: masked log-prob is about -3.4e38, not -inf | OFFLINE | TransitionRecord rejects non-finite log-probs. Sampling never selects a masked category. Make the masked-category representation explicit in learning/rl/hybrid.py with a test. | partial |

### ROLLOUT-BUFFERS — proposed `blocked` (OFFLINE items: 0)

Source: ledger_entries/ROLLOUT-BUFFERS.json blocker (items 1, 2, 5). Ledger row items 3, 4 and 6 are closed per the entry offline_items_closed and listed as DONE..

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| entry item 1: not wired into PPO or SAC collectors | OWNER | Changes the learning path. Needs a separately approved change. | blocked |
| entry item 2: throughput, memory and pinned vs pageable transfer on GH200 | ALLOCATION | One GH200 GPU allocation and one CPU allocation through the resource operator, with explicit user authorization. | blocked |
| entry item 5: zero-copy CPU-array-to-tensor path | OWNER | Needs a learner-side decision and a measurement. | blocked |
| ledger item 3 (closed): SAC ring replay buffer and sample equivalence | DONE | Entry offline_items_closed 3: learning/rl/replay_store.py and tests/unit/learning/test_replay_store.py (SB3 known-answer test). | blocked |
| ledger item 4 (closed): batched ledger and telemetry writes | DONE | Entry offline_items_closed 4: learning/rl/batched_writer.py and tests/unit/learning/test_batched_writer.py. Not wired into a production caller; that residual sits under item 1's approval. | blocked |
| ledger item 6 (closed): learner and collector double-buffering | DONE | Entry offline_items_closed 6: learning/rl/rollout_double_buffer.py and tests/unit/learning/test_rollout_double_buffer.py. Collector wiring sits under item 1's approval. | blocked |

### RESOURCE-RUNTIME — proposed `blocked` (OFFLINE items: 0)

Source: ledger_entries/RESOURCE-RUNTIME.json blocker (7 items). R4 and R8a are closed per the entry decision and not listed..

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| entry O1: live inventory and real signal path | ALLOCATION | Cgroup membership, Slurm CPU and GPU binding, CUDA_VISIBLE_DEVICES and the SIGTERM path exist only inside an allocation. Requires explicit user authorization. | blocked |
| entry O2: launch topology and sacct step count | ALLOCATION | Same O1 allocation. Read-only sacct afterwards. No scancel. | blocked |
| entry O3: thread-count sweep, p95 usage, NUMA and GH200 placement | ALLOCATION | Same O1 allocation, with a benchmark run defined by the benchmark owner (ml_engineer). Requires user authorization. | blocked |
| entry R2b: runner does not export EXPERIMENT_RUN_WORKER_MEMORY_BYTES | OWNER | Setting it activates RAM admission for real launches, which changes live launch behaviour. ml_engineer approves the runner change (value from plan_worker_capacity). | blocked |
| entry R2c: memory.current includes reclaimable page cache | ALLOCATION | A working-set measure (memory.current minus inactive_file) needs a live node to confirm. The policy choice is the architect's. | blocked |
| entry R1: shim waits with no deadline | OWNER | A deadline or heartbeat changes semantics for long workers. Architect policy decision. | blocked |
| entry R8b: per-request scratch bandwidth not modelled | ALLOCATION | Needs a small on-node probe of node-local disk inside the O1 allocation. | blocked |

### EXECUTION-DAG — proposed `blocked` (OFFLINE items: 0)

Source: ledger_entries/EXECUTION-DAG.json blocker (B1-live, B1c, B2 to B6) plus item B7 named only in the decision prose.

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| entry B1-live: switch execution main to TaskController | OWNER | Owner-named live switch of the launch path (ml_engineer). | blocked |
| entry B1c: end-to-end offline adapter run on GH200 | ALLOCATION | One GH200 1-GPU allocation (48 CPUs, 512G) with user authorization. | blocked |
| entry B2: real probe and heartbeat (sacct) | ALLOCATION | Same allocation. | blocked |
| entry B3: live capacity from read_inventory() | ALLOCATION | Same allocation. | blocked |
| entry B4: cache identity verifies ARTIFACT-STORE manifests and DATA-SCHEMAS fingerprint | OWNER | Depends on ARTIFACT-STORE item 3 (typed manifest schema, owner decision). Owners: data_scientist_engineer and evidence_reporting_engineer. | blocked |
| entry B5: ScientificOutcome mapping to evaluation outcome records | OWNER | Changes the evaluation outcome schema, which is owned by the EVALUATION-ENGINE owner. | blocked |
| entry B6: transient-I/O classification for retries | OWNER | Architect policy decision. | blocked |
| decision prose B7: writer lock on shared scratch | ALLOCATION | Named in the decision as open but absent from the blocker. A cross-host check needs a two-node allocation. The single-host two-process flock check on Lustre passed (DATA-QUERY tests_executed), so only the cross-host variant remains. | blocked |

### EXPERIMENT-CATALOG — proposed `partial` (OFFLINE items: 3)

Source: ledger_entries/EXPERIMENT-CATALOG.json blocker (B1 to B5).

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| entry B1: base configuration not in design identity for 38 of 45 variants | OFFLINE | Hash the base file (config/features/full_po3_mtf.yaml) in the variant identity in training/configuration/variant_registry.py. This changes design_id for 38 existing variants, so the lead ratifies the identity change before applying it. | partial |
| entry B2: implementation identity covers only hand-declared modules | OFFLINE | Widen the module lists in config/variant_catalog.yaml (encoder, observation, execution, feature_set). This also changes design_id for existing variants, so the lead ratifies it. | partial |
| entry B3: incomplete identities planned without refusal | OWNER | Planner policy decision: refuse or accept plans with incomplete identity. Refusing breaks test_task_graph_has_one_training_node_per_unique_run as written. Lead decides. | partial |
| entry B4: Optuna adapter not implemented (optional) | OWNER | Needs a dependency declaration (optuna) and a predeclared sampler seed, budget and objective. Owner approval. | partial |
| entry B5: resume_id not consumed by any executor | OFFLINE | Wire resume_id into the training runner, variant_ablation_runner and checkpoint reuse. Code work for ml_engineer, offline-testable. | partial |

### ARTIFACT-STORE — proposed `blocked` (OFFLINE items: 0)

Source: ledger_entries/ARTIFACT-STORE.json blocker (8 items).

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| entry item 3: typed attempt and run manifest schema | OWNER | Writers are owned by evaluation and training. Schema decision. | blocked |
| entry item 4: checkpoint manifest and safetensors | OWNER | Learning and training owners decide the format. | blocked |
| entry item 5: unsafe pickle in learning/rl/resume.py | OWNER | Learning owner decides the migration. | blocked |
| entry item 6: stage-local-then-verify before allocation exit | ALLOCATION | Needs a live node-local Slurm allocation. | blocked |
| entry item 7: storage backend interface | OWNER | Choice of backend abstraction. | blocked |
| entry item 8: typed retention classes | OWNER | Retention policy decision. | blocked |
| entry item 9b: durable checkpoint validation | OWNER | Learning owner. No checkpoint validator exists in the artifacts package. | blocked |
| entry item 10: no-evidence-loss audit on real trees | DATA | Real owner evidence roots are not in the repository. | blocked |

### RESULT-REGISTRY — proposed `partial` (OFFLINE items: 3)

Source: ledger_entries/RESULT-REGISTRY.json blocker (7 items).

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| entry item 1: not wired into producers | OFFLINE | checkpoints, resource_samples, findings and feature_sets have schema but no producer. Wire experiments/runs and the training runner to the publish builders (experiments/registry). The entry labels this offline work. | partial |
| entry item 2: code_identity caller-declared | OFFLINE | Verify against a source tree hash in experiments/registry. The entry labels this offline work; the full typed manifest depends on ARTIFACT-STORE item 3. | partial |
| entry item 3: query CLI not on qrl-experiment | OWNER | Lead entrypoint decision. | partial |
| entry item 4: duckdb 2.0.1 not declared | OWNER | Dependency declaration needs owner approval (shared with DATA-QUERY item 5). | partial |
| entry item 5: Lustre flock writer lock not tested | DONE | Evidence: DATA-QUERY entry tests_executed, two-process writer_lock probe on /scratch/work/nguyenl37 (lustre, flock): busy while held, acquired after release, 2 trials (logs/agents/data_scientist_engineer/2026-11-27_data-query-offline/flock_lustre_probe.log). The cross-host variant stays with DATA-QUERY item 7 (ALLOCATION). | partial |
| entry item 6: CSV, JSON and Markdown outputs not regenerated from the registry | OFFLINE | Regenerate from the registry query in experiments/registry. The entry labels this offline work. | partial |
| entry item 7: rebuild cost not benchmarked | ALLOCATION | One bounded CPU allocation through the resource operator. | partial |

### EVALUATION-ENGINE — proposed `blocked` (OFFLINE items: 0)

Source: ledger_entries/EVALUATION-ENGINE.json blocker (6 items).

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| entry item 10: episode snapshot and restore not exposed through PyO3 | DONE | The blocker is closed. NATIVE-ENVIRONMENT entry item_status 8 closed: PyO3 snapshot() and TradingEnvironment.restore() (native/python/src/environment.rs), with determinism tests. The entry's reference to NATIVE-ENVIRONMENT blocker 8 is stale. | blocked |
| entry item 2b: rollout ledgers, inference reference, external comparator | OWNER | The research owner decides which baselines and comparators are scientific. | blocked |
| entry item 3: decision, order, fill, risk and exit-reason tables in schema v1 | OWNER | Changes the shared schema. Owner decision. | blocked |
| entry item 6: execution cost, latency and ambiguity stress variants | OWNER | Needs the execution model owner's semantics. | blocked |
| entry item 7: DuckDB or Polars aggregation equivalence | OWNER | The equivalence test needs the owner's chosen engine. | blocked |
| entry item 11: benchmark of the evidence path | ALLOCATION | One bounded Slurm CPU allocation through the resource operator spool. | blocked |

### RESEARCH-STATISTICS — proposed `partial` (OFFLINE items: 1)

Source: ledger_entries/RESEARCH-STATISTICS.json blocker (10 items).

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| entry item 1: independent review of research claims | OWNER | Read-only independent review that the lead assigns (plan acceptance gate). This stream may not accept its own claims. | partial |
| entry item 2: prior reset numerical claims not reused | OWNER | Lead names the register source and its digests. The check itself is offline once the register exists. | partial |
| entry item 3: sensitivity analyses (cost, regime, exposure, no-trade) | OWNER | Needs predeclared stress variants (EVALUATION-ENGINE item 6, owner decision). | partial |
| entry item 4: SciPy not declared | OWNER | Dependency declaration (scipy in pyproject.toml and uv.lock) with owner approval, then an equivalence test against the NumPy routines. | partial |
| entry item 5: validators not wired into any pipeline | OFFLINE | Wire validate_study_design and build_selection_log (evaluation/metrics/study_design.py) into an entry point that loads the design record and passes the frozen exposed window. The lead names the design-record location (proposed config/research/designs/). | partial |
| entry item 6: existing empirical studies have no design record | OWNER | Research lead and user freeze each design before any outcome is inspected. Scientific gate. | partial |
| entry item 7: no reconciled evidence producer | OWNER | ARTIFACT-STORE and EVALUATION-ENGINE owners. | partial |
| entry item 8: engineering throughput benchmarks not run | ALLOCATION | One bounded allocation through the resource operator. | partial |
| entry item 9: pre-existing RESULT-REGISTRY test failures | DONE | Evidence: RESULT-REGISTRY entry fix_attempt_identity (resume_id added to run_attempts) and tests_executed: 82 passed in the four result_registry test files, after 23 failed and 8 errors before the fix. | partial |
| entry item 10: registry base commit reference | OWNER | Lead confirms which SHA the ledger cites (f13c8f0b is not an ancestor of main-native; 23cc4dd6 is). | partial |

### EVIDENCE-GENERATION — proposed `partial` (OFFLINE items: 3)

Source: ledger_entries/EVIDENCE-GENERATION.json blocker (3 items).

| Item | Class | Reason | Proposed status |
|---|---|---|---|
| entry item 1: no evidence bundle from production manifests | OFFLINE | Depends on RESULT-REGISTRY item 1 and RESEARCH-STATISTICS item 5, both offline. The entry names build_bundle, which this worktree does not contain at base 5e95e0a2, so confirm which branch holds it before implementing. | partial |
| entry item 2: figure export from canonical views not exercised | OFFLINE | No dedicated test of the LaTeX and plotting paths. Offline test in the evidence render path (CSV, Markdown, LaTeX). | partial |
| entry item 3: reconciliation against real manifests not run | OFFLINE | Depends on item 1. Code path is offline; run it once producers exist. | partial |

## Stale or inconsistent records found

- NATIVE-EXECUTION item 4 cites DATA-SCHEMAS item 5 as open; the DATA-SCHEMAS entry records item 5 closed with fixture evidence.
- EVALUATION-ENGINE item 10 cites NATIVE-ENVIRONMENT blocker 8 as open; NATIVE-ENVIRONMENT item_status 8 is closed (PyO3 snapshot and restore).
- RESULT-REGISTRY item 5 (Lustre flock) and RESEARCH-STATISTICS item 9 (failing registry tests) have evidence in other entries and are marked DONE.
- NATIVE-EXECUTION ledger row lists 13 items; its entry lists 11 renumbered items. Ledger items 5, 7, 11 and 13 are closed per the entry and are marked DONE.
- ROLLOUT-BUFFERS ledger row lists items 3, 4 and 6; the entry closes them at offline scope (marked DONE). Their production wiring remains under item 1.
- EXECUTION-DAG decision names B2 to B7; B7 (scratch writer lock) is not in the blocker and is included from the decision prose.
- DATA-SCHEMAS entry notes the triage row and plan cite market_data/coverage.py, which does not exist; coverage reporting lives in quality_audit.py. Not an item.
- EVIDENCE-GENERATION names build_bundle; the function is not in this worktree at base 5e95e0a2, so it may sit on a stream branch.
- Four packages have no entry (DATA-INGESTION, FEATURE-KERNELS, LEARNER-CONTRACT, NATIVE-DOMAIN): classified from ledger rows and DECISIONS only.
- FEATURE-KERNELS and DATA-INGESTION: plan acceptance items (per-feature differential tests; I/O benchmark) are not in their ledger rows beyond the items listed; the lead may want them checked.

## Machine-readable output

`planning/native_modernization/triage/partial_audit.json`: one object per item with package, item, class, reason, proposed_status.

