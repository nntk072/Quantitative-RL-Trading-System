# Native modernization: one plan

This is the single plan. It replaces the separate files. Sections:

1. Execution plan for the multi-language framework (phases, files, commands, dependencies, allocations, package status).
2. Scope from the architecture plan (the original work-package specifications, unchanged).
3. Plan addendum 01 (measurement acceptance, CPU-only work, decided items, GPU-gated items).
4. Decisions in force (numbered list; full text in the local decisions log).

Where two sections disagree, section 1 governs execution, section 2 governs scope, and section 3 amends the measurement wording in both.

---

## 1. Execution plan


Date: 2026-12-03. Branch: `main-native`. Source of scope: `ARCHITECTURE_MODERNIZATION_PLAN.md` (sections 3–7). This file is the execution plan: it maps every package to files, commands, environments, dependencies, allocations, status and exit criteria. Where this file and the architecture plan differ, this file governs execution and the architecture plan governs scope.

## 0. Purpose and rules

- Build a framework in which each part uses the language that fits it: Rust for hot numerical and state-machine code, PyO3 as the only Rust↔Python boundary, Python for configuration, orchestration and research, Parquet/Arrow as data, DuckDB as the analytic read model, PostgreSQL for control-plane state.
- Behaviour must match the current Python reference (parity on fixtures and traces) before any Rust path becomes default. Performance is claimed only from measured runs that satisfy `PERFORMANCE-POLICY`.
- Dependency changes in `main-native` are allowed and recorded in this file (section 4). No change is made on `main`.
- No package is marked accepted without evidence for every acceptance item in its section. Statuses are recorded in `work_package_ledger.json`; this file is the plan they follow.
- Research integrity rules apply: no selection on the exposed 2026 reporting interval; train/validation only for tuning; every research claim traces to immutable artifacts.
- Live broker work is out of scope. Paper and mock only (owner decision 47).
- GPU-gated work is listed in section 7 and is not part of the offline completion gate.

## 1. Environment

| Item | Value |
|---|---|
| Worktree | `/scratch/work/nguyenl37/worktrees/main-native` (branch `main-native`) |
| Python env (x86) | `/scratch/work/nguyenl37/Quantitative-RL-Trading-System/.venv-x86/bin/python` (shared; add packages only through section 4 process) |
| Python env (ARM) | `.venv-arm` — do not touch (another agent uses it) |
| Rust toolchain | rustup `1.100.0` (`~/.cargo/bin`); pinned by `rust-toolchain.toml` |
| C toolchain | Login node has `/usr/bin/gcc`. Compute nodes (`pht*`) have `ld` but no `cc` (verified). Fix in Phase 0 (section 3.1) |
| PostgreSQL | pgserver 0.x binaries in `/scratch/work/nguyenl37/infra/venv-pg`, data in `/scratch/work/nguyenl37/infra/pgdata` (outside repo) |
| Metrics | stdlib endpoint `live/operability/endpoint.py`, loopback 127.0.0.1:9464 |
| Logs | `logs/agents/<role>/<date>_<task>/` in the worktree (gitignored) |

## 2. Allocation policy (Triton)

- Run every new `srun` from a named tmux session on the login node. Use `--immediate=60`.
- Reuse an existing allocation before requesting a new one (`srun --jobid=<id> --overlap` for tests and short steps).
- Never run `scancel` unless the user names the job ID in that instruction.
- One long shell per task rather than bursts of short jobs.
- CPU jobs: partitions `batch-skl` (preferred), `batch-csl`, `batch-milan`. Memory ≤ 64 G unless a phase states more.
- GPU jobs: only in section 7, and only after explicit approval.
- Time budget per phase is in section 6. Allocation time is not spent on measurements that do not decide anything.

## 3. Phases

Each phase has: scope (files), tests, commands, evidence, exit criteria. A phase exits when every exit criterion has a recorded artifact.

### 3.1 Phase 0 — Baseline and toolchain

Scope:
- Make Rust compile on compute nodes. Option A (preferred): a build-only `cc`/`c++` wrapper using `ziglang` in `/scratch/work/nguyenl37/infra/toolchain`, set via `CC`, `CXX` and `CARGO_TARGET_<triple>_LINKER` in a sourced env file under `logs/`. Option B: build the Rust workspace on the login node (build only, not test runs).
- Verify: `cargo build --workspace` and `cargo test --workspace` on the chosen host.
- Baseline Python gates on `main-native`: `pytest tests/unit/native_* tests/integration -k native`, `ruff format --check`, `ruff check`, `mypy` on changed files.

Commands (copy-run):
```
export PATH=$HOME/.cargo/bin:/usr/bin:/bin:$PATH
cd /scratch/work/nguyenl37/worktrees/main-native
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Exit: Rust fmt, clippy and tests green; Python native tests green; logs saved.

### 3.2 Phase 1 — Language boundaries and parity (packages: NATIVE-TOOLCHAIN, SEMANTIC-ORACLE, NATIVE-DOMAIN, NATIVE-EXECUTION, NATIVE-DECISIONING)

Scope (Rust crates under `native/`, Python binding `native/python`):
- `native/domain`: units, instrument, order/fill/position/account, risk floor, ledger events, session clock.
- `native/execution`: event clock, ordering, fill policies, pending orders, stops/targets, costs, forced exit.
- `native/decisioning`: action schema, candidate geometry, setup currency, identity, observation names/order.
- `native/python`: PyO3 binding `qrl_native` only; no business logic.

Required semantic work:
- Oracle fixtures (SEMANTIC-ORACLE): hand-calculated cases for timing, bid/ask, spread, fees, slippage, lot/tick rounding, partial fill, cancel/replace, no-trade, equity/margin, daily reset and breach latch, gap/ambiguous bars, session mask, reward components, terminal/truncation. Stored under `tests/unit/native_*/fixtures/` with version tags.
- NATIVE-DOMAIN: checked integer/fixed-point arithmetic; property tests (conservation, non-negative quantities, closed-position consistency, serialization round trip).
- NATIVE-EXECUTION: event-by-event equality with the Python reference on the same semantics; explicit semantic version for any change.
- NATIVE-DECISIONING: fixed-action tapes match for all supported action schemas; invalid shape/value/mask fails closed.

Tests:
- Python/native parity: `tests/unit/native_environment/test_*_parity.py`, `tests/unit/native_domain/`, `tests/unit/native_execution/` (create missing directories; each parity test loads the same fixture for both sides).
- Rust unit and property tests: `cargo test -p qrl-domain -p qrl-execution -p qrl-decisioning`.
- Commands: `pytest -q tests/unit/native_environment -p no:cacheprovider` and `cargo test --workspace`.

Exit: every oracle case passes in Python and Rust; parity suites green; no `unsafe` outside the FFI boundary (audit file `UNSAFE_AUDIT.md`); no silent golden updates (each golden change has a decision entry).

### 3.3 Phase 2 — Environment and batching (packages: NATIVE-ENVIRONMENT, BATCHED-ENVIRONMENT, SHARED-DATA-ABI)

Scope:
- `native/environment`: one `EnvironmentState`; `reset`, `step`, `snapshot`, `restore`, `close`; immutable dataset view.
- `native/python`: batch API `BatchTradingEnvironment` with `reset(indices, seeds)`, `step(actions, active)`, `snapshot`, `restore`, `drain_events`, `close`; typed numpy arrays; shape and dtype validated before execution.
- `simulation/environment/{bundles,shared_bundle,market_view,worker}.py`: `DatasetView` shared read-only across workers; measured RSS/PSS per worker.

Tests:
- 1 vs N fixed-action replay equality; independent resets; deterministic ordering; soak (15 min, current RSS flat — already measured once, decision 40); data-race stress (new: repeated parallel `step` under the Rayon pool, 20 runs, no mismatch).
- Integration: `tests/integration/native_environment/test_env_full_episode.py` runs a full training-window episode through `TradingEnv` facade and compares the ledger with the Python reference.

Measurements (CPU, one allocation, section 6 budget): throughput sweep (batch 1, 8, 64, 512 × threads 1, 2, 4, 8) — done once (decision 24); repeat only if the code changes.

Exit: parity and integration green; sweep recorded for the current code; memory scaling measured with `DatasetView` shared.

### 3.4 Phase 3 — Data as a database (packages: DATA-SCHEMAS, DATA-INGESTION, DATA-QUERY, CAUSAL-FEATURE-GRAPH partial)

Scope:
- Schemas: `market_data/arrow_schemas.py` (quote, trade, bar, instrument, calendar, event, feature row). UTC int64 timestamps with explicit unit, `event_time`, `available_at`, `source_sequence`, `instrument_id`, `source_id`, `schema_id`.
- Ingestion: `market_data/loading/*`, `market_data/partitioned_bars.py` (partitions `source/instrument/event_kind/date`, file size 128–512 MiB, identity-named directories). Atomic publish (temp → rename), idempotent re-runs.
- Query: `market_data/dataset_sql.py` (DuckDB read model), `market_data/dataset_views.py` (coverage, quote quality, bar gaps, feature coverage). Parameterized SQL only.
- Calendar: `config/ny_session_schedule.csv` (decision 19); time-zone table `native/decisioning/fixtures/ny_tz_transitions_v1.json` (decision 20).

Reference data already produced (keep as evidence):
- Tick reconciliation: 56,245,046 rows, 0 unexplained (`planning/native_modernization/data_schemas/tick_reconciliation_pre2026.json`).
- Quote publish: 56,245,046 rows, read back equal by count (`quote_publish_pre2026.json`).
- Bar parity pre-2026 training window: 1,234,015 rows, round trip equal by count (`ingestion_parity_pre2026.json`).
- Query benchmark: Polars vs DuckDB, both agree on results (`query_benchmark_pre2026.json`); DuckDB kept (decision 21).

Tests:
- Value-level equality (new): compare every published quote and bar partition against the CSV source for a sampled set of days and the full M1 set (row-wise hash per day); count-only checks are not sufficient.
- DST, close-time, missing data and duplicate cases: `tests/unit/market_data/test_dst_*` (create).
- DuckDB views vs independent pandas values: `tests/unit/market_data/test_dataset_views_vs_pandas.py` (create).
- Crash/rebuild: delete the read model, rebuild, compare counts.

Exit: value-level parity on all partitions; views match pandas; read model rebuild deterministic; calendar and tz table tests green. Open items recorded: calendar provider confirmation (decision 19 status) — recorded as unconfirmed, does not block.

### 3.5 Phase 4 — Features and kernels (packages: CAUSAL-FEATURE-GRAPH, FEATURE-KERNELS)

Scope:
- `features/pipeline/`: typed feature nodes (`node_id`, version, dependencies, lookback, availability rule, output dtype/units, validity policy, fit scope, implementation hash). DAG validation (cycles, missing deps, duplicate outputs, illegal cross-split state).
- `features/kernels/`: Polars rolling kernels (`polars_rolling.py`) and differential check (`differential.py`); native kernels only for measured hot spots.
- Default feature backend stays pandas (decision 34 — switching changes stored values; needs owner approval for a switch; not part of this plan's exit).

Tests:
- Future-append and prefix invariance; held-out perturbation; higher-timeframe completed-bar rule; embargo/purge; warm-up and null cases; batch vs streaming equality; incremental vs full build equality; cache invalidation on data, code or config change.
- Kernel reference: Polars within 1e-12 of extended-precision reference (accepted, decision 34); pandas outside bound (recorded).

Exit: DAG tests green; registered feature sets resolve with unchanged names, order and masks; kernels accepted per reference result; no stale cache accepted.

### 3.6 Phase 5 — Identity, resources and execution graph (packages: EXPERIMENT-CATALOG, RESOURCE-RUNTIME, EXECUTION-DAG, LEARNER-CONTRACT partial)

Scope:
- `training/configuration/variant_resolution.py`: legacy full-PO3 variants keep their pre-B1 design IDs (`LEGACY_BASE_IDENTITY_VARIANTS`, 38 names); new variants hash the base config (decision 45). Done; tests in `tests/unit/training/test_legacy_base_identity.py` (passing).
- `compute/slurm/`: `inventory.py` (cgroup, affinity, Slurm binding, memory current/peak); `worker_dispatch.py` (one persistent manager per node, no per-worker srun). Done: inventory decodes (decision 41, probe v3).
- `experiments/orchestration`, `experiments/runs`: task nodes and controller (not a new scheduler); idempotency keys; crash/duplicate/resume tests.

Tests:
- `pytest -q tests/unit/training/test_variant_registry.py tests/unit/training/test_variant_registry_catalog.py tests/unit/training/test_variant_resolution.py tests/unit/training/test_legacy_base_identity.py` (146 passing, decision 45 run).
- Resource unit fixtures; oversized request rejected; timeout/ready/cancel tests.
- EXECUTION-DAG: cycle rejection, dependency failure propagation, duplicate completion, partial file, resume.

Exit: all variant resolution tests green; DAG tests green; the cross-host writer lock check recorded (decision 37, clock-free).

### 3.7 Phase 6 — Artifacts, registry, control plane, observability (packages: ARTIFACT-STORE, RESULT-REGISTRY, PRODUCTION-CONTROL-PLANE, OPERABILITY, LIVE-CONTRACT, FINAL-PRODUCT-APPLICATION)

Scope:
- Artifacts: `artifacts/{identity,manifest,atomic,layout,retention,promotion}.py`. Immutable SHA-256 blobs; attempt/run manifests; stage-then-verify (decision 39: 29 of 29 verified on a real allocation).
- Registry: `experiments/registry/` (DuckDB rebuildable projection; canonical manifests are truth). Rebuild cost recorded (decision in `registry_rebuild_benchmark.json`).
- Control plane: `live/control_plane/` with migrations `0001_init.sql` applied to PostgreSQL (decision 49). Repository exercise passed (second owner refused; intents, fills, outbox idempotent).
- Operability: `live/operability/endpoint.py` (stdlib `/metrics`, 2 tests passing), `metrics.py`, `slo.py`, `halt.py`, `logging.py`. SLO verdicts pass on control-plane counts (decision 50).
- Live: `live/contract/`, `live/app.py` — paper and mock only (decision 47). No broker adapter.

Tests:
- Artifacts: interrupted write, disk full, duplicate publish, checksum corruption, concurrent attempt recovery (create the missing ones).
- Control plane integration: `tests/integration/live/test_control_plane_postgres.py` (create): runs against the PostgreSQL DSN from `live/control_plane` config; skipped without DSN, required in the integration gate.
- Endpoint integration: scrape `/metrics` and evaluate SLOs from a live counter set.

Exit: artifact and registry tests green; control-plane integration green against PostgreSQL; `/metrics` scrape and SLO integration green. Operator role grants for `qrl_app` documented in `docs/operations/runbooks/database_restore.md` and applied on the PostgreSQL instance.

### 3.8 Phase 7 — Learner and rollout (packages: LEARNER-CONTRACT, ROLLOUT-BUFFERS CPU part)

Scope:
- `learning/rl/agent.py`, `hybrid.py`, `callbacks.py`: frozen-batch fixtures for PPO and SAC (hybrid log_prob, entropy, masks, advantages, clipping, target networks, replay sampling).
- `learning/rl/rollout_buffer` (create if absent): preallocated typed buffers `[time, env, ...]`, episode boundaries, terminal observations, hidden state, policy version. CPU path only.

Tests:
- Frozen-batch tests (CPU); checkpoint round trip; GAE/returns equality with reference; no overwrite while learner reads buffer.
- Integration: terminal observations and masked hybrid actions through one learner update.

Exit: CPU frozen-batch and integration tests green. CUDA guard, GPU transfer timings and learner GPU timings are section 7.

### 3.9 Phase 8 — Evaluation, statistics and evidence (packages: EVALUATION-ENGINE, RESEARCH-STATISTICS, EVIDENCE-GENERATION)

Scope:
- `evaluation/ledger/` (v1 tables, store, derive) and `evaluation/rollout/` (ledger episodes); batch vs serial parity over independent chronological episodes.
- `research_tools/` study pre-registration, paired comparisons, bootstrap CI, selection log proving the locked window is excluded.
- Evidence index: machine-generated map from claims to tables, figures and manifests.

Tests:
- Ledger reconciliation (orders, fills, risk rows, exits); metrics cross-check against an independent calculation; known-answer CI tests; denominator and missingness checks; selection-log test.
- Evidence path benchmark recorded (decision in `evidence_path_benchmark.json`, all round trips exact).
- Independent review of research claims: done once (read-only reviewer; corrections C1–C10 logged). Re-run after Phase 8 changes.

Exit: ledger, statistics and evidence tests green; evidence bundle regenerates identically from the same manifest.

### 3.10 Phase 9 — Integration, regression and release gate (packages: INTEGRATED-BENCHMARK CPU part, QUALITY-AND-SECURITY, SCIENTIFIC-RELEASE gates)

Scope:
- One end-to-end paper-mode scenario on a CPU allocation: data store → native environment → control plane → metrics endpoint → evaluation ledger → evidence index. One summary JSON.
- Regression: rerun the parity, data, identity, control-plane and evaluation suites.
- Quality: Ruff, Mypy, pytest, architecture tests, Cargo fmt/clippy/test, `cargo audit` (dependency audit), proptest where present.

Tests and commands:
```
pytest -q tests/integration/framework -p no:cacheprovider   # new scenario (create)
pytest -q tests/unit tests/integration -p no:cacheprovider -k "native or market_data or live or training or evaluation" 
ruff format --check . && ruff check .
mypy <changed files>
cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace
```

Exit: end-to-end scenario green; regression green; quality checks logged; release gate reports which items are offline-qualified and which remain GPU-gated.

## 4. Dependencies (allowed in `main-native`)

Approved by the owner for `main-native` only. Each is recorded in `pyproject.toml` / `uv.lock` (main-native), with the reason:

| Package | Use | Declared where | Status |
|---|---|---|---|
| duckdb | read model and analytic views | pyproject, uv.lock, requirements | declared (Update 43) |
| polars | rolling kernels, scans | pyproject | declared |
| maturin | build `qrl_native` wheel | build-system only | installed in `.venv-x86` |
| nautilus-trader 2.0.0rc6 | engine-reuse comparator (trial) | trial extras, not core deps | installed in `.venv-x86`; must be declared in an extras group or removed |
| pgserver, psycopg | local PostgreSQL for control-plane integration | dev/test extras | installed only in `infra/venv-pg` (outside repo); declare in test extras |
| ziglang | build-only C compiler wrapper for Phase 0 | build tooling only, not runtime | installed in `infra/venv-pg` |

Rule: no dependency enters the runtime path without a parity or integration test that exercises it. Anything not listed needs a decision entry and a test.

## 5. Verification matrix

| Layer | Test kind | Location | Gate |
|---|---|---|---|
| Rust domain/execution/decisioning | unit, property | `native/*/tests`, `cargo test` | Phase 1 |
| PyO3 binding | parity | `tests/unit/native_environment` | Phases 1–2 |
| Environment | integration full episode | `tests/integration/native_environment` | Phase 2 |
| Data | value-level parity, DST, views | `tests/unit/market_data`, `tests/integration/market_data` | Phase 3 |
| Features | invariance, streaming, cache | `tests/unit/features` | Phase 4 |
| Identity | legacy IDs, resolution | `tests/unit/training` | Phase 5 |
| Artifacts/registry | interruption, rebuild | `tests/unit/artifacts`, `tests/unit/experiments` | Phase 6 |
| Control plane | PostgreSQL integration | `tests/integration/live` | Phase 6 |
| Metrics | endpoint scrape, SLO | `tests/unit/live`, `tests/integration/live` | Phase 6 |
| Learner | frozen batch (CPU) | `tests/unit/learning` | Phase 7 |
| Evaluation | ledger reconciliation | `tests/unit/evaluation` | Phase 8 |
| End to end | paper scenario | `tests/integration/framework` | Phase 9 |

## 6. Allocation budget and schedule

| Phase | Allocation need | Hours (CPU) | Notes |
|---|---|---|---|
| 0 | none or login build | 0–1 | wrapper test on one node |
| 1 | reuse overlap steps | 1 | Rust tests |
| 2 | reuse overlap steps | 1 | environment integration |
| 3 | reuse overlap steps | 2 | value-level parity on full partitions (memory ≤ 32 G) |
| 4 | reuse | 1 | feature tests |
| 5 | reuse | 0.5 | identity tests |
| 6 | reuse + PostgreSQL local | 1 | control-plane integration |
| 7 | reuse | 1 | CPU frozen batch |
| 8 | reuse | 1 | evaluation and evidence |
| 9 | one long allocation (6 h) | 6 | end-to-end scenario and regression |

Total CPU: about 15 hours, most of it in Phase 9 and Phase 3. Allocations are requested once per phase where possible.

## 7. GPU-gated items (not in this plan's exit)

- NATIVE-TOOLCHAIN: aarch64 wheel build on a GH200 node.
- BATCHED-ENVIRONMENT item 8b: cross-platform build on an aarch64 host.
- LEARNER-CONTRACT: CUDA device-side guard.
- ROLLOUT-BUFFERS and LEARNER-OPTIMIZATION: GPU transfer and timing runs.
- PERFORMANCE-BASELINE: GPU learner benchmark.
- RESOURCE-RUNTIME item O3: thread sweep and NUMA placement on GH200.
- EXECUTION-DAG item B1c: end-to-end run on a GH200 allocation.
- INTEGRATED-BENCHMARK 2M-transition timed run and SCIENTIFIC-RELEASE 20M campaign.

These run only after the offline exit above, and only with explicit authorization.

## 8. Package mapping and status

Status legend: A = accepted in ledger; O = offline work done, acceptance evidence partly recorded; P = in progress; N = not started in this plan.

| Package | Phase | Files (main-native) | Status | Remaining to exit |
|---|---|---|---|---|
| BASELINE-AUDIT | 0 | ledger evidence | A | none |
| SEMANTIC-ORACLE | 1 | native fixtures | A | none |
| PERFORMANCE-POLICY | 9 | promotion matrix | A | apply to final benchmark |
| SHARED-DATA-ABI | 2 | `simulation/environment/shared_bundle.py` | A | none |
| QUALITY-AND-SECURITY | 9 | CI scripts | A | rerun at end |
| NATIVE-TOOLCHAIN | 0 / 7 | `native/`, Cargo | P | Phase 0 compile; aarch64 is GPU-gated (section 7) |
| NATIVE-DOMAIN | 1 | `native/domain` | P | property tests; exact trace parity |
| NATIVE-EXECUTION | 1 | `native/execution` | P | event-by-event parity; ordering under batching |
| NATIVE-DECISIONING | 1 / 3 | `native/decisioning`, tz fixture | P | Rust session-clock port reading `ny_tz_transitions_v1.json`; parity |
| NATIVE-ENVIRONMENT | 2 | `native/environment` | P | full-episode parity; env switch behind facade |
| BATCHED-ENVIRONMENT | 2 | `native/python` batch API | P | sweep done; race stress run; 8b is GPU-gated |
| LEARNER-CONTRACT | 7 | `learning/rl/` | N | CPU frozen batch; CUDA part GPU-gated |
| ROLLOUT-BUFFERS | 7 | `learning/rl/` (create buffer) | N | CPU buffer and tests; GPU transfer GPU-gated |
| LEARNER-OPTIMIZATION | 7 | benchmark harness | N | GPU-gated |
| PERFORMANCE-BASELINE | 9 | benchmark CLI | N | GPU learner benchmark gated; CPU workloads in Phase 9 |
| ENGINE-REUSE-TRIAL | 1 | `planning/native_modernization/engine_reuse/` | P | nautilus parity re-run passed (390/390); declare extra |
| DATA-SCHEMAS | 3 | `market_data/arrow_schemas.py` | P | value-level parity; calendar provider confirmation recorded |
| DATA-INGESTION | 3 | `market_data/loading/`, `partitioned_bars.py` | P | value-level parity; warm I/O timing |
| DATA-QUERY | 3 | `market_data/dataset_sql.py`, `dataset_views.py` | P | views vs pandas tests; feature-row publisher wiring (decision 30) |
| CAUSAL-FEATURE-GRAPH | 4 | `features/pipeline/` | P | DAG tests; owner items recorded (decision 46) |
| FEATURE-KERNELS | 4 | `features/kernels/` | P | Polars accepted; default backend stays pandas (decision 34) |
| EXPERIMENT-CATALOG | 5 | `training/configuration/variant_resolution.py` | P | legacy rule done (decision 45); catalog matrix tests |
| RESOURCE-RUNTIME | 5 | `compute/slurm/` | P | per-task working set (done, probe v3); O3 GPU-gated |
| EXECUTION-DAG | 5 | `experiments/orchestration`, `experiments/runs` | P | DAG failure-recovery tests; B1c GPU-gated |
| ARTIFACT-STORE | 6 | `artifacts/` | P | interruption and corruption tests |
| RESULT-REGISTRY | 6 | `experiments/registry/` | P | rebuild tests; producer wiring |
| PRODUCTION-CONTROL-PLANE | 6 | `live/control_plane/` | P | PostgreSQL integration test in repo; `qrl_app` grants |
| OPERABILITY | 6 | `live/operability/` | P | endpoint integration test in repo |
| LIVE-CONTRACT | 6 | `live/contract/` | P | paper and mock integration |
| FINAL-PRODUCT-APPLICATION | 6 | `live/app.py` | P | paper run through app |
| EVALUATION-ENGINE | 8 | `evaluation/ledger/`, `evaluation/rollout/` | P | batch vs serial parity; ledger reconciliation |
| RESEARCH-STATISTICS | 8 | `research_tools/` | P | known-answer CI tests; selection log |
| EVIDENCE-GENERATION | 8 | `research_tools/` | N | evidence index generator |
| INTEGRATED-BENCHMARK | 9 (CPU) / 7 (GPU) | benchmark runner | N | CPU scenario in Phase 9; 2M timed run GPU-gated |
| SCIENTIFIC-RELEASE | 9 | release gate | N | offline gates only; 20M campaign GPU-gated |

Blocked-by-policy items (do not work on these in this plan): none beyond section 7.

## 9. Decisions in force (from `DECISIONS.md`)

- 19: session calendar = `config/ny_session_schedule.csv` (provider confirmation open, recorded).
- 20: time-zone table = recorded tzdata transitions.
- 21 / 36: DuckDB is the read path.
- 23 / 34: Polars kernels accepted against reference; default backend stays pandas.
- 24 / 40: batched throughput sweep and soak recorded; no leak.
- 26 / 38: nautilus parity re-run passed; earlier 34x comparison withdrawn.
- 28 / 41 / 43: working set = anon + active_file; cgroup scopes explained.
- 37: cross-host writer lock, clock-free check passed.
- 45: legacy full-PO3 IDs preserved; new variants hash base.
- 47: production paper and mock only.
- 49: PostgreSQL control-plane schema applied.
- 50: monitoring is the stdlib endpoint.

## 10. Risks and rollback

| Risk | Mitigation | Rollback |
|---|---|---|
| Compute nodes lack C compiler | Phase 0 wrapper; build-only on login node | Build on login node |
| Rust path diverges from Python | Parity suites gate every merge | Keep Python reference as default |
| Allocation expires mid-run | Phase 9 uses one 6 h allocation with checkpointed output | Rerun the failed stage only |
| Registry or PostgreSQL state corrupt | Canonical manifests are truth; registry rebuilt; DB restore runbook | Rebuild projection; restore DB from dump |
| Dependency conflict in `.venv-x86` | Dependencies declared in extras; trial packages isolated | Remove trial package; re-run gates |
| Performance claim not met | PERFORMANCE-POLICY thresholds decide; no default switch without them | Keep reference backend |

## 11. Exit criteria for the framework

1. Phases 0–6 and 8–9 exit criteria met with recorded artifacts.
2. Phase 7 CPU criteria met; CUDA and GPU timing items listed in section 7 remain explicitly gated.
3. Ledger statuses updated only for packages whose section-8 remaining items are done.
4. Every new dependency has a declaration (section 4) and a test that exercises it.


---

## 2. Scope: architecture modernization plan (original, unchanged)


**Execution plan for a coding agent | 2026-11-25 | Scope: entire research-to-production platform**

Baseline: `nntk072/Quantitative-RL-Trading-System`, `main`, `6755417ee789fd82aa2c536d71dce2e3ff07c481`. [Pinned source](https://github.com/nntk072/Quantitative-RL-Trading-System/tree/6755417ee789fd82aa2c536d71dce2e3ff07c481). If HEAD has advanced, record the new SHA and diff against this baseline before applying this plan. This is a proposed implementation specification, not a claim that the proposed components already exist, that performance has been measured, or that the entire repository has been audited.

## 0. Agent objective and execution contract

Build a correctness-first, high-performance quantitative research platform with reusable native trading/simulation kernels, efficient data and storage, optimized RL training, a resource-aware experiment runtime, reproducible statistical evaluation, and a separately gated production platform. Use established open-source implementations wherever they reduce work without weakening domain semantics. Large refactors are authorized as a design approach; no requirement to minimize diff size. Preserve public interfaces only where they serve real consumers, documented compatibility, or reproducibility. Remove redundant implementations after verified migration, not before. Do not confuse maximizing resource utilization with maximizing scientifically valid experiments per GPU-hour.

Read `AGENTS.md`, `.agents/architecture.md`, applicable `.agents/rules/`, and current source and tests. Retain the existing repository's authority for permission, operating rules, and research methodology. This plan does not authorize commits/pushes, deleting artifacts, spending money, real orders, deployment, changing Slurm limits, or canceling Slurm jobs. Never execute `scancel`. Keep all heavy work inside the authorized compute allocation. No per-variant short Slurm steps. Preserve existing work and active runs; do not change code beneath a running process. Use a separate pinned checkout/worktree if authorized by repository rules; otherwise defer conflicting modifications until safe. Do not create unnecessary branches, duplicated experiment implementations, or repeated agent plans. Keep one plan, one machine-readable completion ledger, and one evidence index. Follow actual user authorization for final commit/push; no incremental pushing by default.

### 0.1 Mandatory invariants (INV)

- INV-DATA: UTC canonical event time plus source clock, availability time, stable tie-breaker and source identity; no incomplete higher-timeframe data; no backward fill or implicit future inputs; session labels are masks, not row deletion; retain explicit missing intervals; train-only fitted state; purged chronological folds with label horizon and embargo; locked/exposed 2026 reporting data never used for tuning, pruning, checkpoint selection or performance-driven redesign of scientific semantics.
- INV-DOMAIN: action request, intent, order, fill and position are distinct. Explicit units, tick/lot sizes, rounding, costs, bid/ask, account currency, risk floors, daily reset and breach latches; no weakened hard limits. Preserve current event ordering: advance and mark existing positions, process protective levels, then apply the current action at its declared fill point. A new position must not see earlier price movement. Ambiguous intrabar paths must be declared, not fabricated.
- INV-RL: versioned action and observation schemas, field order, candidate IDs, mask polarity, no-trade behavior, reward components, termination/truncation, bootstrapping and policy-version semantics. PPO must remain on-policy; SAC replay behavior must remain declared. Do not alter model/update geometry, exposure or budget merely to claim speed. Distinguish exact, numerical and statistical equivalence.
- INV-EVIDENCE: frozen run design, exact source/config/data/backend/seed identities; preserve negative, invalid, incomplete, breached and no-trade outcomes. All reporting derives from reconciled immutable ledgers; old evidence from before 2026-11-15 clean restart is not a current empirical result. Never relabel exposed data as untouched. An engineering benchmark is not scientific evidence.
- INV-COMPUTE: use live cgroup/Slurm limits, architecture-matched wheels, bounded persistent workers, actual allocated CPU/GPU/RAM, no per-worker `srun`, no rapid retries, no artificial job padding, no destructive cleanup. Default one GH200 per task; only approved resources; current repository limits remain authoritative. Node-local staging must preserve durable copies on scratch.
- INV-OPS: fail closed on invalid configuration, schema mismatch, stale data or ambiguous execution; no silent backend fallback, unchecked unsafe Rust, silent partial success or secret logging. Live deployment is independent of offline scientific readiness.

### 0.2 Completion and acceptance protocol

Every work package below has dependencies, implementation, tests, acceptance and output. The execution ledger records `id`, `scope`, `depends_on`, `gate`, `status`, `base_sha`, `implementation_sha_or_diff_hash`, `changed_paths`, `tests_executed`, `evidence_refs`, `benchmark_ids`, `compatibility`, `blocker`, `decision`, `reviewer`. Status: pending / active / blocked / accepted / rejected_with_evidence / not_applicable_with_evidence. Rejected or not-applicable applies to optional technologies only, not required invariants. Never mark accepted on a plan or an unexecuted test. Use meaningful named task IDs rather than generic phase directories. Evidence has hashes and immutable run IDs; store transient agent work under the existing ignored log layout. Each agent returns exact changed paths, test output and unresolved defects. Integration owner reviews cross-language and research semantics. One final consolidated handoff; preserve all failures.

Gates: **OFFLINE** = blocks native/offline readiness or 20M evidence when affected; **BENCH** = engineering qualification before switching defaults; **PRODUCTION** = separate live gate, not a prerequisite for offline 20M; **PRODUCT** = final website/application gate. Optional technology trials have explicit promotion criteria; failure must result in documented rejection and a viable retained implementation, not an endless rewrite.

## 1. Known starting point and target architecture

Inspected pinned README, `pyproject.toml`, `AGENTS.md`, architecture runtime documents, domain package README files and latest merge diff. Current Python stack includes NumPy, Pandas, PyArrow, PyTorch, Gymnasium, SB3, Backtrader, YAML/OmegaConf. `simulation/environment/` already has shared bundles, typed market views and lifecycle mixins. `experiments/` already resolves comparison families from `config/variant_catalog.yaml`, deduplicates shared arms and generates row-oriented result summaries. `artifacts/` already has identity, manifests, atomic writes and promotion. `compute/slurm/worker_dispatch.py` already supports persistent worker management; latest merge adds dispatch tests. Improve these foundations instead of creating competing registries/schedulers. Existing docs acknowledge numerical evidence was reset on Nov 15; preserve raw CSVs and manifests.

Target: modular monolith on one node for research; native CPU kernels called in process by Python; immutable Parquet/Arrow and mmap datasets; DuckDB analytical read model; existing Slurm manager orchestrates tasks; PostgreSQL only when central concurrent control plane is needed; later live services and website are separate. No mandatory microservices, Kubernetes, Kafka, Redis, ClickHouse or distributed training. Use native crates and Python wrappers with explicit ownership. Proposed paths are design names, not claims they exist:

```
Cargo.toml / Cargo.lock / rust-toolchain.toml
native/
  domain/       # units, clock, account, orders, position, risk, ledger
  execution/    # deterministic event processing, fill/quote models
  features/     # custom causal kernels only
  simulation/   # single + batched environments, observation/reward
  python/       # PyO3 binding, no independent business logic
  benches/      # isolated and integrated native benchmark harness
market_data/ features/ trading/ decisioning/ simulation/ # existing Python APIs
models/ learning/ training/ evaluation/ experiments/ artifacts/ compute/ # existing ownership
integrations/ live/  # broker adapters and separately gated runtime
research_tools/     # evidence/analysis CLI, not duplicate trading engine
apps/               # only final product stage, API and web
```

Crate dependencies: domain -> no higher layers; execution -> domain; features -> typed input contracts; simulation -> domain/execution/features as necessary; Python extension -> public native interfaces. Python dependencies continue existing acyclic package graph. Keep domain types independent from PyO3, Gym, torch, SQL, broker SDK and web. Use one semantics authority per promoted component; Python reference backend may survive only as explicitly identified test oracle or supported variant. Avoid separate default values in Rust: deserialize the resolved typed config from Python, validate again at the boundary. Canonical names remain domain-oriented; no `v1/v2`, `step1`, `final_final`, or temporary package names as permanent architecture. Version schema IDs rather than naming code folders after migration stages.

## 2. External repository reuse strategy

Use upstream packages as pinned dependencies first, selective adaptation second, architecture/test reference third; fork only if required by an unmet extension seam. User prioritizes substance, detailed implementation and adoption over license category or star threshold. Comply with upstream redistribution/notice obligations without using license category as the technical ranking criterion. Do not blindly vendor entire projects. Stars are a rough discovery signal, not evidence of correctness, portability or suitability. Approximate observed public search snapshots (Nov 2026, not live API counts): Polars ~40.3k, DuckDB ~43.3k, NautilusTrader ~31.8k, LEAN ~22.7k, HftBacktest ~5.1k, MLflow ~28.9k, Optuna ~15.1k. Unlisted counts not verified. Other entries are candidate repositories to inspect, not claims of tested compatibility.

| Upstream repository | Decision | Concrete reuse scope | Do not inherit |
|---|---|---|---|
| [nautechsystems/nautilus_trader](https://github.com/nautechsystems/nautilus_trader) | First external engine candidate + architecture reference | Native domain model, event clock, data catalog, execution/backtest/live, adapters; evaluate actual decision-step integration | Exchange matching assumptions as MT5 CFD truth; service overhead in hot loop |
| [nkaz001/hftbacktest](https://github.com/nkaz001/hftbacktest) | Second engine candidate / independent comparator | Tick-event clock, latency models, order state/replay; optional market microstructure research | Crypto order-book queues when only CFD quotes/bars exist |
| [QuantConnect/Lean](https://github.com/QuantConnect/Lean) | Independent behavioral reference | Fill/brokerage models, corporate/time/calendar handling, portfolio accounting | Whole C# runtime as dependency absent measured reason |
| [mementum/backtrader](https://github.com/mementum/backtrader) | Keep existing comparator while useful | Independently supported reference backtests | Treating cross-engine agreement as proof of broker parity |
| [pola-rs/polars](https://github.com/pola-rs/polars) | Adopt for tested ETL | Lazy scans, joins, rolling expressions, Parquet, columnar compute | Reimplementing generic DataFrame algorithms in Rust |
| [duckdb/duckdb](https://github.com/duckdb/duckdb) | Adopt for analytical queries | Parquet scan, SQL views, aggregation, reporting | Multi-process writes to one shared embedded DB; queries in `step()` |
| [apache/arrow-rs](https://github.com/apache/arrow-rs) / [apache/arrow](https://github.com/apache/arrow) | Adopt selectively | Standard schemas, Parquet/Arrow interchange, buffers | Assuming every conversion is zero-copy |
| [PyO3/pyo3](https://github.com/PyO3/pyo3), [PyO3/rust-numpy](https://github.com/PyO3/rust-numpy), [PyO3/maturin](https://github.com/PyO3/maturin) | Adopt | Bindings, batch array views, wheels | Python object per transition, unsound borrowed memory |
| [rayon-rs/rayon](https://github.com/rayon-rs/rayon), [tokio-rs/tokio](https://github.com/tokio-rs/tokio) | Rayon for CPU pool; Tokio for later I/O | Bounded CPU work / async network tasks | Async per numerical loop, nested uncontrolled pools |
| [greyblake/ta-rs](https://github.com/greyblake/ta-rs), [TA-Lib/ta-lib](https://github.com/TA-Lib/ta-lib) | Reference or reuse validated kernels | Standard indicators with explicit warm-up, seeds and null behavior | Proprietary candidate logic replaced by generic indicator |
| [sail-sg/envpool](https://github.com/sail-sg/envpool) | Design/reference, conditional adoption | In-process batched environment pool, bounded threads | Assume arbitrary trading env is plug-and-play |
| [Farama-Foundation/Gymnasium](https://github.com/Farama-Foundation/Gymnasium), [DLR-RM/stable-baselines3](https://github.com/DLR-RM/stable-baselines3) | Retain contracts and learner baseline | Vector API, terminated/truncated, existing PPO/SAC | New default algorithm without parity |
| [pytorch/pytorch](https://github.com/pytorch/pytorch), [pytorch/rl](https://github.com/pytorch/rl), [pytorch/tensordict](https://github.com/pytorch/tensordict) | Retain PyTorch; test TorchRL alternative | Tensor storage, collectors, profilers, compile and losses | Silent changes in masks, policy distribution or GAE |
| [vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) | Reference / selected reusable patterns | Auditable PPO/SAC loops, loss diagnostics, benchmark setup | Copy Atari assumptions or discard current hybrid policy |
| [triton-lang/triton](https://github.com/triton-lang/triton), [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) | Conditional kernel optimization | GPU kernel fusion and reference kernels after profiling | Rewrite working torch operations before evidence |
| [jax-ml/jax](https://github.com/jax-ml/jax), [luchris429/purejaxrl](https://github.com/luchris429/purejaxrl) | Optional all-device benchmark reference | Functional/vectorized environment/learner design | Replace entire ML stack or omit domain fidelity for speed |
| [optuna/optuna](https://github.com/optuna/optuna) | Adopt if search study requires it | Train/validation-only search, trial storage and reproducible proposals | Selection on locked report data |
| [mlflow/mlflow](https://github.com/mlflow/mlflow) | Optional adapter | Tracking UI and model metadata mirror | Duplicate source of truth or mandatory server on HPC |
| [postgres/postgres](https://github.com/postgres/postgres), [sqlalchemy/alembic](https://github.com/sqlalchemy/alembic) | Production/concurrent control plane | SQL transactions, migrations and registry | DB deployment without operational need |
| [apache/datafusion](https://github.com/apache/datafusion), [apache/iceberg](https://github.com/apache/iceberg), [delta-io/delta-rs](https://github.com/delta-io/delta-rs) | Conditional future scale | Native SQL or multi-writer lakehouse if measured | Multiple query engines / lakehouse for modest local datasets |
| [ray-project/ray](https://github.com/ray-project/ray), [dask/distributed](https://github.com/dask/distributed), [snakemake/snakemake](https://github.com/snakemake/snakemake) | Defer unless existing scheduler loses measured trial | Multi-node scheduling / pipeline design | Second scheduler inside Slurm by default |
| [HypothesisWorks/hypothesis](https://github.com/HypothesisWorks/hypothesis), [proptest-rs/proptest](https://github.com/proptest-rs/proptest), [bheisler/criterion.rs](https://github.com/bheisler/criterion.rs) | Adopt/retain | Generated invariants, differential fixtures, native benchmark harness | Optimizing only synthetic benchmark |
| [benfred/py-spy](https://github.com/benfred/py-spy), [bloomberg/memray](https://github.com/bloomberg/memray), [flamegraph-rs/flamegraph](https://github.com/flamegraph-rs/flamegraph) | Adopt where platform permissions allow | CPU/heap sampling and flamegraphs | Profiler measurements treated as uninstrumented speed |
| [open-telemetry/opentelemetry-rust](https://github.com/open-telemetry/opentelemetry-rust), [prometheus/prometheus](https://github.com/prometheus/prometheus), [grafana/grafana](https://github.com/grafana/grafana) | Later production / optional offline metrics export | Structured traces, counters and dashboards | Per-tick remote network logging |
| [fastapi/fastapi](https://github.com/fastapi/fastapi), [vercel/next.js](https://github.com/vercel/next.js), [tradingview/lightweight-charts](https://github.com/tradingview/lightweight-charts) | Final product stage | Typed API, dashboard and charting | Building website before core readiness |

For each shortlisted engine or major dependency, record pinned release/SHA, docs URL, tested build on aarch64 and x86_64, transitive dependency/runtime cost, extension seam, exact files/symbols consulted, upstream tests, security/maintenance state, benchmark and contract outcomes, choice and rollback. Fetch a shallow pinned upstream checkout outside tracked source; never add an entire reference clone to this repo. If a package solves the problem, import it; if only a module is relevant, use its public crate/API or permitted narrow adaptation; if incompatible, use it as independent reference. Keep dependency locks and notices. Do not use arbitrary snippets from unmaintained projects merely because they advertise speed.

## 3. Work packages: correctness, measurement, migration

### BASELINE-AUDIT — OFFLINE — dependencies: none
**Implement:** Inspect tracked files (`git ls-files`, package dependency graph, scripts, config keys, current native paths if any), current CI, current code hot paths, active run manifests and artifact layout. Read `simulation/environment/{env,episode_runtime,shared_bundle,bundles,worker}.py`, runtime mixes, `market_data/transforms/align.py`, `market_data/splits/walkforward.py`, `market_data/loading/ticks.py`, `features/pipeline/`, `trading/account/limits.py`, `trading/risk/`, `decisioning/actions.py`, `learning/rl/{agent,hybrid,callbacks}.py`, `training/runner/seed_runtime.py`, `experiments/{variants,runs,orchestration}/`, `artifacts/{identity,manifest,layout,atomic}.py`, `compute/slurm/worker_dispatch.py`. Resolve actual names from source (paths in this plan are navigation anchors). Audit correctness independently of prior 572-card outcomes; use existing evidence only when source/data identity matches. Build a dependency graph and catalog each module as retain, replace, consolidate, reference-only or remove-after-proof. Record live jobs and artifact lineage, never mutate them. Run repository-required baseline checks, capture failures and environment identity.
**Tests/acceptance:** existing unit/integration/architecture tests and scoped risk/feature/learning mutation tests; reproduce defects with minimal fixture. Establish exact baseline status, not blanket pass. Outputs `baseline_inventory.json`, `baseline_check_results.json`, defects with severity/reproducer, dependency graph, frozen workload manifests. No new implementation until baseline defects affecting reference validity are identified.

### SEMANTIC-ORACLE — OFFLINE — dependencies: BASELINE-AUDIT
**Implement:** Create independent hand-calculated fixtures under existing tests structure for timing, bid/ask, spread, fees, slippage, lot/tick rounding, partial fill, pending/cancel/replace, no-trade, equity/margin, daily reset and breach latch, gap/ambiguous bars, session mask, candidate mask/geometry, next observation, reward components, terminal/truncation and RNG. Freeze complete event traces with ordering keys. Fix proven baseline bugs before using Python as oracle; semantic fixes get explicit version and new evidence identities. Use captured broker events where available, never fabricate. Define per-field exact/rounding/float tolerance; integers/enums/timestamps/order/state/risk decisions exact; numerical tolerances justified by units and dtype and frozen before comparison. Use Hypothesis and proptest with common fixture format; include metamorphic causality (append future, perturb OOS, change unused fields), cash/equity conservation, partition invariance and batch/single equivalence.
**Acceptance:** every domain-critical invariant has at least one positive and adverse case; reference replay and independent expected outputs pass; disagreements classified as source defect, oracle defect, documented alternative semantics or new backend defect. No silent golden update. Output `semantic_contracts.md`, versioned fixtures, parity report.

### PERFORMANCE-BASELINE — BENCH — dependencies: BASELINE-AUDIT; oracle for domain benchmarks
**Implement:** Add `qrl-compute benchmark` or existing CLI subcommand, not new duplicate runner. Workloads: ingestion cold/warm, resample+as-of, feature family, cache build/hit, environment reset/step (no-trade, active, candidate-rich, tick-heavy, risk/terminal), 1/2/4/8/... worker scaling within allocation, inference, rollout buffer, PPO/SAC update, evaluation/report, artifact publish, end-to-end 2M. Freeze exact dataset fingerprint, transition count, seeds, backend, effective config, diagnostics, batch geometry and thread count. Use representative train-only data, plus synthetic edge cases. Capture wall/user/sys time, p50/p95/p99 latency, transitions/sec, learner samples/sec, bytes read/written, cache misses, peak RSS/PSS or cgroup memory, page faults, CPU occupancy/affinity, GPU SM/memory utilization, HBM peak, transfer bytes, allocation hours. Measure startup separately, warm-up compile separately, >=5 independent timed repetitions when feasible; state smaller count and uncertainty when expensive. Capture raw profiler traces (py-spy/cProfile, torch profiler, Nsight/perf if permitted) and uninstrumented timings separately. Compare identical hardware, resource caps, evidence detail and warm/cold state. Run no new Slurm step per benchmark.
**Acceptance:** machine-readable run metadata and measurements; ranked hot paths with observed fractions and bottleneck, confidence intervals or dispersion; full workflow bottleneck analysis, no fabricated baseline. Benchmark reproducibility command and resource topology evidence saved.

### PERFORMANCE-POLICY — BENCH — dependencies: PERFORMANCE-BASELINE
**Implement:** Define promotion rules before tuning. Suggested thresholds (engineering defaults proposed by planner, not measured): all correctness gates pass; target >=1.5x sustained improvement in the affected stage OR >=25% less peak memory OR meaningful measured reliability gain; native batch environment stretch target >=3x step throughput; integrated target >=1.3x wall-clock throughput or >=25% lower resource cost, with no unexplained regression >5% on comparable required workloads. Report confidence/dispersion, decide using reproducible results not single best run. Target thresholds may be amended before experiments with recorded reasons; never weaken correctness. Choose wins with Amdahl's law; discard complex changes with negligible end-to-end benefit. Keep independent scientific comparison for any change affecting algorithm/market semantics. Select using train-only engineering workload; do not inspect locked economics to choose performance backend.
**Acceptance:** signed-off promotion matrix; no mandatory numerical speed claim; rejected trials leave existing working implementation intact.

### NATIVE-TOOLCHAIN — OFFLINE — dependencies: BASELINE-AUDIT
**Implement:** Add Cargo workspace, pin Rust toolchain, Cargo.lock, native package build via Maturin as separate workspace wheel integrated with current uv/Hatch project; avoid replacing entire Python packaging unless necessary. Build cp312-compatible wheel for Linux aarch64/GH200, Linux x86_64 and Windows or WSL per actual use. Use feature flags for CPU vs optional network/GPU functionality, portable release baseline, architecture-specific optimized wheel only with manifest and CPU checks. Test `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, release build; Python import and numerical smoke; audit dependencies, unsafe blocks, lockfiles and reproducible build inputs. Use error enums -> typed Python errors; validate shapes, strides, dtype, ownership, finite values at boundary. Rust should release/detach interpreter while doing pure native work according to pinned PyO3 API. Prevent use-after-free with ownership or lifetime-managed shared arrays; no unsound aliasing, no Python callbacks inside parallel region.
**Acceptance:** CPU wheel runs on both target CPU families when access exists; platform tests reported separately, no fabricated platform pass; same public Python CLI, no network in offline runtime; native package not required for legacy/reference backend until promotion. Build manifest stores compiler flags/version/target/hash.

### ENGINE-REUSE-TRIAL — OFFLINE/BENCH — dependencies: SEMANTIC-ORACLE, NATIVE-TOOLCHAIN, PERFORMANCE-BASELINE
**Implement:** Build three narrow contenders behind same `SimulationBackend` interface: existing optimized Python; NautilusTrader adapter or selected native public crate; minimal Rust deterministic event engine using reusable data/domain primitives. Evaluate HftBacktest as tick/latency contender/reference if source data permits; LEAN/Backtrader as independent comparator. Do not clone crypto matching into CFD semantics. Required spike: ingest same small timestamped fixture; initialize one episode and reset; inject fixed action tape at exact decision boundaries; obtain fills, risk decisions, account/reward/observation per step; resume/serialize; batch N environments without one process per environment; verify custom risk/account floors, action mask, ambiguity policy and clock ordering. Use default upstream adapters when available, otherwise smallest extension; measure integration size, unsupported semantics and overhead. If Nautilus can satisfy all with narrow hooks, reuse it; if per-decision service/event overhead or incompatible account/fill control blocks it, retain selected independent primitives and use minimal in-process native engine for RL. No mandatory adoption based on stars. Do not run actual broker connectivity.
**Acceptance:** exact fixture parity and measured stage/end-to-end comparison; portability, maintenance and extension evidence; select one primary engine and one independent comparator with explicit rationale. Output `engine_selection.md`, adapter code and reproducible benchmark, rejected option details. No duplicate production engines unless justified research backend variant.

### DATA-SCHEMAS — OFFLINE — dependencies: BASELINE-AUDIT, SEMANTIC-ORACLE
**Implement:** Extend existing market-data contracts, not duplicate them. Define Arrow/Parquet schemas for raw quote, trade, OHLC bar, instrument metadata, calendar, normalized event and feature row. Use UTC int64 timestamps with explicit unit and source timestamp/timezone retained; `event_time`, `available_at`, `source_sequence`, `instrument_id`, `source_id`, `schema_id`. For bars distinguish open, close and availability. For quotes retain bid/ask, optional size and source flags; never synthesize an observed quote from OHLC without tagging it. Represent missing values explicitly, not sentinel zeros. Instrument metadata includes contract size, price tick, lot step, currency, session/calendar and validity intervals. Validate duplicates, order, nulls, finite numeric values, bid <= ask, OHLC bounds, timestamp units, DST ambiguity, coverage, gaps and source revisions. Retain original canonical CSV manifest and checksums; raw sources immutable. Add data-quality report and quarantined invalid records with reasons; policy for duplicates/corrections explicit. Use registered UTC/symbol identities, not filenames as authority.
**Tests/acceptance:** same source CSV and normalized parquet row-wise reconciliation; round-trip with Arrow/Polars/PyArrow; DST, timezone, close-time, missing data and duplicate cases; schema versions backward-readable or explicit migration. Source row counts and coverage reconcile; every dropped or corrected record explained. Output canonical schemas, data manifest, data quality ledger.

### DATA-INGESTION — OFFLINE/BENCH — dependencies: DATA-SCHEMAS, PERFORMANCE-BASELINE
**Implement:** Make existing loader and CLI support immutable raw sources and partitioned Parquet (`source/instrument/event_kind/date` as logical partitions; adjust time granularity for size). Use PyArrow/Polars lazy scans, projection and predicate pushdown; avoid tiny partitions, target ~128–512 MiB files and row groups sized by measured range queries (suggested initial trial only). Preserve timestamp order and source sequence across partition boundaries; streaming conversion with bounded memory. Backfill and incremental ingestion use provider cursor, overlap window, idempotent dedup/correction and atomic manifest publish. Provider interface: `fetch_range`, `fetch_since`, `normalize`, `quality_report`; retry with bounded exponential backoff for transient failures, respect limits, preserve source responses; distinguish unsupported/unavailable data from empty trading interval. Do not scrape or create invented ticks. MT5 adapter Windows-specific, existing local files offline. New providers must prove symbol/contract/time semantics; yfinance not a substitute for broker quote evidence. Store provider secrets outside repo. Add offline tests using recorded or synthetic fixtures, no default network calls.
**Acceptance:** rerun identical ingestion produces same logical dataset identity; interruptions leave no published partial dataset; full CSV-to-Parquet parity; measured cold/warm I/O and RAM; unchanged downstream results or explicit semantic migration. Retain CSV import compatibility and default Parquet only after promotion.

### DATA-QUERY — OFFLINE/BENCH — dependencies: DATA-INGESTION
**Implement:** Add DuckDB analytical views over immutable manifest-resolved Parquet datasets. Views for coverage, quote quality, bar gaps, feature coverage, ledger and run metrics. Use parameterized SQL, no untrusted dynamic SQL, projections and partition filters. One writer/publisher where persistent DuckDB is needed; per-process read-only or independent ephemeral connection otherwise. No concurrent shared DB writes on Lustre. Do not store checkpoints/tick datasets in relational BLOBs. Benchmark direct Polars scan vs DuckDB vs current path. Expose queries through existing CLI/research_tools. Include file hash and schema metadata, not ad hoc globbing of uncommitted partitions. If a read model becomes corrupt, rebuild from authoritative manifests. PostgreSQL not required for offline.
**Acceptance:** SQL results match independently computed Python values and source counts; no database access in environment-step code; query plans show useful filtering; crash/rebuild tests; deterministic analytic views; documented data ownership and writer model.

### CAUSAL-FEATURE-GRAPH — OFFLINE — dependencies: DATA-SCHEMAS, SEMANTIC-ORACLE
**Implement:** Introduce typed feature nodes behind `features/pipeline/` with `node_id`, version, dependency IDs, required columns/timeframe, lookback/warmup, availability rule, output order/dtype/units, validity policy, fit scope, implementation hash and configuration fields. DAG validates cycles, missing dependencies, duplicate output columns and illegal cross-split state. Node outputs content-addressed by source, semantic schema, relevant code/config and upstream hashes; fitted state also keyed by training mask/fold and input identity. Build deterministic topological execution and independent branch parallelism only inside bounded CPU pool. Implement incremental feature state for streaming and append-only updates, with overlap and invalidation on source corrections. Use current feature contexts including candidate geometry as domain-specific authoritative definitions, not generic indicators. Avoid broad feature recomputation after unrelated config change; distinguish storage hash from logical content hash. Keep matrix assembly order compatible with serialized checkpoint schema.
**Tests/acceptance:** future-append/prefix invariance, held-out perturbation, completed higher timeframe and short final candle, split embargo/purge, warm-up/null/missing cases, batch vs streaming equivalence, incremental vs full build, cache invalidation on data/code/config change. All registered feature sets resolve and preserve names, order, masks and values within frozen tolerance. No stale cache accepted.

### FEATURE-KERNELS — OFFLINE/BENCH — dependencies: CAUSAL-FEATURE-GRAPH, NATIVE-TOOLCHAIN
**Implement:** Benchmark pandas baseline, vectorized NumPy/PyArrow, Polars expressions and native kernels for top measured hotspots. Prefer Polars for resampling/joins and conventional rolling operations where causal semantics match; compare TA-Lib/ta-rs only for standard indicators with matching seeds, window definitions, warmup and missing behavior. Port sequential candidate geometry, structure updates and other expensive stateful transforms to Rust when justified. Use stable f64 for sensitive accumulation, f32 for model-ready features where compatible; no fast-math until exact risk/candidate categories and bounded numerical error are demonstrated. Reuse incremental rolling state, prefix sums where stable, cache-aware arrays and bounded Rayon. Keep Python wrappers and avoid Rust reimplementation of generic DataFrames.
**Acceptance:** per-feature differential and property tests; output schema/validity exact; no candidate category or mask disagreement; benchmark representative full data and incremental updates; stage promotion according to PERFORMANCE-POLICY, with rejected kernels recorded. One chosen implementation per feature except explicit oracle or research variant.

### SHARED-DATA-ABI — OFFLINE/BENCH — dependencies: CAUSAL-FEATURE-GRAPH, NATIVE-TOOLCHAIN
**Implement:** Extend `simulation/environment/{bundles,shared_bundle,market_view,worker}.py` rather than assume current workers duplicate datasets. Measure actual RSS/PSS/cgroup bytes and ownership. Define immutable `DatasetView` with schema/version, stable row index/timestamps, instrument metadata, aligned observation columns, quote/tick index offsets, validity masks, fold bounds and training-fitted state reference. Use contiguous typed arrays and read-only `mmap`/Arrow buffer where useful; allow copy on incompatible alignment, dtype or stride and count bytes. Structure-of-arrays for scanned columns, separate mutable environment state; benchmark row-major observation matrices vs column-major feature scans. Stage files to private allocation-local directory with capacity checks, source hash validation, atomic completion and durable source reference. Build per-node sharing, not network shared-memory illusion. Map files once per process; lifetime pins through engine destruction; no mutating read-only data. Handle ARM/x86 endian/platform constraints explicitly. Avoid pickling whole datasets to each worker.
**Acceptance:** batch/single and process spawn/fork-safe tests, lifetime and read-only enforcement, cache-corruption rejection; 1/2/4/8/... env memory scaling measured. Source arrays shared as intended and no undocumented copies. Resource envelope includes page cache, model, mutable states, buffers and diagnostics. No loss of immutable cache identity.

### NATIVE-DOMAIN — OFFLINE — dependencies: ENGINE-REUSE-TRIAL, SEMANTIC-ORACLE
**Implement:** Build or reuse domain primitives in selected engine: instrument/currency, event timestamp, side, order/position IDs, price/qty, `OrderIntent`, `RiskDecision`, `Order`, `Fill`, `Position`, `Account`, `LedgerEvent`, `RiskState`, session clock. Use fixed-point or explicit decimal/tick unit for discrete exchange constraints; checked integer math and explicit rounding. Keep financially appropriate precision for PnL and conversion, define overflow behavior; model f32 does not set ledger precision. Separate cash, realized/unrealized PnL, fees and margin. Convert existing Python contracts through typed adapters, stable serialization IDs and enums. Implement order lifecycle and risk in one authority. Existing `trading/account/limits.py`, `trading/risk/`, `trading/execution/`, `decisioning/` tests remain authoritative only where verified; add native tests for previously missing branches. No broker/network, database or learner imports in domain.
**Acceptance:** hand-calculated and differential traces reconcile; exact order transitions and hard floor decisions; daily/reset trailing anchors and latches cannot be bypassed; property tests for conservation, nonnegative quantities, closed position consistency, invalid inputs and round-trip serialization. Audit new numerical rounding against broker evidence when available. Python and native schemas compatible or explicit new version.

### NATIVE-EXECUTION — OFFLINE — dependencies: NATIVE-DOMAIN, DATA-SCHEMAS
**Implement:** Implement event clock and deterministic ordering with explicit sequence for equal timestamps, market advancement, bid/ask valuation, fill policies, pending order lifecycle, stops/targets, partial exit, costs, slippage, lot constraints, forced exits, expiry and terminal policy. Provide pluggable `MarketEventSource` and `ExecutionModel`: current bar semantics (reference), quote/tick replay with observed bid/ask, explicit conservative/interval ambiguity mode, synthetic fixture mode, recorded broker reconciliation. Bar data cannot infer intrabar order; only model assumptions or bounds. Validate actual feature availability and action/fill clock. Preserve prior position protective processing before new entry. Add run manifests describing spread source, execution mode, stop priority, latency, costs and mark convention. Do not overstate broker-equivalent fills. Reuse selected upstream components where they satisfy contracts.
**Acceptance:** event-by-event equivalence on same semantics, independent expected ledger, gap and ambiguous bar fixtures, identical ordering under batching, rejected/cancelled order and partial fill tests, data exhaustion and terminal close behavior. Explicit semantic-version bump for changed execution; old/new compared only as distinct research treatments. No report treats order request as fill.

### NATIVE-DECISIONING — OFFLINE — dependencies: NATIVE-DOMAIN, SHARED-DATA-ABI
**Implement:** Map `decisioning/actions.py`, `trade_setup.py`, observations and schema contract into a validated native representation generated from canonical schema definitions. Preserve category IDs, coordinate scaling, mask polarity, candidate geometry, no-trade, action clipping policy, observation names/order and invalid input behavior. Use typed numeric buffer at native boundary; schema hash validated before creation/reset. Port action decoding, entry candidate lifecycle, observation gather and account-state assembly only where benchmark justifies. Do not embed a learned policy or feature-fit code in domain. Create cross-language schema fixture and checkpoint compatibility adapter. Preallocate observations and validity/candidate arrays.
**Acceptance:** all supported action schemas incl hybrid mask and continuous coordinates match fixed-action tapes; invalid shape/value/mask fails closed; batch rows and observation at reset/step parity; historical checkpoint deterministic inference compatibility for retained artifacts or explicit migration rejection.

### NATIVE-ENVIRONMENT — OFFLINE/BENCH — dependencies: NATIVE-EXECUTION, NATIVE-DECISIONING, SHARED-DATA-ABI
**Implement:** Replace composition hot path behind `TradingEnv` facade (not necessarily all Python lifecycle wrappers). Implement one `EnvironmentState` and native `reset`, `step`, `snapshot`, `restore`, `close`; immutable `DatasetView`, validated `EnvSpec`, mutable positions/account/order/reward/episode state. Keep current `_step_untraced` ordering and exact reward decomposition. Port `risk_runtime`, `entry_runtime`, `position_runtime`, `step_accounting_runtime`, `observation_runtime`, `step_end_runtime` responsibility after tracing current callers. Distinguish terminated from truncated and provide terminal observation before reset. Implement independent episode RNG streams with explicit seed derivation, snapshot counters and no dependence on thread scheduling. Diagnostics levels `full`, `standard`, `benchmark` have declared evidence policy; benchmark cannot be promoted as scientific evidence; mandatory ledgers/risk events never lost. Use typed event batches, bounded queues and deterministic ordering. Compare full-diagnostics throughput separately; no speed claim from disabling output.
**Acceptance:** complete multi-episode Python/native traces, including reward components, masks, ledger, timestamps and terminal info; all exact categorical decisions; deterministic replay/snapshot, seed isolation, data boundary tests; no regressions in existing public CLI; selected engine passes PERFORMANCE-POLICY or keep optimized reference as default with documented blocker.

### BATCHED-ENVIRONMENT — OFFLINE/BENCH — dependencies: NATIVE-ENVIRONMENT
**Implement:** Expose Python native batch API: `reset(indices,seeds)`, `step(actions,active_mask)`, `snapshot(indices)`, `restore(states)`, `drain_events()`, `close()`. Define return arrays observations, rewards, terminated, truncated, terminal observations/validity, masks, reason codes; sparse diagnostics via typed batch. Validate shape and dtype before execution; stable env ID -> row order, deterministic independent RNG. One bounded Rayon pool per process with assigned CPU set; release interpreter for native batch; no Python callback in inner loop. Shared immutable datasets and per-env state only. Choose synchronization policy explicitly: synchronous batch for PPO default, optional async only if policy version semantics maintained. Adapter for Gymnasium vector API and SB3 VecEnv semantics including `TimeLimit.truncated` and terminal observation; test TorchRL adapter separately. Handle worker failure as explicit failed attempt rather than fake termination. Consider double-buffering and reuse of NumPy/Torch arrays only with ownership/lifetime guarantees.
**Acceptance:** 1 vs N fixed-action replay equivalent, batch/single output exact as specified, resets independent, deterministic order, stable memory under soak, no data races under stress, all action/observation variants pass. Benchmark batch-size/thread sweep and complete rollout, not only native `step()` calls. Publish selected geometry for each hardware shape; no per-env Slurm worker creation.

### LEARNER-CONTRACT — OFFLINE — dependencies: SEMANTIC-ORACLE, BASELINE-AUDIT
**Implement:** Preserve current `learner_factory`, `learning/rl/agent.py`, `hybrid.py`, `callbacks.py`, model/schema boundaries. Freeze test tensors and fixed rollout tapes for PPO and SAC, including hybrid distribution log_prob, entropy, masks, value predictions, advantages/returns, normalization, clipping, target networks, replay sampling, optimizer/schedule, recurrent states and termination/truncation. Define policy-version ID and transition schema; record action actually sampled/executed, log_prob from same distribution, old value, mask, terminal obs and recurrent state. Validate no invalid candidate contributes probability mass; no NaN for all-masked case; no leakage through normalization. Check gradient/loss parity on fixed batch and deterministic inference, exact resume state includes optimizer, RNG, sampler, counters, normalization, replay/environment state as applicable. Distinguish weights-only load from exact resume. Fix proven logic defects before performance migration; do not blindly adopt current hyperparameters as scientifically optimal.
**Acceptance:** deterministic frozen-batch tests pass, probability/mask and bootstrap fixtures, compatibility per registered model/action family; explain unavoidable RNG/cross-device differences and set justified tolerance. No default algorithm change.

### ROLLOUT-BUFFERS — OFFLINE/BENCH — dependencies: BATCHED-ENVIRONMENT, LEARNER-CONTRACT
**Implement:** Replace Python list/dict per transition with preallocated typed buffers `[time, env, ...]` or measured alternative, compact masks/flags and contiguous minibatch gather. Maintain separate terminal obs, episode boundaries, recurrent hidden state and policy version. Zero-copy CPU array -> tensor only when safe; otherwise batch copy and measure. Compare pageable vs pinned buffers and transfer overlap on GH200, with events for synchronization and ownership. Keep replay buffer for SAC as ring/typed tensor storage with valid sampling and explicit capacity; no silent dropped transitions. Batch ledger/telemetry writes outside step loop with bounded backpressure. Preserve stable sample order in deterministic mode and true step count (not batch iterations). Measure `n_envs * n_steps`, batch/minibatch and update budget separately; do not change these just to inflate throughput.
**Acceptance:** exact transition count, correct GAE/returns, replay sample equivalence, no overwrites while learner uses buffers, checkpoint round-trip, bounded memory under full workload, measured collection/update transfer times and throughput. Integration test terminal observations and masked hybrid actions through learner update.

### LEARNER-OPTIMIZATION — OFFLINE/BENCH — dependencies: ROLLOUT-BUFFERS
**Implement:** Run controlled matrix: current SB3 eager, optimized SB3/native adapter, PyTorch compiled hot functions, optional TorchRL/TensorDict collector/loss adapter, CleanRL reference fixed-batch tests. Profile encoder forward, distribution/masks, GAE, loss/backward, optimizer, H2D/D2H, graph breaks and Python callbacks. Try `torch.compile` only on stable shapes and numerical hot spots; compare compile startup/amortization. Test fused optimizer and BF16/TF32 on supported hardware with f32/f64 accumulation for sensitive loss/advantage/ledger; never reduced precision for hard risk. Test CUDA Graphs only with static shapes/addresses and no unsafe RNG/capture behavior. Use Triton/CUTLASS custom kernels only if profiler shows a significant unhandled kernel bottleneck; compare to stock PyTorch. Optional JAX/PureJaxRL-style all-device proof of concept is a separate trial with full execution semantics, not required. For PPO, no next-policy update before rollout completion unless mathematically defined alternative study; for SAC declare actor/learner concurrency and replay policy. Tune performance geometry on training data; scientific hyperparameter study separate, freeze before locked report. Support architecture/accelerator-specific fallback only if explicitly configured and recorded.
**Acceptance:** fixed-batch loss/grad/mask/optimizer and seeded short-run checks, exact resume where supported, no NaN/Inf, compare throughput + memory + convergence on training-only diagnostics; run repeated full workload benchmark. Select simplest best qualified backend. Maintain old checkpoint readers/explicit migration; no universal promise of cross-platform bitwise identity.

### RESOURCE-RUNTIME — OFFLINE/BENCH — dependencies: PERFORMANCE-BASELINE, SHARED-DATA-ABI
**Implement:** Extend `compute/slurm/worker_dispatch.py` and current resource contracts; keep one persistent manager per allocated node with direct child processes via existing shim/guard. Inventory `sched_getaffinity`, cgroup limits/current/peak, Slurm CPU/GPU binding, `CUDA_VISIBLE_DEVICES`, GPU memory and node-local disk; no inferred capacity from host total. Resource request per DAG task: cores, RAM incl shared/unique, GPU count/HBM, scratch bandwidth, dependency, expected wall time, checkpoint margin. Admission control reserves headroom; enforce bounded thread pools for Rayon/Polars/OMP/MKL/OpenBLAS/PyTorch intra/inter-op. Assign disjoint CPU sets where useful; benchmark NUMA locality, GH200 CPU/GPU memory placement, pinned vs pageable, page faults. Keep independent CPU evaluation, data prep and artifact jobs overlapping GPU work only when resource envelope permits; no blind 100% utilization. Start with one GPU and one learner; concurrent learners only when measured aggregate throughput improves with independent seeds and fair resource budgets. No scheduler request in per-task retry loop. Use existing manager cancellation only for owned child worker as policy permits, never `scancel`. Preserve job state and logs on worker failure.
**Acceptance:** resource unit fixtures, no GPU request without device, timeout/ready/cancel/manager completion tests from latest commit, oversized request rejected, no short-step fanout proven by launch topology and permitted `sacct` checks, bounded memory and CPU threads. Sweep thread counts/concurrency within authorized allocation; report p95 usage and throughput. Never claim current GH200 inventory without live inspection.

### EXECUTION-DAG — OFFLINE — dependencies: RESOURCE-RUNTIME, BASELINE-AUDIT
**Implement:** Extend `experiments/orchestration`, `runs` and existing controller, not standalone competing scheduler. Task nodes `ingest`, `validate_data`, `build_features`, `fit_transform`, `benchmark`, `train`, `evaluate`, `reconcile`, `analyze`, `publish` with immutable spec, dependencies, required inputs, resource request, idempotency key, output manifest, attempt state. Cache only when all semantic inputs match; shared arms and data/features reused once. State machine `pending/ready/running/succeeded/failed/interrupted/blocked` with lease/heartbeat and explicit recovery; scientific outcome (breached/no-trade) separate from engineering status. One controller is writer of run state; workers publish per-attempt artifacts and completion markers atomically. On crash reconcile process state/lease and artifact commit marker; don't assume exactly-once execution, make publication idempotent. Retry transient I/O only per policy, no uncontrolled retry or duplicate GPU work. Dependency-aware continuation with time budget and durable checkpoint. Support dry resolve without launching Slurm (not `srun --test-only`).
**Acceptance:** DAG cycle rejection, dependency failure propagation, parallel independent tasks, dedup shared arms, crash/duplicate completion/partial file/resume tests, no mutation of frozen designs; existing CLI output compatibility; demonstrate failure recovery in controlled fixture.

### EXPERIMENT-CATALOG — OFFLINE — dependencies: EXECUTION-DAG, LEARNER-CONTRACT, CAUSAL-FEATURE-GRAPH
**Implement:** Extend `config/base/default.yaml`, `config/variant_catalog.yaml` and existing variant resolver. Registry dimensions: dataset/version, fold, feature set and fit scope, observation, action schema, encoder, algorithm, reward, execution, risk, seed, budget, backend and performance profile. Each component registered once with compatibility predicates and implementation identity. Resolve variant composition into immutable effective configuration; reject unknown fields and incompatible combos. Keep scientific design identity separate from attempt ID and hardware profile; backend or semantics changes invalidate exact resume as appropriate. Dedup only identical full resolved run identity while preserving all comparison-family memberships. Config defaults one canonical source; no duplicate native defaults. Allow manifest-based explicit comparison axes and bundled-factor declaration; never blindly Cartesian product invalid configs. Add optional Optuna adapter for predeclared training/validation-only studies with fixed sampler seed, budget and objective; no OOS pruning/selection; failed trials retained. Keep existing catalog and CLI usable.
**Acceptance:** each existing selectable variant resolves; compatibility matrix, schema validation, override precedence, hash stability, changes to relevant inputs invalidate cache/resume, shared arm counted once but reported in each comparison; large synthetic matrix resolves without code duplication; no manual per-experiment scripts.

### ARTIFACT-STORE — OFFLINE — dependencies: EXECUTION-DAG, DATA-SCHEMAS
**Implement:** Extend `artifacts/identity.py`, `manifest.py`, `atomic.py`, `layout.py`, `retention.py`, `promotion.py`. Immutable content-addressed blob storage (SHA-256 bytes), typed references, logical dataset fingerprint, attempt/run manifests with exact source tree hash including dirty patch if permitted, config/data/features, code/backend/build/wheel hashes, seed, environment, hardware, status. Publish temp -> fsync where appropriate -> atomic same-filesystem rename -> manifest/commit marker last; multi-file transaction via manifest verification, not assumed atomic. Stage local then verify durable copy on scratch before allocation exit. Separate immutable scientific evidence, checkpoint, regenerable cache and transient logs. Store large ledgers as chunked Parquet; compact small files, avoid per-step JSON. Preserve all negative/incomplete/breached/no-trade outcomes. Checkpoint manifest declares full resume vs inference only; no unsafe loading untrusted pickle. Use safetensors for compatible weights and separate versioned state only if round-trip proven; preserve current supported checkpoint format and aliases until migrated. Retention inventory reports symlink target and ownership, hash and validity; no deletion or relocation without actual authorization; no dangling symlinks or cache/evidence confusion.
**Acceptance:** interrupted write, disk full, duplicate publish, checksum corruption, cross-filesystem staging, concurrent attempt and recovery tests; manifests resolve exact files and identities; reanalysis from retained artifacts; durable checkpoint validation; no evidence loss. Storage backend interface local/Lustre first, object storage later.

### RESULT-REGISTRY — OFFLINE — dependencies: ARTIFACT-STORE, DATA-QUERY, EXPERIMENT-CATALOG
**Implement:** Canonical manifests remain offline truth; DuckDB rebuildable analytical projection, one publisher/read model, no shared embedded multi-writer. Relational logical tables: `datasets`, `feature_sets`, `component_versions`, `study_specs`, `run_specs`, `run_attempts`, `comparison_memberships`, `checkpoints`, `evaluations`, `ledger_artifacts`, `metrics`, `resource_samples`, `artifact_refs`, `findings`. Keys explicit: design ID, run fingerprint, attempt ID, evaluation ID; unique constraints, foreign-key equivalents validated in projection, schema versions. Metrics long form name/value/unit/definition/window/aggregation/validity; NaN/missing not silently zero. Trade/equity/event tables physical Parquet and catalog references. Generate existing CSV/JSON/Markdown from same query/validated artifacts, not separate manually updated truths. If multi-user service later required, PostgreSQL + migrations transactional registry; use outbox/commit marker and reconcile storage/database, not distributed transaction assumption. MLflow optional read-only mirror or adapter, not duplicate registry. Add query CLI for compare, lineage, status, resource use and incomplete attempts.
**Acceptance:** rebuild after deleting disposable read model, deterministic counts/metrics, duplicate attempt/arm reconciliation, failed and no-trade retained, concurrent worker publication safe, schema migration/backfill tested. No database on environment path. Verify source lineage from metric to event rows/config/code.

### EVALUATION-ENGINE — OFFLINE/BENCH — dependencies: NATIVE-ENVIRONMENT, LEARNER-CONTRACT, ARTIFACT-STORE
**Implement:** Extend `evaluation/rollout`, `metrics`, `reanalysis`, existing provider APIs. Batch independent chronological episodes where allowed, share data, use same execution semantics as training or explicit evaluation treatment. Do not split a continuous account path into independent segments and aggregate as equivalent; preserve positions/clock/risk state across chunks. Fixed decision tape and deterministic inference reference, independent baselines including always-no-trade and random eligible, current Backtrader or selected external comparator with matched assumptions. Record event/decision/order/fill/trade/equity/risk ledger with timestamps, intent/fill distinctions and costs. Vectorize metric aggregation in DuckDB/Polars; keep numerically stable reductions and explicit definitions of returns, drawdown, exposure, fees, risk and account breaches. Recompute from evidence without retraining. Stress execution costs, latency and ambiguity with predeclared variants, distinguish stress from observed market data.
**Acceptance:** reconciled ledger and account path, exact trade counts/exit reasons, metrics cross-check independent calculation, chronological ordering, no dropped no-trade/incomplete cases, batch vs serial parity, locked data never used to choose implementation. Performance benchmark full evidence path.

### RESEARCH-STATISTICS — OFFLINE — dependencies: EVALUATION-ENGINE, RESULT-REGISTRY
**Implement:** Extend `research_tools` and existing research protocol: study pre-registration with question, hypotheses, factors, controls, primary metrics, seeds/folds, budget, train/validation selection and reporting window. Preserve exposed 2026 period as exposed; genuine untouched confirmation only when documented. Match execution/risk/data across comparator arms. Analyze seed/fold variability, paired comparisons when design supports, time-dependent block bootstrap (justify block selection on training or predeclared method), uncertainty intervals, multiple comparisons when appropriate, sensitivity to cost/market regime, exposure, no-trade and failure outcomes. Avoid treating adjacent steps or overlapping windows as independent. Separate engineering throughput from economic findings. No profitability guarantee or fabricated significance. Report sample limitations and missing inputs. Use SciPy/NumPy/Polars/DuckDB and established statistical implementations rather than custom unsupported inference.
**Acceptance:** synthetic known-answer metric/CI tests, reproducible random resampling, selection log proving locked window excluded, denominator and missingness checks, independent review of research claims. Every finding links to frozen design and reconciled evidence; no prior reset numerical claim reused.

### EVIDENCE-GENERATION — OFFLINE — dependencies: RESEARCH-STATISTICS
**Implement:** One machine-generated evidence index mapping research research questions, tables, figures, claims, data/code/config/run/evaluation IDs and method. Build publication-ready tables/plots from canonical views and manifests using existing evaluation/reporting, Matplotlib/Plotly and LaTeX export where applicable. Distinguish benchmark, pilot, full scientific run, invalid and incomplete. Expose results via CLI and static offline report (not product website). Preserve raw values and uncertainty; human summaries generated from validated data. Keep coherent names, units, concise captions, no duplicated tables or copied numerical claims. If results missing, explicit placeholder/status, not invented value. Provide reproducible generation command and source hash for each figure/table. Do not edit research unless user requests artifact modification.
**Acceptance:** regeneration yields same numerical contents for same manifest, no dangling refs, reconciliation and missingness checks, audit trail; output research-compatible evidence bundle with no unsupported conclusions.

### QUALITY-AND-SECURITY — OFFLINE/PRODUCTION — dependencies: NATIVE-TOOLCHAIN; continuous across migrations
**Implement:** Maintain existing Ruff, Mypy, pytest, architecture tests and mutation scopes. Add Cargo formatting, clippy, unit/integration, proptest, coverage, dependency audit and targeted fuzzing for parser, schema, order and FFI boundary. Add cross-language fixture CI matrix for Python-only and native CPU wheels on supported architectures; GPU test on authorized hardware, not every PR. Separate smoke, contract, property, integration, performance, research and production gates. Keep required full-tree checks, do not replace them with scoped checks for final gate. Use architecture tests to prevent cyclic imports and business logic duplication. Scan secrets, pin supply chain, SBOM, dependency update policies, no untrusted serialized model execution, validate external data and configs. Audit unsafe Rust with rationale, ownership contract and tests; prefer safe implementation. Add benchmark regression comparison with hardware fingerprint (no noisy runner as hard speed gate). Documentation generated from tested schemas; update package READMEs, architecture, setup, API and migration records as part of each accepted package.
**Acceptance:** baseline defects resolved or explicitly blocked; tests and logs linked, no fabricated passes, no unexplained skipped domain-critical check; CI supports original and new paths during migration. Final offline gate includes all repository-required checks and native matrix results, with unsupported hardware clearly stated.

### INTEGRATED-BENCHMARK — BENCH — dependencies: DATA-INGESTION, FEATURE-KERNELS, BATCHED-ENVIRONMENT, LEARNER-OPTIMIZATION, RESOURCE-RUNTIME, RESULT-REGISTRY, EVALUATION-ENGINE, QUALITY-AND-SECURITY
**Implement:** Run controlled end-to-end engineering comparisons on the same registered representative workload: legacy baseline, optimized Python, selected native backend, selected learner optimization (ablate changes to quantify contributions). Include raw ingestion/cache build, cold and warm start, train 2M real transitions per declared benchmark arm, checkpoint, independent evaluation on train/validation fixtures, full evidence generation. Compare matched diagnostics, identical model and algorithm update geometry, same resource limit, source/data/seed/config. Run short controlled parity checks before 2M; repeated timed windows and repeat full 2M where authorized resources permit. Measure time by stage, peak memory, CPU/GPU utilization, HBM, I/O, failures, throughput, compute-hours, artifact volume. Check actual completed transitions and expected updates; no early-stop or reduced evidence masquerading as speed. Preserve benchmark runs separate from scientific experiments. If the current 20M study has additional registered variants, benchmark each distinct expensive or semantically distinct execution path and the exact planned configuration before its 20M run; do not assume one PPO benchmark certifies SAC or recurrent variants. Produce capacity estimate from measured steady-state plus startup/checkpoint/evaluation overhead, uncertainty and failure allowance.
**Acceptance:** no unresolved correctness defects affecting candidate, identical comparison workload, resource-safe run, measured promotion rule met or retain qualified baseline with clear rejected optimization. Reconcile checkpoints, ledger and metrics. Output baseline-vs-candidate table, profiler, raw timings, chosen performance profile and projected 20M budget; no fabricated speedup. One integrated gate per backend/variant path, not an endless microbenchmark campaign.

### SCIENTIFIC-RELEASE — OFFLINE — dependencies: INTEGRATED-BENCHMARK, RESEARCH-STATISTICS, EVIDENCE-GENERATION, QUALITY-AND-SECURITY
**Implement:** Freeze the selected source/config/schema/backend/data and research design. Review all current variants against actual research questions: independent treatments, matched factors, appropriate baselines, train-only hyperparameter rationale. Do not force new infrastructure variants into scientific comparison unless relevant. Freeze seeds/folds, exact 20M timestep definition (where required), reporting protocol and uncertainty. Validate preflight: data checksums, cache compatibility, checkpoint format, resource profile and launch topology. Preserve all active unrelated work and respect budget. Execute 20M campaigns only under applicable authorization; if active research deadline makes migration risky, freeze validated original backend for research and qualify next backend in separate branch/worktree, never mix results across versions. Evaluation only after freeze; record all failure/no-trade outcomes. Reconcile output and generate research tables/figures. No automatic tuning on 2026 reporting outcomes. If budget/resources/time do not permit, deliver `READY_NOT_RUN` or `BLOCKED` with exact reason and next action, never claim scientific completion.
**Acceptance:** separate decisions `OFFLINE_ENGINE_QUALIFIED`, `BENCHMARK_QUALIFIED`, `SCIENTIFIC_DESIGN_FROZEN`, `20M_EXECUTED`, `EVIDENCE_RECONCILED`. First three do not imply last two. Every 20M result traces to immutable manifest and actual budget; no hidden backend changes. Live/product work is not required for offline release.

## 4. Production work packages — separate from research/offline gate

### LIVE-CONTRACT — PRODUCTION — dependencies: NATIVE-DOMAIN, NATIVE-EXECUTION, NATIVE-DECISIONING, QUALITY-AND-SECURITY, offline engine qualified
**Implement:** Extend existing `live/` and `integrations/`, reuse domain/risk/decisioning and feature definitions. Broker-neutral adapter for market stream, instruments, order submit/cancel/amend, executions, balances/positions, reconciliation. MT5 terminal bridge on supported OS with explicit schema/version, auth and heartbeat; MQL5 bridge only if needed. Evaluate Nautilus adapters or QuickFIX/FIX8 where protocol is actually supported, not speculative default. Persist source and receive timestamp, order/client id, broker ID, sequence, idempotency token, status, reason. Enforce clock/skew/freshness, precision, risk, rate limits, account overrides and breach latch before send. Broker state is external truth for reconciliation; local ledger never invents fill. Single owner of live account state, no split brain. Native core runs in process; optional Tokio for network gateway. Model inference initially PyTorch; ONNX Runtime only if export and recurrent/hybrid parity proven. No broker secrets in logs and no actual live orders during engineering.
**Acceptance:** contract mocks and captured events, duplicate/out-of-order/partial fill, rejected, stale/disconnect, mismatch, restart, stale model, expiry and hard risk tests. Broker reconciliation and fail-closed behavior pass. Separate recorded paper execution evidence; no claim of guaranteed broker-equivalent behavior.

### PRODUCTION-CONTROL-PLANE — PRODUCTION — dependencies: RESULT-REGISTRY, LIVE-CONTRACT
**Implement:** PostgreSQL when concurrent users/services require central transactional control; schema migration via Alembic, foreign keys, role separation, least privilege, backups/PITR and tested restore. Existing manifest identity remains authoritative for immutable artifacts; DB stores run/attempt/strategy/control state and references. Idempotent outbox for external events, explicit lease/fencing on writer ownership, reconciliation on restart. Object storage S3-compatible if local storage inadequate; conditional publish and verified content hashes. Evaluate NATS JetStream or Kafka only if replayable distributed event transport is necessary; Redis only ephemeral cache/lease with explicit semantics, not ledger authority. ClickHouse/Timescale only if measured sustained analytics exceeds PostgreSQL/DuckDB. One deployable modular service first; split only at measured operational boundary. Docker/Podman for local/service packaging; on HPC use authorized environment/Apptainer if supported, no Kubernetes by default. Infrastructure as code (OpenTofu/Terraform) only when cloud deployment needed. No paid services or deployment without approval.
**Acceptance:** transaction/concurrency/failover and migration tests, restore exercise, idempotent replay, no duplicate trade intent on restart, correct access control, reproducible local compose environment; service cost and resource profile documented. If offline-only scope, not required.

### OPERABILITY — PRODUCTION — dependencies: LIVE-CONTRACT, PRODUCTION-CONTROL-PLANE
**Implement:** Structured logs, correlation IDs, versioned event records; OpenTelemetry metrics/traces, Prometheus and Grafana when necessary. Track data freshness, event lag, decision/inference latency, order/ack/fill delay, broker rejects, position mismatch, risk state, queue saturation, restart, storage and memory; avoid per-tick remote logging. Define SLOs from measured operational requirements, alerts on breach, runbooks for disconnect, broker outage, data gap, corrupt checkpoint, database restore and emergency halt. Emergency halt blocks new risk and reconciles outstanding orders according to explicit operator policy; no automatic unauthorized real order. Security: secret manager/env injection, authentication, authorization, transport security, audit logging, dependency patching, backup, data retention, incident procedures. Test outage injection and recovery in paper/mock environment. Require human approval before promoting strategy or enabling real order gateway; paper mode default.
**Acceptance:** failure-injection tests pass; runbooks exercised; paper-mode soak with declared duration/workload and zero unexplained reconciliation errors, no silent risk breach; operator approval required separately for live activation. Report unknown broker constraints explicitly. Do not equate offline performance with production safety.

### FINAL-PRODUCT-APPLICATION — PRODUCT — dependencies: offline engine, data, benchmark, scientific evidence and applicable production foundation accepted
**Implement only after core gates, not in parallel as a distraction.** Build a localhost-first research/campaign dashboard from canonical registry and artifacts, with FastAPI typed OpenAPI, TypeScript/React or Next.js, existing plotting or TradingView Lightweight Charts for time series. Reuse upstream UI components rather than creating design system. Pages: dataset lineage/quality, feature and configuration catalog, experiment design and compatible variant selector, run/dependency/resource status, training curves, evaluation ledger/equity/drawdown, comparison filters, evidence export, model registry, audit/permissions and paper/live read-only status if gated. API pagination and bounded queries; long queries asynchronous through existing controller, not HTTP thread; no direct database from browser. Research access read-only by default, launch requests validated and resource-gated. Product/campaign public website last: explain methodology and limitations, no invented returns or profit claims, responsive, accessible, authentication only where required, private data and credentials never exposed. Local tests before optional public deployment; no public website without explicit user authorization. Existing documentation website may continue separately.
**Acceptance:** local browser end-to-end tests with real fixture-backed data, access control, no broken links or fabricated metrics, exact provenance for chart data, no direct live order controls by default; reproducible local build and operator documentation. Public release is optional and separately approved.

## 5. Parallel execution graph and integration ownership

Use existing agent roster and delegation rules; do not create a second agent framework. Use independent bounded worktrees/patch ownership where permitted. Dependencies are authoritative, not order of list.

| Workstream | Ownership | Can start after | Integration outputs |
|---|---|---|---|
| Correctness and benchmark | domain correctness + performance owners | baseline | oracle fixtures, benchmark schema, promotion policy |
| Native build and engine selection | Rust/native owner | baseline, oracle, perf for engine spike | build wheel, engine selection |
| Data and features | data/feature owner | baseline, oracle | canonical schema, Parquet, causal DAG, feature kernels |
| Native simulation | domain/native owner | engine selection + data ABI | domain, execution, decisioning, env, batch |
| RL learner | ML owner | oracle; buffers after batch | learner contract and tuned backend |
| Compute orchestration | HPC owner | baseline/perf; shared ABI for runtime | bounded worker scheduler and DAG |
| Evidence and registry | artifacts/research owner | artifact/DAG/data dependencies | registry, evaluation, stats, evidence |
| QA integration | validation owner | continuous | shared fixtures, parity, merge gate |
| Live + control plane | production owner | offline engine qualified | paper runtime and reliability |
| Product | UI owner | applicable core gates | localhost dashboard, later optional website |

Parallelize read-only audit and schema/benchmark design first. After common contracts are frozen, parallelize data ingestion, toolchain, learner characterization, artifact schema and scheduler design without overlapping ownership. Native execution and decisioning integrate before batch; learner optimization follows batch; results and evaluation converge before integrated benchmark. Never run unbounded coding subagents or independent GPU campaigns that violate resource rules. Each subagent receives exact work package, pinned baseline, allowed paths, invariants, acceptance and expected output; no vague discovery-only task. Integration agent resolves shared schemas and reviews every semantic change. Use existing reasoning-effort rules and choose high reasoning for domain/FFI/algorithm correctness, medium for routine changes; avoid parallel agents duplicating same source review. No live/product work consumes research-critical resources before offline readiness.

## 6. Validation matrix (minimum, additional cases follow from baseline defects)

| Contract | Test oracle | Required outcome |
|---|---|---|
| Timestamp/availability | append-future and boundary fixtures | identical past features, completed bars only |
| Fit/splits | mutate held-out data, purge/embargo fixtures | train fit unchanged, chronology exact |
| Market normalization | CSV/Parquet/Arrow roundtrip | values and quality decisions reconcile |
| Candidate/actions | frozen schema/tape, adversarial masks | exact category, eligibility, no-trade behavior |
| Orders/account/risk | hand ledger + generated scenarios | exact decisions, rounding and reconciled state |
| Execution clock | tick/quote and ambiguous bar fixtures | no pre-entry stop/target, declared ambiguity |
| Native FFI | wrong dtype/shape/stride, lifetime, stress | safe failure, no alias/data race |
| Single/batch env | same tape, seeded resets | equivalent transitions and terminal obs |
| PPO | fixed batch, gradient and rollout identity | valid log_probs/GAE, no stale-policy sample |
| SAC | replay/target/optimizer/resume | declared replay semantics, valid state restore |
| Checkpoint | exact resume and inference-only fixtures | explicit supported mode, incompatibility rejected |
| Resource manager | fake cgroups/Slurm + authorized allocation | bounded workers, no short-step fanout |
| Artifact/registry | crash, duplicate, corrupt, rebuild | no partial publication or lost negative results |
| Evaluation | known ledger and independent computation | correct metrics, complete provenance |
| Research protocol | selection trace, design freeze | no locked OOS selection, uncertainty justified |
| Production | mock/paper outage and broker reconciliation | fail closed, idempotent, no unapproved order |

Commands follow actual repository and installed dependencies; candidate additions (agent must implement and document): `uv run qrl-compute benchmark ...`, `uv run qrl-data ...`, `uv run qrl-experiment ...`, `uv run qrl-evaluate ...`, `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `cargo build --release --workspace`, `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy .`, scoped `uv run pytest ...`, `./tools/check docs`. Confirm help/actual command names rather than treating illustrative subcommands as existing. Execute full merge gate per current authorization and repository rules; no new Slurm jobs just for short checks. Test on Linux aarch64 GH200 and x86_64 where available; Windows/WSL for supported local/MT5 paths, explicitly mark unverified platforms. Capture commands, versions, output, exit status and artifacts.

## 7. Final delivery and definition of done

Deliver one consolidated implementation and evidence handoff, not hundreds of patch fragments. Required: source changes, locked dependencies, architecture and migration docs, tests, work-package ledger, upstream decision records, measured baseline/candidate benchmark comparison, resource profiles, scientific gate status, immutable evidence index and explicit unresolved blockers. Record all deferred technology trials and why not adopted. Keep existing API/CLI and artifact readers where compatibility is still required; remove obsolete paths only after caller inventory, regression tests and explicit migration decision. No cleanup of historical evidence merely because it is old. No hidden changes to active experiments. Report exact baseline and final source hash/diff hash; no push unless authorized.

Final report sections: (1) scope and status by gate; (2) changes by domain; (3) upstream reuse decisions and pinned references; (4) semantic parity, known-answer and invariant results; (5) benchmark with uncertainty and hardware; (6) experimental design, 20M and research evidence status; (7) security/operations status; (8) deferred/rejected options; (9) blockers and next action. Explicitly distinguish `implemented`, `verified`, `measured`, `qualified`, `executed`, `deployed`. No claim of profitability or guaranteed speedup.

### Copyable agent goal

> Execute the full architecture modernization plan against current main, independently verify the baseline, reuse mature upstream code when it passes our actual contracts, fix correctness first, then qualify data/native/learner/scheduler/storage improvements with matched benchmarks. Preserve causality, risk, action semantics, checkpoint compatibility, frozen research design and immutable evidence. Extend existing architecture instead of adding competing systems. Run one coherent dependency-driven campaign with bounded parallel ownership. Select technology by measured end-to-end benefit and implementation quality, not stars or language ideology. Do not stop at a proposal: implement and verify all mandatory offline work packages, report optional trials with evidence, respect current Slurm and Git authorization, and separate 20M scientific execution, production, and final localhost-first website into explicit gates. No unapproved deployment or real orders, no invented results. Deliver one consolidated final report and code diff; do not push partial changes.

## 8. Source references and scope limitations

Pinned repository: [README](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/6755417ee789fd82aa2c536d71dce2e3ff07c481/README.md), [pyproject](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/6755417ee789fd82aa2c536d71dce2e3ff07c481/pyproject.toml), [AGENTS](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/6755417ee789fd82aa2c536d71dce2e3ff07c481/AGENTS.md), [architecture](https://github.com/nntk072/Quantitative-RL-Trading-System/tree/6755417ee789fd82aa2c536d71dce2e3ff07c481/docs/architecture), [Triton operations](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/6755417ee789fd82aa2c536d71dce2e3ff07c481/docs/operations/triton.md), [research](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/6755417ee789fd82aa2c536d71dce2e3ff07c481/docs/research/README.md), and domain README files cited by paths above. Upstream repositories linked in section 2, plus [NautilusTrader architecture overview](https://nautilustrader.io/open-source/), [TorchRL vector environments](https://docs.pytorch.org/rl/main/reference/envs_vectorized.html). Public star numbers are rounded indexed observations and can change; no star threshold. Some candidate repos have not been source-audited. Engine reuse choices, proposed paths, API signatures, acceptance performance thresholds and storage file size are planner decisions, not existing repository behavior or user-mandated numeric targets. No code execution, cluster access, exhaustive file-level audit, upstream integration benchmark, or 20M experiment was performed during plan authoring. Agent must run required verification and record evidence, not invent outcomes.


---

## 3. Plan addendum 01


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


---

## 4. Decisions in force

Each line is the first sentence of the decision. Full text: `logs/agents/architect/2026-12-03_goal/DECISIONS.md` (gitignored, local to the worktree that made it).

- **1.** Session calendars US100/US500: provider export when supplied; otherwise calendars defined in config.
- **2.** Instrument registry US100/US500: provider export when supplied; otherwise specs defined in config.
- **3.** Full pre-2026 CSV set: read-only path; bounded CPU reconciliation through the operator.
- **4.** Timezone for the session clock: tz dependency is the default; the data owner's recorded table overrides it when supplied.
- **5.** Broker execution report: real captured export (no synthetic stand-in).
- **6.** Structure-column ABI: defined after decisions 1-3 land.
- **7.** design_id base config: hash only new variants, with a migration map for existing IDs (run_id and resume_id of existing variants are preserved).
- **8.** Launch engine default: legacy; DAG is opt-in via --launch-engine dag until the GPU end-to-end check passes.
- **9.** Native comparison scope: risk paths first (guardrails, daily-loss latch, limit and partial entries); tick-backed and latency-randomized fills later.
- **10.** Rollout buffer: wired behind an off-by-default flag, with integration tests; promoted after the GPU throughput check.
- **11.** Learner-owner triage row: confirmed if the behavior tests pass.
- **12.** DuckDB: removed in favour of Polars (already declared); revisit only if the DuckDB benchmark shows Polars is too slow.
- **13.** Zigzag and default feature backend: chosen after the full-window run, by measured equality and speed.
- **14.** Result-registry producers: findings and feature sets built now; resource samples after an allocation.
- **15.** Independent review of claims: the read-only independent_reviewer agent alone; no human sign-off required.
- **16.** Evidence manifests: produced once an owner-named completed run exists.
- **17.** Production work: paper and mock only, no broker connection (confirmed by you).
- **18.** 20M-step campaign: deferred until upstream allocation items are complete.
- **19.** Session calendar (DATA-SCHEMAS entry item 2): adopt config/ny_session_schedule.csv as the recorded calendar.
- **21.** Query path (DATA-QUERY item 4): keep DuckDB read_parquet as the read path.
- **22.** Tick reconciliation (DATA-SCHEMAS item 1): the pre-2026 window reconciled on batch-skl (job 22063879, 14 min 47 s, 11.1 GB peak RSS): 56,245,046 rows converted, 0 quarantined, 0 unexplained, Parquet round trip true (planning/native_modernization/data_schemas/t
- **23.** Kernel tolerance (FEATURE-KERNELS full-window check): mean, min and max must match exactly; std is accepted within 1e-4 price points (about 2e-9 of the price level).
- **24.** Batched environment (BATCHED-ENVIRONMENT items 1, 2): sweep and 15-minute soak recorded (planning/native_modernization/batched_environment/throughput_sweep.json, batch-skl, 8 CPUs).
- **25.** On-allocation probe (job 22065369, batch-skl, 8 CPUs): affinity 8 CPUs, node-local disk 2461 MB/s write and 2743 MB/s read (512 MB), stage-then-verify of 64 MB passed, sacct read-only record taken.
- **26.** Engine reuse (ENGINE-REUSE item 1, benchmark leg): run on batch-skl (8 CPUs), 10 repeats each.
- **27.** Native environment step throughput (NATIVE-ENVIRONMENT item 9): recorded from the batched sweep (decision 24): 108 k env-steps/s at one row on one thread, 686 k/s at 64 rows and 2 threads.
- **28.** Working-set measure (RESOURCE-RUNTIME R2c): memory.current is absent on this node.
- **29.** Instrument registry (DATA-SCHEMAS item 3): there is no separate export.
- **30.** Feature-row publisher wiring (FEATURE-KERNELS / DATA-QUERY residual 2, OWNER): not wired in this round.
- **31.** Cross-host writer lock (EXECUTION-DAG cross-host lock; DATA-QUERY residual 7): two-node run on pht102 and pht103 (job 22065756).
- **32.** Native decode and observation timings (NATIVE-DECISIONING items 4 and 11): the full per-step cost is measured in the batched sweep (decision 24): about 9.2 microseconds per environment step at one row on one thread, and it includes decode_action and the observ
- **33.** Resource samples (RESULT-REGISTRY resource samples): one real 60-second measurement of the native batch environment (64 rows, 2 threads, batch-skl allocation), sampled every 5 seconds: 13 samples recorded and 13 read back from the registry, 662,229 steps, peak
- **20.** Time-zone table (NATIVE-DECISIONING item 5): adopt the IANA tzdata for America/New_York as the recorded table, generated into native/decisioning/fixtures/ny_tz_transitions_v1.json (2024–2027 DST transitions).
- **34.** FEATURE-KERNELS, resolved against an extended-precision reference (planning/native_modernization/feature_kernels/reference_check_pre2026.json, bound 1e-9 relative, stated before the run): Polars kernels are within about 1e-12 of the reference on std (worst 3.6
- **35.** Calendar provenance (DATA-SCHEMAS item 2, correction C2): I cannot confirm the provider's calendar.
- **36.** DuckDB reversal (correction C3): decision 12 said DuckDB was removed in favour of Polars; Update 43 (later) records DuckDB declared in pyproject, uv.lock and requirements.
- **37.** Cross-host writer lock, clock-free (EXECUTION-DAG; supersedes the wall-clock check of decision 31 for the claim): two nodes (pht102, pht103), occupancy file checked inside the lock.
- **38.** Nautilus parity (ENGINE-REUSE item 4): corrects decision 26.
- **39.** Allocation probe v2 (job 22065921): working set per decision 28 is anon + active_file = 12,888 MB (anon 8,014 MB, active_file 4,874 MB).
- **40.** Batched soak with current RSS (decision 24 caveat C6 closed): 900 s, 9,970,361 steps, 64 rows, 8 threads, batch-skl.
- **41.** Inventory and working set (EXECUTION-DAG B3; resource runtime): the probe v3 inventory decodes (NodeInventory: 8 CPU ids, memory limit 16 GiB, memory_current 15 MB, memory_peak 15 MB, no GPUs).
- **42.** Short diagnostic jobs (user instruction): no further short jobs.
- **43.** Cgroup-scope conflict (decision 41) resolved as a scope difference, not a contradiction.
- **44.** Nautilus install in .venv-x86 (decision 38 caveat): the dist-info records the install tool as uv, dated 2026-12-03 02:06 (before the batched and parity runs of this round).
- **45.** EXPERIMENT-CATALOG (owner item B1): the existing 38 full_po3 variants keep their design_id, run_id and resume_id.
- **46.** CAUSAL-FEATURE-GRAPH (owner items): the default matrix values stay unchanged; the 9d FVG retest timestamp keeps the z-score value; the causal session gate of round 14 stands.
- **47.** Production scope (LIVE-CONTRACT, PRODUCTION-CONTROL-PLANE, OPERABILITY, FINAL-PRODUCT-APPLICATION): approved for paper and mock scope only, as decided by the user (decision 17).
- **48.** SCIENTIFIC-RELEASE (20M campaign): not authorized in this round.
- **49.** Control-plane schema applied (PRODUCTION-CONTROL-PLANE): PostgreSQL server from the pgserver package in a separate venv (/scratch/work/nguyenl37/infra/venv-pg, outside the repository), data directory /scratch/work/nguyenl37/infra/pgdata.
- **50.** Monitoring (OPERABILITY): no external Prometheus or Grafana server exists on this host (no binaries, no container runtime), so none is deployed.
