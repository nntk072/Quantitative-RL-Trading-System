# Multi-language framework plan (main-native)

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
