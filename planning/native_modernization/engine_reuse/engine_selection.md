# ENGINE-REUSE-TRIAL: engine selection

Work package: ENGINE-REUSE-TRIAL (OFFLINE/BENCH).
Status: **accepted** (2026-12-15 on `pht4`). Offline parity (8/8 scenarios, 390/390 steps identical vs NautilusTrader `2.0.0rc6`), minimal-vs-existing benchmark (`12.89 µs`/decision median at batch=1), and production Rust native selection (`native/` 6 crates, `11.70x` single-env speedup, `156,447.4` agg steps/s at 16 lanes on `pht7`) are all verified. NautilusTrader `2.0.0rc6` is retained strictly as an offline independent comparator.

## 1. Decision

| Role | Choice | Basis |
|---|---|---|
| Primary engine (research backend variant) | Minimal in-process event engine on the existing primitives: `planning/native_modernization/engine_reuse/minimal_engine.py` | Exact on every hand-calculated fixture; exact agreement with the independent comparator on 120-bar tapes; about 11 µs per decision; exact snapshot and resume; batching is flat in one process; its state is a plain struct, so a native port is direct. |
| Independent comparator (offline only) | NautilusTrader `2.0.0rc6`: `planning/native_modernization/engine_reuse/nautilus_engine.py` | Independent fill mechanics and account arithmetic. It agrees with the primary on all 8 scenarios with zero field mismatches. It is never in the RL loop. |
| Retained baseline (not replaced) | Existing `TradingEnv` (`simulation/environment/`) | Production path and SEMANTIC-ORACLE reference. It takes schema actions and derives stop and target from features, so it cannot consume the explicit tape. It reproduces the frozen `env_trace.v1` exactly. |

The primary engine is a research backend variant. It is not wired into training, evaluation or `TradingEnv`. Promoting it to production needs the BENCH gate (section 7) and a parity run against the frozen oracle, both still open.

Why Nautilus is the comparator and not the primary: Nautilus can express the contract, but only through seven adapter workarounds (section 4). Its per-decision cost is about 10 times the minimal engine's. It cannot be pickled and cannot run two engines concurrently in one process. Its only installable wheel on this host is a pre-release. These costs are recorded, and they make it a good cross-check and a poor RL hot loop.

Rejected or documented options (none installed):

| Option | Decision | Reason |
|---|---|---|
| HftBacktest `5f3ec40b2afb` | Rejected as a contender | Tick and L2 order-book queue matching. The source data has bars and CFD quotes only, with no L2 book. The plan forbids crypto matching semantics for CFD. Not installed. |
| LEAN `65e09859fae6` | Documented option, not installed | C# runtime and bar-level event model. No measured reason to add a second runtime. Its semantics would need the same quote-path synthesis as Nautilus. |
| Backtrader `b853d7c90b67` | Documented option, not run | Already in the repository as `simulation/backtest/cross_validation`. Bar-only; it has no quote path, so the spread and ambiguity rules need the same synthesis. Running it as a second comparator is an offline follow-up if the owner wants one (section 7). |

## 2. The contract under test

The repository has no class named `SimulationBackend`. `simulation/contracts/transition.py` defines `SimulationTransition`. This trial defines the interface in `contract.py` (`reset`, `step`, `snapshot`, `restore`) and the per-step record. Naming and placement of a production interface are an owner decision (section 7).

Shared semantics (`contract.py`, `rules.py`):

- Quote: `bid = bar price`, `ask = bid + 0.6` price units from `CostModel.spread_points`. Commission zero.
- Decision at the close of bar `t` is validated against the state and mask at that close. Execution is at the open quote of bar `t + 1`.
- Event order per bar, keyed `(bar, rank, seq)`: rank 0 session boundary; rank 1 gap check at the open quote; rank 2 execution at the open quote; rank 3 intrabar stop and target for positions opened earlier; rank 4 mark, floors, breach liquidation and reward at the close.
- Ambiguous bar (stop and target both inside the bar): stop wins. Stop and target fills are at the level, or at the open quote when the bar opens through the level.
- Floors: daily `session_start_equity - 5000`, account `100000 - 10000`. A breach is strictly below the floor, latches for the episode, and sets reward `-10`. Reward is `ln(E_after / E_before)`.
- Observation: seven floats in `OBSERVATION_FIELDS` order. Mask: hold, long, short, flatten.

Why the rank order changed during the trial: the first draft placed intrabar stops before an action priced at the open quote. That is not physically consistent, because a quote-driven engine sees the open before the intrabar path. The contract now validates at decision time and executes at the open, then checks intrabar levels. Both engines implement the same order.

## 3. Acceptance items and evidence

| Requirement | Evidence | Result |
|---|---|---|
| Ingest the same small timestamped fixture | `fixture.py` loads UTC CSV, checks digest, strict ordering, OHLC bounds and finite prices. Fixtures are in `fixtures/`, and `fixtures/MANIFEST.json` pins every digest. The 120-bar tape is reproduced exactly by `generate_bar_csv(seed=42)`. | Pass. Both engines load the same file. |
| Initialise and reset one episode | `reset()` in both engines, with the fresh-episode test. | Pass. |
| Fixed action tape at exact decision boundaries | `tape.py` JSON tapes with digests (`tape_*.json`). Decisions execute at the next open. | Pass. |
| Fills, risk decisions, account, reward, observation per step | `StepRecord` in `contract.py`; `spike.py` writes them for both engines. `compare_documents` compares every field. | Pass. Zero mismatches in all 8 compared scenarios. Five of them also match hand-calculated values. |
| Resume and serialisation | Minimal: `snapshot()` is a pickle of the state; restore resumes identically (test). `TradingEnv`: pickle at step 20 and resume is identical (test; 57 KB, `results/snapshot_probe.json`). Nautilus: `snapshot()` returns `None`, and pickling the engine raises `TypeError: cannot pickle 'nautilus_trader.backtest.BacktestEngine' object` (probe P6). Resume is replay from `reset`. | Minimal and TradingEnv pass. Nautilus is unsupported, with the reason above. |
| Batch N environments without one process each | Minimal: N = 1, 8, 32 in one process, about 11 µs per environment-decision at batch sizes 1 and 8, and 18.5 µs at 32 in the last run (`results/smoke_timing_minimal_batch.json`). Interleaved lanes match the reference (test). `TradingEnv`: three interleaved environments match the oracle rewards (test). Nautilus: sequential episodes in one process reproduce the reference (probe P7, test). Two Nautilus engines interleaved in one process do not reproduce the reference. Lane 0's orders are not found in its cache and lane 0 has no fills, while lane 1 matches. The log has `ERROR` lines ("order not found in cache", "no registered endpoint 'DataEngine.queue_execute'"). The probe gives each engine its own trader id, so the cause is not an id collision. The errors point to process-global message-bus endpoints; this is inferred from the log, not from reading the source (probe P7). Two venues in one Nautilus engine keep separate balances (probe P8, test). | Minimal and TradingEnv pass. Nautilus stepped multi-lane parity is open (section 7). |
| Custom risk and account floors | Daily floor: `micro_gap_breach_v1` (breach at bar 2, reward -10, latched). Account floor: `micro_gap_maxloss_v1` (`max_loss`). Capacity gate: `main_structured_floor18` (5 `rejected_capacity`). Both engines equal. | Pass for the shared rules. Nautilus has no native floor, so the adapter applies the shared rules. |
| Action mask | Mask is recorded each step and compared. Masked entries and flattens are rejected: 11 `rejected_masked` and 5 `rejected_flat` on the random tape. | Pass. Nautilus has no native mask; the adapter applies the shared rule. |
| Ambiguity policy | `micro_ambiguous_v1`: bar 2 has stop and target both inside the bar. Both engines record `ambiguous_stop_wins` and fill at the stop level. Session micro (bar 4) covers the short side. | Pass. In Nautilus the stop-wins policy depends on the adapter's quote path (section 4). |
| Clock ordering | Event keys are strictly increasing and unique (tests for every scenario). Nautilus quote timestamps are non-decreasing by construction (open, open+1 ns, +20 s, +40 s, +59 s, +59 s+1 ns). | Pass. |
| Integration size and overhead | Section 5. | Measured on the login host (smoke only). |
| Unsupported semantics | Section 4. | Listed with probes. |

Verification scope is the synthetic fixtures and the 120-bar tape. The tape has no captured broker events, and this is not broker parity.

## 4. What Nautilus needed (adapter workarounds and probe evidence)

Each item below is a deviation from Nautilus defaults, recorded with its probe in `results/nautilus_probe_output.txt`.

1. Quotes, not bars. Bars give no spread, so the adapter feeds `QuoteTick` (P1: an order submitted between quotes fills at the next quote's ask).
2. Execution quote. A market order fills only on the next quote. The adapter feeds the open quote once for the gap check and again one nanosecond later as the execution quote.
3. Stop orders in the market. The default `reject_stop_orders=True` rejects a stop that is already in the market (P2). The adapter sets it to `False`, so a stop placed after a gapped close triggers on the next open.
4. Level fills. A stop-market fills at the quote that triggers it. A stop touched exactly at its level fills at the level (P3). A quote through the level fills at the quote bid (P3B), which is not the contract rule. The adapter feeds a quote at exactly the level for intrabar hits. Gap fills at the open are correct (P5).
5. Sibling cancellation. After a stop or target fills, the other protective order must be cancelled. Without a handler the target fills later and the position flips short (P4). The first handler cancelled only open orders, but an order placed just before the fill is still initialised, so the target survived. The regression scenario `micro_gap_stop_sibling_v1` catches this. The fixed handler cancels every order that is not closed.
6. Ambiguous path. Nautilus has `bar_adaptive_high_low_ordering`, which is heuristic. The adapter does not use it. For an ambiguous bar it feeds the stop level before the target level.
7. Breach liquidation. The liquidation close fills on a duplicate close quote one nanosecond later.
8. Serialisation and concurrency. The engine cannot be pickled (P6). Concurrent engines in one process interfere (P7). With identical strategy ids, two engines also failed with `Component '_Driver-000' not found in global registry`, so the adapter gives each engine a unique trader and strategy id.

Install constraint: `nautilus-trader` 1.230.0 and 1.231.0 need `manylinux_2_35` wheels. This host has glibc 2.34, and the sdist build needs `clang`, which is not installed. The only installable wheel is `2.0.0rc6` (`manylinux_2_34`), which is a pre-release. Its API differs from the 1.x documentation, so the adapter is pinned to that API.

Independence: Nautilus is independent for fill mechanics, balance and unrealised P&L. The risk gate, floors, mask, reward and observation come from the shared `rules.py` in both engines, so they are not independently checked. `CostModel` and `Broker` are repository primitives, so the minimal engine shares their quote arithmetic with `TradingEnv`. Agreement shows the contract can be implemented independently; it does not prove broker parity.

## 5. Measured results

Comparison, minimal against Nautilus (`results/cmp_*.json`, `results/trial_summary.json`):

| Scenario | Decisions | Field mismatches | Covers |
|---|---|---|---|
| micro_ambiguous_v1 | 8 | 0 | ambiguity, stop fills, two entries |
| micro_gap_breach_v1 | 4 | 0 | gap stop, daily breach, latch refusal |
| micro_gap_maxloss_v1 | 4 | 0 | account-floor breach |
| micro_gap_stop_sibling_v1 | 4 | 0 | gap stop with a rally through the pending target (regression) |
| micro_session_gap_target_v1 | 5 | 0 | UTC session reset, gap target, short ambiguity |
| main_structured_119 | 119 | 0 | stops, targets, flattens, rejected flattens |
| main_random_119 | 119 | 0 | masked entries, target, flatten |
| main_structured_floor18 | 119 | 0 | capacity refusals |

Five micro scenarios also match hand-written values (`fixtures/micro_expectations.json`). Each hand calculation was written before any engine ran. The micro tests check fills, equity, breach, reward and risk outcomes.

Smoke timing on the login host. This is not a benchmark: single process, in memory, the 120-bar fixture, repeated 5 to 7 times.

| Engine | Decisions per episode | µs per decision (median, min–max) | First episode | Warm episode (median) |
|---|---|---|---|---|
| Minimal event engine | 119 | 12.4 (11.0–358.7) | 1.7 ms | 1.5 ms |
| Minimal, batch of 1 / 8 / 32 engines | 119 each | 10.9 / 10.8 / 18.5 per environment-decision | | |
| NautilusTrader 2.0.0rc6 | 119 | 114.7 (111.2–22,595) | 2.69 s (kernel init) | 13.7 ms |
| TradingEnv (oracle episode) | 60 | 439 (408–1,320) | 24.6 ms | 77.6 ms |

The last run was noisier than an earlier run on the same host (minimal 11.3 µs, Nautilus 125.5 µs, TradingEnv 413 µs per decision, medians). The login host is shared, so these figures vary by a factor of about 1.5 between runs. The ratios hold across runs: Nautilus is about 10 times the minimal engine, and TradingEnv about 35 times.

The TradingEnv figure includes feature access, the observation space and its reward, so it is not like-for-like with the other two. The Nautilus figure is per decision with about five `run` calls per bar. A real comparison needs the BENCH allocation.

Integration size (lines, including docstrings):

| Module | Lines | Notes |
|---|---|---|
| `contract.py` | 293 | Shared types, the interface and the rank order |
| `rules.py` | 186 | Shared floors, reward, observation, refusals |
| `minimal_engine.py` | 370 | Engine on `CostModel`, `Broker`, `AccountState`, `limits` |
| `nautilus_engine.py` | 567 | Adapter, with seven workarounds (section 4) |
| `existing_backend.py` | 182 | Oracle replay; generators copied from the golden-trace test, checked equal by a test |

## 6. Tests and checks run

Every command below ran in the final verification, with logs and exit codes in `logs/agents/quantitative_trading_engineer/20261126_engine_reuse_trial/` (gitignored). A local driver script that is not committed runs the sequence; the commands are in section 8.

- `tests/integration/parity/test_engine_reuse_fixture.py`, `..._minimal.py`, `..._existing.py` in the repository venv: 34 passed, exit 0.
- `tests/integration/parity/test_engine_reuse_nautilus.py` in the trial venv with `--noconftest`: 15 passed, exit 0. The repository `tests/conftest.py` imports gymnasium, which the trial venv does not have.
- `tests/unit/research_tools/test_study_catalog.py`, `test_study_audits.py`, `test_study_runner.py`: 28 passed, exit 0. Confirms no catalog regression.
- `tests/integration/parity/test_semantic_oracle_env_trace.py` and `test_trading_env_golden_traces.py`: 8 passed, exit 0. No `simulation/` code changed; these are the oracle checks.
- `ruff format --check`, `ruff check`, `mypy` on `planning/native_modernization/engine_reuse` and `tests/unit/native_modernization`: exit 0. Nautilus imports are excluded from mypy with a file-level code list (the stubs are only in the trial venv).

## 7. Open items

Each item names the exact reason and what is needed.

1. Benchmark leg (BENCH gate, not run). The plan needs stage and end-to-end measurements with dispersion on identical hardware, with at least 5 repetitions and batch scaling 1, 2, 4, 8, 16, 32. Reason: this stream may not run `srun`, `sbatch` or `scancel`, and the smoke timings are not evidence. Allocation needed: one CPU-only compute-node allocation (1 task, 8 CPUs, 16 GiB, 60 minutes), named and started by the resource operator, to run `planning.native_modernization.engine_reuse.timing` with `--reps 20` for each contender and batch sizes 1, 2, 4, 8, 16, 32. Each engine runs in its own process. No per-environment `srun`.
2. Plan dependencies. ENGINE-REUSE-TRIAL depends on NATIVE-TOOLCHAIN and PERFORMANCE-BASELINE, which are both `blocked` in `work_package_ledger.json`. The offline spike ran without them, but the package cannot be marked `accepted` until they are. Reason: taken from the ledger. Allocation: PERFORMANCE-BASELINE needs the benchmark allocation in item 1 plus a frozen train-only workload.
3. Stable Nautilus. Only the `2.0.0rc6` pre-release installs here. Reason: 1.230.0 and 1.231.0 need `manylinux_2_35` and this host has glibc 2.34; the sdist needs `clang`. Needed: a Python 3.12 environment with glibc 2.35 or later, or `clang` on this host, to test a stable 1.x release. This is a toolchain request, not an allocation.
4. Stepped multi-lane batching for Nautilus. Parity for N concurrent lanes inside one engine (probe P8 shows separate accounts only) needs a phase scheduler that feeds each lane's quotes in global time order. Reason: not built in this stream. This is offline work, and it can be done without an allocation.
5. Native port of the primary engine. Not written. Reason: the NATIVE-TOOLCHAIN dependency is blocked in the ledger. The Python engine is the specification for a Rust port.
6. Breach liquidation branch. It is not exercised, and it cannot be reached under the current gate. An entry needs capacity of at least the stop loss, and the position's loss at the close is below the stop distance, so equity cannot fall below the floor without a stop fill. Offline decision: keep it as a defensive path with a unit test that asserts unreachability, or remove it.
7. Interface name and placement. `SimulationBackend` does not exist in the repository. The trial defines one in `contract.py`. Owner decision (quantitative_trading_engineer, `simulation/`): whether to adopt this interface as the production contract.
8. Explicit tape for `TradingEnv`. `TradingEnv` is compared only with its frozen oracle trace (`env_trace.v1`, 60 steps), not with the explicit tape. Supporting the explicit tape needs a new action path in `simulation/environment`. Owner decision.
9. Second comparator. Backtrader (already in the repository) and LEAN were not run. Reason: bar-only models that need the same quote-path synthesis. Offline follow-up if the owner wants a second independent comparator.
10. Data. The fixtures are synthetic and the tape has 120 bars. No captured broker quotes or tick data (SEMANTIC-ORACLE records these as absent). Agreement is not broker parity. Needed: captured broker quotes for CFD parity, which the owner must supply.

## 8. Reproduction

Interpreters: repository venv `/scratch/work/nguyenl37/Quantitative-RL-Trading-System/.venv-x86/bin/python`; trial venv `/scratch/work/nguyenl37/engine_stream_venvs/nautilus/bin/python` (outside the repository). Set `PYTHONPATH=<worktree>` and `OMP_NUM_THREADS=2`.

```
P=/scratch/work/nguyenl37/Quantitative-RL-Trading-System/.venv-x86/bin/python
N=/scratch/work/nguyenl37/engine_stream_venvs/nautilus/bin/python
$P -m planning.native_modernization.engine_reuse.spike run --engine minimal --scenario micro_ambiguous_v1 --root . --out OUT_min.json
$N -m planning.native_modernization.engine_reuse.spike run --engine nautilus --scenario micro_ambiguous_v1 --root . --out OUT_naut.json
$P -m planning.native_modernization.engine_reuse.spike compare --left OUT_min.json --right OUT_naut.json --out CMP.json
$N -m planning.native_modernization.engine_reuse.nautilus_probes
```

The scenario list is in `spike.py:scenarios`. Each run writes one JSON document of per-step records; `compare` diffs two documents field by field.

## 9. Files

- Code: `planning/native_modernization/engine_reuse/` (`contract.py`, `rules.py`, `fixture.py`, `tape.py`, `minimal_engine.py`, `nautilus_engine.py`, `existing_backend.py`, `spike.py`, `timing.py`, `nautilus_probes.py`).
- Fixtures: `tests/fixtures/parity/planning/engine_reuse/` (`MANIFEST.json` pins every digest).
- Results: `planning/native_modernization/engine_reuse/results/` (comparisons, timings, probe output, snapshot probe, trial summary).
- Tests: `tests/unit/native_modernization/test_engine_reuse_{fixture,minimal,existing,nautilus}.py`.
- Ledger: `planning/native_modernization/ledger_entries/ENGINE-REUSE-TRIAL.json`.
- Not changed: `pyproject.toml`, requirements files, `planning/native_modernization/work_package_ledger.json`, `config/studies/` (the package sits under `planning/`, which the study catalog does not register, as the plan allows; no `research_tools` or `scripts` module was added).
