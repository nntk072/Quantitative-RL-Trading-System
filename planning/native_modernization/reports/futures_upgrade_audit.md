# Futures upgrade audit — source baseline

**Status (2026-12-19, refreshed during CPU Phase 1):** WP00's bounded source/caller entry audit is complete, but cross-work-package producer/consumer interface freeze remains open. WP01's instrument-master software foundation is verified; official CME pages validate reference ES/MES/NQ/MNQ tick and multiplier examples, but no production instrument was selected and public specifications lack effective revision history, so catalog values remain empty. WP02 event contracts, raw publication/query path, historical Databento adapter, and bounded capture are implemented. Reconnect timestamp intervals remain candidate gaps; Databento sequence scope/reset behavior is feed-specific, and entitlement verification, sequence reconciliation, normalization/publication/resume integration remain open. WP03 calendar/roll software fixes and session-resolution slice passed focused tests and review; public CME schedules lack stable per-row effective/publication revisions, and production calendar data, consumer, and contract/master provenance linkage remain open. WP04's `TickBook` quote validation and overflow handling passed focused Rust tests; futures execution acceptance remains gated on WP01-03 producer contracts, licensed depth evidence, and native/Python parity. WP05 caller identity propagation is implemented and reviewed; no production futures producer is connected. WP06's frozen-horizon handoff passed **3 tests**; execution-aware label semantics and supervised workflow remain open. WP10's late-status latch, reconciliation watermark, source-time bounds, atomic risk reservation, and client-ID conflict latch are implemented and reviewed; its disposable-PostgreSQL integration suite now passes **5 tests**. Provider snapshot attestations remain open. WP12 synthetic risk contracts are partial; production policy/live admission remain unavailable. WP17 has v3 baseline-promotion evidence and v4 Optuna per-trial outcomes; optional MLflow projection now runs after canonical publication and isolates projection failures from run status. Concrete upstream compatibility and deployment configuration remain open; WP07 promotion is still gated. The final CPU docs gate passes (**49 selector tests**, **46 notebooks**, 460-page inventory, **908/908 public callables**, strict Sphinx build). The consolidated Rust quality gate passes, including format, clippy, build, tests, docs, audit and deny. Phase 1 remains **INCOMPLETE**. GPU Phase 2 has not started. The separate campaign-wide PART 7 workspace gate remains **NOT PASSED** and is not certified by this report.
**Checkout:** `docs/agent-implementation-plan-review` at
`35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94`, based on the verified
`origin/main-native` tip rechecked on 2026-12-19.
**Scope:** The baseline audit inspected remote project source at `main-native`
and the twelve user-provided upstream clones at the immutable pins recorded in
the implementation plan. All subsequent product, configuration, test,
documentation, task-log and validation work reported here stayed in this
dedicated worktree; no other Quant worktree was inspected or edited. Local
focused tests and checks are recorded below. No provider calls, training or GPU
runs occurred. A task-local disposable PostgreSQL service was used for the
final WP10 integration check, with database files kept under this worktree.

## Historical source audit snapshot

The source table below preserves its original read-only audit scope. Later
implementation and validation evidence is recorded in the dated sections at
the end of this report.

## Remote project source anchors

The remote `main-native` ref resolved to
`35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94`, matching this worktree's base. The
read-only GitHub source fetch confirmed the package and contract anchors below;
this is source inspection, not an implementation or behavior test.

| Remote path | Observed boundary | Plan implication |
|---|---|---|
| `market_data/contracts.py`, `market_data/event_schemas.py`, `market_data/schema_registry.py` | Dataset/event contracts and physical Arrow schema fingerprints exist; normalized events do not yet define depth snapshots/deltas, and the registry fingerprint does not cover every semantic dimension. | Extend the existing schemas and registry; encode source/channel/sequence and availability semantics explicitly. |
| `configuration/schema.py`, `config/base/default.yaml` | Unknown config keys are rejected recursively; defaults currently describe legacy CFD costs, with no futures profile. | Add config keys to canonical YAML before use; require a complete futures profile. |
| `native/python/src/abi.rs`, root `Cargo.toml` | ABI payload kinds include quote, bar, feature row and observation; workspace contains six crates. | A depth payload needs a coordinated ABI extension. Preserve the active execution route; do not create a parallel crate by default. |
| `live/contract/broker.py`, `live/contract/runtime.py`, `live/contract/value_objects.py`, `live/contract/orders.py` | `BrokerAdapter` is synchronous: `submit` returns a broker ID; quote/report/execution polls return ordered deltas; positions/account return snapshots; heartbeat is UTC nanoseconds. Runtime logs intent and sent state before calling submit; `BrokerError` yields unacknowledged status and halts until reconciliation. Value objects use integer ticks/lots and source/receive times. Existing order states do not include UNKNOWN or PENDING_CANCEL. | Keep `ib_async`'s event loop behind the existing adapter and preserve existing implementations. A returned `Trade` or broker ID means sent, not accepted/filled. WP10 must extend order states and add completeness-aware reconciliation without assuming the current delta polls form an atomic startup snapshot. |
| `live/contract/reconcile.py`, `live/contract/risk_gate.py`, `live/contract/event_log.py` | Current reconciliation compares net positions and orphan execution IDs only; it has no order-snapshot or account-scope completeness field. The risk gate enforces caller-supplied configured limits and separate daily/account breach latches. The event log checks record SHA-256 and contiguous sequence, then fsyncs each append. Runtime execution application can raise on invalid side/overfill. | WP10's reconciliation result must distinguish incomplete/unknown broker snapshots from clean absence, reconcile open orders and executions as well as positions, and preserve breach latches. Convert malformed/overfill reports into durable fail-closed operator-halt evidence rather than allowing an uncaught processing exception. Keep existing event-log verification and include restart/fault evidence. |
| Legacy MT5 risk configuration | `integrations/mt5/risk_configuration.py` uses balance-percentage defaults, allows an optional USD per-symbol cap, and falls back to defaults for missing override fields; `live/contract/risk_gate.py` requires callers to pass the training/account dollar limits. | Preserve legacy MT5 behavior without claiming dollar-limit parity. The futures/IBKR path must require explicit configured dollar limits and prove alignment to training/account constraints; missing limits block admission. Do not clear the account breach latch on a new session or operator resume. |
| `live/control_plane/repository.py` | Lease, intent, fill and outbox stores commit per method. | WP10 must define and prove the aggregate transaction boundary; do not claim cross-store atomicity from existing methods. |
| `evaluation/period_role.py`, `artifacts/promotion.py` | Development/final-report roles and provenance/statistical promotion gates exist. | Reuse gates and keep software readiness distinct from scientific qualification. |
| `AGENTS.md`, `.agents/architecture.md` | Framework-first ownership and project-specific package boundaries govern reusable changes. | Implement behavior in existing owners; do not create modules named for this plan or study. |
| Python/Rust environment and CI | At `main-native` `35f2d76`, `.python-version` is `3.12`, `pyproject.toml` requires Python `>=3.12`, `rust-toolchain.toml` pins Rust `1.100.0`, and root `Cargo.toml` declares Rust `1.100`. CI's required workflow runs on `ubuntu-latest`; its environment action provisions Python 3.12 with uv `0.12.17`. `tools/check` selects `.venv-arm` on aarch64/arm64 and `.venv-x86` on x86_64 when present. CI has dependency-lock, quality, docs, architecture, contracts, and Rust-quality jobs. | The source-declared baseline is Python 3.12 / Rust 1.100.0; local architecture-matched venv availability and actual builds/tests remain unverified. Run scoped checks through the repository's existing environment and validation routes. CI source configuration is not evidence that these gates pass on this worktree. |
| CI test routing | At the same commit, `.github/workflows/ci.yml` runs CI unit groups through `./tools/check unit-shard <paths>`, covering market data/training, features/contracts, live/trading, simulation/configuration, and model/compute/integration packages; integration tests use `./tools/check integration`. Rust quality is conditional on the Rust workspace and runs `python3 -m tools.quality.rust_ci check`. | Use `unit-shard` for bounded CPU unit batches, targeted Python selectors only for narrow diagnostics/parity cases, and the integration gate only when its required services/resources are available. No current worktree baseline is established until these commands execute. |

## Existing boundaries and required deltas

| Area | Verified current owner and evidence | Plan implication and acceptance evidence |
|---|---|---|
| Package ownership | `.agents/architecture.md`, `docs/architecture/README.md`, and `.agents/domain_maps/{data,live,backtest,trading,evaluation,artifacts}.md` are the architecture maps. There is no root `ARCHITECTURE.md`. | WP00 must use these maps and verify source behavior. Do not cite the nonexistent root file. |
| Live ownership and focused suites | At the pinned source, `live/contract/` and `live/control_plane/` contain reusable broker/order/runtime and persistence contracts. `.agents/domain_maps/live.md` mostly documents the legacy MT5 path and does not enumerate those newer contracts. Remote tree listings confirm `tests/unit/live/test_contract_coverage.py`, `test_control_plane_coverage.py`, and `tests/integration/live/test_control_plane_postgres.py`. | Treat the domain map as navigation, not a complete owner inventory. Extend the actual `live/contract` and `live/control_plane` owners and their behavior-named test suites; do not create an OMS module or tests named for this plan. |
| Dataset identity | `market_data/contracts.py` owns `MarketEventSchema`, `DatasetRef`, `MarketDataset`, and `DatasetSource`. The logical ref includes dataset/instrument IDs, time bounds, timezone, schema, and provenance. | Extend these contracts only after caller review; keep vendor SDK types behind adapters. Existing contract tests include `tests/unit/market_data/test_dataset_source_contract.py`. |
| Arrow event layout | `market_data/arrow_schemas.py` owns quote, bar, instrument, normalized-event, and feature-row layouts. `market_data/event_schemas.py` validates quote/trade/bar events and availability ordering; it does not represent depth snapshots/deltas. `market_data/schema_registry.py` fingerprints physical layouts and rejects mismatches. | Add a depth schema at the market-data owner. Preserve existing schema IDs and readers. Verify source/channel sequence identity explicitly because current normalized-event duplicate validation keys `(instrument_id, source_sequence)`. Relevant fixtures are in `tests/unit/market_data/test_event_schemas.py` and `test_schema_registry.py`. |
| Futures trade quantity and activity semantics | `market_data/arrow_schemas.py::TRADE_SCHEMA` stores `price` and nullable `size` as `float64`; generic normalized events likewise use float payloads. `market_data/transforms/activity.py` explicitly selects legacy CFD activity and prioritizes `tick_count`/`tickvol`; its module contract says MT5 tick volume is not traded volume. It is consumed by legacy feature/session paths and has no activity-bar constructor. | Preserve `TRADE_SCHEMA`, normalized-event-v1, and `activity_series` legacy semantics. Add a futures trade contract with exact integer price ticks and contract quantity; build futures volume/dollar/imbalance bars only from available executed-trade quantities, never quote updates, tick counts, or CFD fallback. Keep event-to-bar transformation under `market_data/transforms/` if no existing owner fits. Add exact quantity, missing-size, ordering/availability, conservation and prefix-invariance checks in the owning market-data/feature suites. Tests were inspected but not run. |
| Immutable dataset publication | `market_data/partitioned_bars.py` owns `publish_bars_dataset`, `publish_quote_dataset`, `publish_feature_row_dataset`, `resolve_dataset`, and `verify_dataset`; `market_data/dataset_views.py` documents it as the sole partition writer and consumes only manifest-listed partitions. Current `_partitions` derives UTC event-date partitions at `source/instrument/event_kind/date`; the manifest binds layout/schema versions, source hash, identities, row counts, paths, and content hashes. | Extend the existing publisher rather than add `market_data/storage/warehouse.py`. Futures need a versioned partition/layout extension for venue/root/contract/trading-date/schema while existing layouts remain readable and immutable. A durable live-capture spool is a separate boundary only if `market_data/loading/` caller review shows no suitable owner. Keep runtime settings in `config/base/default.yaml`; a versioned instrument master is reference data, not a second settings source. |
| Cache and derived-data identity | `market_data/cache/identity.py::market_data_cache_id` hashes dataset ID, transform, config and schema version, but does not inspect data bytes. Tick-cache identity accepts `source_sha256`; bar-cache identity accepts a `source_identity`. The sole production bar-cache caller binds that identity to source bytes. `features/pipeline/feature_cache_identity.py` includes feature version, code identity, config, input arrays and train-mask content, but not a selected futures contract mapping, calendar revision, roll rule or resolved roll ledger. `artifacts/dataset_fingerprint.py` hashes logical validated table content only; `partitioned_bars.py` manifests hash raw source and partitions but have no explicit derived-roll provenance fields. `DatasetRef.dataset_id` is an identifier, not declared as a content hash. | Preserve source-byte binding and current feature-cache code/content identity. For futures-derived data, bind the effective-dated instrument-master hash, as-of calendar revision hash, roll-rule identity and resolved decision-ledger hash through the existing immutable manifest and feature-cache identity owners. A change to any such input must invalidate the corresponding derived identity even if numeric bars match. Keep the logical dataset fingerprint content-only. Do not equate a schema/version bump with content identity. Existing focused tests include `tests/unit/market_data/test_cache_storage_contract.py`, `tests/integration/test_bar_cache_manifest.py`, and `tests/unit/features/test_feature_cache_and_fit_scope.py`; add changed-provenance invalidation coverage at the owning callers. No tests were run in this audit. |
| Causal alignment and chronological splits | `market_data/transforms/align.py::align_timeframes` shifts completed HTF rows or aligns explicit close availability by forward-fill only. `market_data/splits/walkforward.py::purged_walk_forward` makes disjoint test folds and adds its optional `label_horizon` to `purge_bars`; the horizon defaults to zero. The only production Python caller found at `main-native` is `training/runner/walk_forward_validation.py`, which passes purge/embargo but omits `label_horizon`. The current research protocol declares `label_horizon_bars: 0`; `evaluation/metrics/study_design.py` validates purge >= declared horizon for registered designs, while `training/configuration/study_design_gate.py` runs that registration gate separately from the walk-forward runtime. `tests/unit/market_data/test_walkforward.py` checks horizon widening and disjoint folds; `tests/unit/training/test_walk_forward_validation_coverage.py` replaces the splitter with a stub and does not assert its arguments. | No current runtime leak is established from source alone because the frozen protocol declares zero horizon, but the runtime has no caller-level proof that its purge covers actual outcome duration. WP06 must connect the frozen horizon to supervised split callers, or validate `purge_bars` against the maximum outcome interval at the runtime boundary. Extend the existing splitter and walk-forward caller suites to assert the effective gap includes purge, embargo, and the frozen horizon, and that the caller forwards or validates it. Do not treat the optional splitter parameter or separate registration validation as proof of runtime enforcement. Keep sessions as masks and test prefix/fold boundaries in the existing market-data and training suites. |
| Execution-aware outcomes and labels | `evaluation/candidate_execution.py::replay_candidate_proposal` replays proposals through ordered ticks with entry/exit cost and quote-coverage semantics. `evaluation/candidate_outcomes.py::candidate_supervised_label` emits a binary label only for a resolved net outcome; `partition_candidate_labels` uses the shared interval splitter and retains crossing/censored rows explicitly. `evaluation/trade_ideas/outcomes.py` owns a separate replay report for structural market trades. Existing unit suites cover unresolved/censored states, costs, horizon cutoffs, resolved label timing, interval purging, and nanosecond boundaries. | Extend these behavior owners for WP06 execution-aware labeling and interval semantics before proposing a parallel `learning/supervised/labels.py`. A new module needs a demonstrated reusable learning-domain contract and documented boundary. Keep upstream Triple-Barrier/CPCV as compatible primitives or comparators; they do not replace local fills, costs, censoring, or label availability. Tests were inspected but not run. |
| Calendar, session and release availability | `market_data/transforms/align.py::align_timeframes` forward-fills completed values only. `ny_session_mask` is documented as an eligibility mask; source scan found no production `filter_session` caller. `scheduled_session_close_map` reads `session_date`/`scheduled_ny_close_broker_time` pairs from the configured CSV, and `timeframe_close_times` uses the broker-clock value to clip bar availability. Core callers include `training/runner/data_stage.py`, `features/pipeline/feature_matrix_builder.py`, and `simulation/environment/{trading_environment_factory,worker}.py`. `market_data/news/calendar.py::fomc_events` uses dates and an assumed 14:00 ET statement time; generated FOMC rows have an empty source hash. Tests cover alignment, DST conversion of the assumed time, and basic schedule loading, not as-of publication/revision history. | Preserve the current NY schedule schema and its training, feature, and simulation callers. Futures exchange calendars need a separate typed/versioned contract; do not reinterpret broker-clock close values as venue UTC. Keep session eligibility as a mask and preserve all feature bars. WP03 must add venue schedules with as-of source evidence and separate scheduled release time from observed actual release time; neither may be used before its publication/observation timestamp. Mark the existing assumed FOMC time unsuitable as actual release evidence. Reuse current alignment/session owners and add schedule-vintage and prefix-availability fixtures. Tests were inspected but not run. |
| RiskLabAI labeling compatibility | Pinned `RiskLabAI.py` commit `7d5aa11271c70d83a7069d5900d80bb08b29e481`: `src/RiskLabAI/data/labeling/labeling.py::meta_labeling` aligns the union of event and end times through `close.reindex(..., method="bfill")`; `triple_barrier` scans close samples and uses strict `>`/`<` barrier checks. `test/data/labeling/test_labeling.py::test_meta_events_and_labeling` uses event times present in the daily price index; inspected tests do not exercise off-grid alignment or future-value poisoning. | Use the upstream label path only with exact aligned timestamps or an adapter that proves causal alignment without backfill. Close-price barriers are comparators when tick/quote execution semantics differ. Preserve local event-ordered tick replay, fees, no-fill, censoring, and label-availability contracts. Add an off-grid/future-poisoning conformance fixture before any upstream labeling integration. No upstream tests or runtime checks were run. |
| RiskLabAI CPCV time semantics | At the same pin, `CombinatorialPurged._single_split` selects test groups from the full dataset and delegates training selection to `PurgedKFold._get_train_indices`, which removes overlapping/purged intervals but can retain groups both before and after each test combination. Its path tests assert split/path structure and purge examples; they do not establish an expanding, earlier-data-only training regime. | Keep CPCV as a combinatorial dependence/selection diagnostic. Do not use its future-group training splits as prospective backtest evidence or to satisfy a forward-validation gate. Preserve the plan's explicit separation between CPCV diagnostics and earlier-data-only forward claims. No upstream tests were run. |
| Fold feature fitting | `features/pipeline/walkforward_feature_fitting.py::build_walkforward_fold_features` uses bars only through validation end for causal context, masks fit rows to fold training indexes, and calls `assert_train_only_fit`; `features/pipeline/normalization.py` fits frozen-fold statistics on training rows and forward-fills the saved state. `tests/unit/features/test_feature_cache_and_fit_scope.py::test_walkforward_fold_rebuilds_using_only_fold_train_fit` poisons later-fold values and secondary validation values; `test_d1_technical_features_are_normalized_before_m1_alignment` changes future higher-timeframe inputs and checks an earlier feature is unchanged. `tests/unit/features/test_train_walkforward_contract.py` protects the train-scoped source composition. | Reuse this fold-fitting path and its cache identity rather than fitting on combined data. Verify every new fitted transform, threshold, and calibration follows the same train mask. Extend existing behavior tests for any new fitted component; source/test inspection is not a test result and none of these tests was run for this plan. `tests/unit/training/test_feature_fit_scope.py` covers the feature split mask and rejects a divergent post-split feature CSV. |
| Causal feature extension | `features/pipeline/feature_graph.py::FeatureNode` declares dependencies, required columns, timeframe, warmup, availability, validity, outputs, fit scope, config and implementation callables. `feature_registry.py` hashes declared implementations plus the full imported feature build path; `opt_in_nodes.py` declares optional feature blocks and output layouts. Existing tests cover graph contracts, node declarations, registry and opt-in layouts. No local OFI/MLOFI or FFD owner was found. | Extend the existing graph/registry/opt-in node framework for new causal features; carry explicit availability, validity, warmup, fit scope, config and output-unit contracts. Keep new features opt-in and versioned, and preserve the legacy activity/VWAP path. No new parallel feature registry. Tests were inspected, not run. |
| Python/native data ABI | `market_data/native_abi.py` declares ABI v1 layouts; `native/python/src/abi.rs` implements PyO3 conversion; Rust domain wire and unit contracts live under `native/domain/src/{wire,units}.rs`. ABI parity coverage exists in `native/python/tests/test_shared_data_abi.py`. | Treat ABI v1 as a compatibility boundary. Add a depth ABI only if the selected runtime path needs it; update both sides and parity fixtures together. |
| Native execution | Root `Cargo.toml` owns six crates. `native/python` binds `qrl-execution` and `qrl-environment`; `market_data/execution_sources.py` feeds bars and quotes into the PyO3 `ExecutionEngine`. `native/execution/src/{market,model}.rs` accepts only bars and L1 quotes; `clock.rs` orders event keys; `config.rs::ExecutionManifest` declares `none_modelled_next_event`, and `liquidity_cap_lots` is a static cap. `engine.rs` applies that cap to remaining entry lots; it is not book-depth consumption. The margin hook in `engine.rs` is optional `f64`. Python `TickBook` supports quote latency sampling/resolution, but it does not provide depth queues or the native manifest's futures event phases. `native/broker_f64` has parity fixtures but no production dependency was found in the native workspace. | Extend the active `qrl-execution`/`qrl-environment` route; do not add a nested `native/Cargo.toml` or default to `qrl-broker-f64`. Preserve legacy behavior, but require a validated futures profile for effective-dated fees/margin, exact tick/cents, feed/order/fill timing, and depth policy; omission must fail admission rather than imply zero latency, unlimited liquidity, or absent margin. Keep displayed-depth queue/fill semantics conditional on licensed MBP/MBO availability and compatible U04 evidence. Prove Python/Rust semantics at environment and event-backtest boundaries. Existing suites include `tests/integration/parity/test_native_execution_differential.py`, `tests/unit/native_environment/test_tick_execution_parity.py`, and `tests/integration/backtest/test_engine_execution_contract.py`; no tests were run in this audit. |
| Configuration and CLI | `configuration/schema.py` rejects keys absent from the defaults; `config/base/default.yaml` currently contains CFD cost settings (spread, slippage, commission, point value, and latency) and no `futures` section. `market_data/cli.py` exposes `prepare`, `discover`, and `prebuild-experiment-run-cache`. | Add each futures config key to the canonical default before reading it. Add commands through the existing CLI dispatcher; do not create a parallel CLI. Existing CFD defaults need regression fixtures. |
| Live broker and order lifecycle | `live/contract/broker.py` owns `BrokerAdapter`; `live/contract/orders.py` owns `OrderRecord`; `live/contract/runtime.py` owns `LiveExecutionRuntime` replay/process/submit behavior. The runtime rebuilds from its event log and halts until reconciliation. | Extend these contracts after tracing all callers and transaction ownership. The path is `live/contract/runtime.py`, not `live/runtime.py`. Existing runtime tests must be named from actual `tests/unit/live/` inventory at implementation time. |
| Durable control store | `live/control_plane/repository.py` contains fenced `LeaseStore`, idempotent `IntentStore` and `FillStore`, and `Outbox`. Each public write method commits its own connection transaction. | Do not assume multi-store operations are atomic. WP10 must identify the aggregate transaction boundary and add an integration-level proof for atomic order/fill/outbox updates. |
| Safety and operability | `live/contract/risk_gate.py` owns emergency halt, session/account breach latches and rate checks; `live/contract/runtime.py` polls broker, reports, fills, positions, account and heartbeat, halting on broker errors/lost heartbeat. `live/operability/` already owns a stdlib metrics registry, loopback `/metrics` HTTP endpoint, SLO evaluator, structured logger and file-backed emergency halt. There is no River drift adapter or independent watchdog. The metrics registry has no labels and no Prometheus client/deployment authentication. Focused suites include `tests/unit/live/test_operability_coverage.py` and `test_metrics_endpoint.py`. | Extend these local safety and operability owners. Keep halt and hard-breach behavior fail-closed; add watchdog/drift only as reusable behavior and test restart, network/DB failures and latch persistence. If metrics labels or external serving are added, constrain cardinality and add deployment authentication; do not imply the current local endpoint provides it. No tests were run in this audit. |
| Account policy and risk parity | `trading/account/limits.py` and `trading/risk/contracts.py::RiskState/RiskDecision` expose float-valued monetary fields; `trading/risk/guardrails.py::FTMOGuardrails` is provider-specific. `live/contract/risk_gate.py` latches daily/account floor breaches in cents, but `check()` validates halt/latches, intent expiry, quote identity/freshness/skew, lot/tick bounds and send rate; it does not reserve pending/open dollar exposure, fees or margin. Source-wide search found no daily-profit-lock implementation. | Keep legacy behavior and policy distinctions. Add a versioned exact-cent futures policy path through existing owners and prove identical configured limits/hard floors across training, simulation and live admission. Add daily-profit lock only from a reviewed effective-dated provider rule; fail closed when live account policy is missing or stale. No tests were run in this audit. |
| Shadow and live-to-sim reconciliation | `live/paper/` contains only its README; `live/app.py::run_paper` composes `LiveExecutionRuntime` with `MockBroker`, but no shadow recorder exists. `evaluation/ledger/reconciliation.py` reconciles an episode ledger against an account-state trace; `market_data/reconciliation.py` reconciles exports to normalized bars. Neither compares observed execution events against native replay. | A reusable shadow recorder is a distinct live/paper boundary. Keep shared ledger helpers in existing owners; allow a separate event-level reconciler only if caller review confirms it is not duplicating account-trace or export reconciliation. Preserve unmatched events and distinguish hypothetical, simulated, and actual broker fills. No tests were run in this audit. |
| Baseline and promotion | Root `baseline/` contains only `README.md`; reusable baseline implementations are under `trading/baselines/`. `artifacts/promotion.py::promote_to_baseline` stages and hashes payloads, validates the copy, and writes provenance; exhaustive production-source search found no caller. `experiments/registry/schema.py::TABLES` defines 14 projection tables and no promotion record. `evaluation/period_role.py` distinguishes development validation from final-report-only evaluation. | WP07 must connect a reusable immutable promotion record to the source run, artifact manifest, and validation evidence through the existing registry/publisher, then call `promote_to_baseline`; do not create a second registry/service. Preserve locked-period and statistical gates. Existing focused tests include `tests/unit/artifacts/test_artifact_promotion.py` and `test_artifact_promotion_statistical_gate.py`; add registry and integration coverage. No tests were run in this audit. |
| Existing engine reuse decision | `planning/native_modernization/engine_reuse/engine_selection.md` records an accepted CFD/bar/quote trial: NautilusTrader 2.0.0rc6 is offline comparator only; the minimal engine is experimental; HftBacktest was rejected for that CFD input because no L2 book was available. | This does not decide futures depth replay. U04 remains conditional on licensed MBP/MBO futures inputs and a compatible API at an immutable revision. Do not add HftBacktest or port its queue model before both are verified. |
| Existing upstream register | `planning/native_modernization/upstream_reuse_register.md` is the current register. Its original 48 pins remain clone/pin only; a separate section records source/API discovery for the twelve user-provided clone revisions. The decision column remains proposed, not verified. | Keep one register; do not duplicate it under `docs/implementation/`. The twelve reviewed revisions are DISCOVERED only. Exact symbols at other pins remain unverified, and no integration, dependency, build, or conformance gate is passed by source inspection. |
| RiskLabAI pin | The checked pin exposes `triple_barrier` and `meta_labeling` under `src/RiskLabAI/data/labeling/labeling.py`, FFD under `data/differentiation/differentiation.py`, CPCV under `backtest/validation/combinatorial_purged.py`, and bar builders under `data/structures/`. | Source availability is DISCOVERED only. Compare timestamp, overlap, fit-scope and label-end semantics against local contracts before any adapter; local execution-aware outcomes remain authoritative. |
| Databento pin | The checked SDK exposes historical `get_range`, live `subscribe`, symbology resolution, and definitions plus `mbp-10`/`mbo` schemas. | SDK source availability is DISCOVERED only. Dataset entitlement, cost, rate limits, license, timestamps and reconnect behavior need separate authorized checks. |
| d3rlpy, VectorBT, Skfolio pins | The checked d3rlpy pin exposes CQL/Cal-QL episode and replay-buffer APIs; VectorBT exposes `Portfolio.from_signals` and per-order/percentage cost parameters; Skfolio exposes portfolio optimization cost inputs. | Keep d3rlpy isolated due its Gymnasium pin. Use VectorBT only for screening and Skfolio only for candidate weights; neither replaces local fills, margin or ledger semantics. No compatibility or behavior is verified. |
| Research controls | `docs/research/README.md`, `docs/research/validation_protocol.md`, `evaluation/period_role.py`, and `artifacts/promotion.py` define evidence, locked-period, and promotion boundaries. | Keep code readiness separate from scientific qualification. No selection or tuning on the exposed report period; no research run is authorized by this audit. |

## WP00 disposition

The source inspection confirms reusable package owners for market data,
configuration, native execution, live contracts, persistence, and promotion.
It also identifies concrete plan corrections: use the existing architecture
maps, extend the existing upstream register, preserve ABI v1, extend the active
native execution route rather than parallel broker_f64 code by default,
condition HftBacktest on actual licensed futures depth support, and distinguish
upstream source discovery from build/conformance evidence. Bounded source/API
discovery now covers all twelve user-provided clones; dependency and runtime
compatibility remain unverified.

WP00's task-local entry gate is **complete**: the audit maps the existing
owners and known production callers for the shared boundaries in scope, records
the gaps and their acceptance owners, and the targeted local baseline suites
have executed in the dedicated CPU allocation (results below). This is a
bounded source/caller inventory; each WP must still recheck its exact callers
and dependencies before editing. The campaign-wide PART 7 workspace gate
remains **NOT PASSED** in its own report. It covers the canonical checkout and
other workspace material, so it remains separate from this worktree's software
baseline and is not claimed complete here.

## Task-local CPU baseline — 2026-12-19

- Remote `origin/main-native` still resolves to
  `35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94`, equal to this worktree HEAD.
- CPU allocation `22395635`: `batch-csl`, node `csl2`, 16 CPUs, 32 GiB,
  requested five-day limit; its `WorkDir` is this designated worktree. It
  failed after 14m25s and was replaced by allocation `22395722`, so it was not
  the only plan allocation. The later allocation is recorded in the WP11
  handoff; the latest live query reported it running on `csl2` with 16 CPUs,
  32 GiB and a five-day limit (`logs/agents/architect/20261219_quant_plan_phase1/wp11_symbol_fix_review_package.md`). Existing allocations assigned to other tasks were preserved.
- Architecture-matched x86_64 Python 3.12.16 environment: worktree `.venv`.
  No `.venv-x86` or `.venv-arm` existed. The first `tools/check` invocation
  created `.venv` and resolved the project development dependencies; no tracked
  dependency or lockfile changed.
- `QRL_PYTHON="$PWD/.venv/bin/python" ./tools/check unit-shard
  tests/unit/market_data tests/unit/live tests/unit/trading tests/unit/artifacts`:
  **exit 0; 1,609 passed, 3 skipped, 4 warnings in 56.39s**. Skip reasons:
  optional `safetensors.numpy` is not installed; two artifact staging tests
  require a second filesystem. Full output:
  `logs/agents/architect/20261219_quant_plan_phase1/wp00_unit_baseline.log`.
- `.venv/bin/python -m pytest -q
  tests/integration/parity/test_learner_contract_tapes.py
  tests/integration/parity/test_baseline_evidence_fixture.py`: **exit 0; 13
  passed in 5.90s**. Full output:
  `logs/agents/architect/20261219_quant_plan_phase1/wp00_parity_baseline.log`.
- The targeted test results establish a baseline only; they do not prove any
  proposed futures behavior, upstream compatibility, research validity, or
  PART 7 completion.
- Existing synthetic performance measurements are referenced in
  `planning/native_modernization/reports/BENCHMARK_COMPARISON.md` (engine and
  environment figures from December 15). They are engineering context for the
  then-measured workloads, not a futures workload baseline. Freeze a matched
  workload before optimizing any new hot path; no training was run.

## WP01 instrument-master foundation — 2026-12-19

- Added `market_data/futures/specs.py` with immutable `InstrumentSpec` and
  `InstrumentMaster`: exact rational tick/multiplier normalization, signed
  decimal-price-to-tick conversion, checked 64-bit bounds, ordered
  contract/effective dates, non-overlapping half-open lookup, and deterministic
  content hashing. No real contract values were guessed or populated.
- Added strict versioned YAML loading and an intentionally empty packaged
  `instrument_master.yaml`; real values remain absent until official
  contract/effective-date evidence is registered. Exported the loader through
  `market_data.futures` and configured Hatch to include the catalog.
- CPU-allocation acceptance: **14 focused tests passed**; market-data
  regression shard **589 passed, 4 warnings**; targeted Ruff format/lint and
  Mypy passed. `uv build --wheel` succeeded, and inspection confirmed the wheel
  contains byte-identical `specs.py` and `instrument_master.yaml`. Detailed
  evidence is under `logs/agents/architect/20261219_quant_plan_phase1/`.
- The WP01 instrument-master foundation gate is verified. WP01 remains in
  progress for provider-definition mapping and integration with later data and
  roll-resolution WPs; no official contract values or production consumer have
  been added.

## WP02 futures event contracts and raw publication — 2026-12-19

- Extended the existing `market_data.event_schemas` owner with frozen Arrow
  schemas for exact integer-tick futures trades and depth events. Contracts
  preserve signed prices, source/channel sequence scope, event/receive/
  availability clocks, real-or-null order IDs, and snapshot/delta/reset actions.
  Validators reject duplicate channel sequences, unavailable-before-receive
  rows, non-positive trade sizes, invalid book levels, fabricated reset levels,
  and mismatched record/action types. Registered both schema IDs and golden
  layout fingerprints without changing legacy layouts.
- Extended `market_data.partitioned_bars` with trade/depth validation,
  effective-dated instrument-master resolution, immutable UTC-event-date
  partitions, versioned venue/root/contract/schema path dimensions, and
  manifests bound to the semantic instrument-master hash. Dataset resolution
  checks the new path/manifest identities; verification rechecks Arrow schema,
  content hashes, event validity, and source/venue/schema identity. Existing
  bar/quote/feature manifest bytes and path layout remain unchanged.
- Corrected WP02's raw partition date to UTC event date. WP03 owns the as-of
  venue calendar needed to assign a true trading date; labeling WP02 raw data
  with trading dates before that contract exists would introduce guessed
  session semantics. WP03 rolled/derived datasets retain trading-date
  partitioning bound to calendar and roll-ledger hashes.
- Added `dataset_sql.futures_event_tape_sql` to query only verified,
  manifest-listed trade/depth partitions, with UTC-date pruning and deterministic
  availability/source/channel/sequence order. Existing DuckDB read-model and
  bar/quote query behavior remains unchanged.
- In allocation `22395722`, focused event/schema tests passed (**41 passed**),
  publisher and existing partition-resolution tests passed (**23 passed**),
  publisher/SQL tests passed (**24 passed**), and the complete market-data unit
  shard passed (**602 passed, 4 warnings**).
  Targeted Mypy and Ruff format/lint pass. Logs are under
  `logs/agents/architect/20261219_quant_plan_phase1/` (`wp02_event_schema_green_final.log`,
  `wp02_publisher_green.log`, `wp02_query_green_final.log`,
  `wp02_market_data_regression_final.log`, `wp02_mypy_final_all.log`,
  `wp02_ruff_check_final_all.log`).
- WP02 remains in progress: this increment does not implement Databento
  historical/live adapters, paid-fetch admission and resumption, durable live
  spool, entitlement manifests, or capture
  reconciliation. No provider data was requested or downloaded.

## WP08 SCOPE-RL API and test inventory — 2026-12-18

Read-only inspection of the user-provided `scope-rl` clone at
`b1c9e9fbfddd924362160ec5e9f9f071abc7b7ea` confirmed these public entry points:

- `scope_rl.ope.ope.OffPolicyEvaluation.estimate_policy_value(input_dict, compared_estimators=None, behavior_policy_name=None, dataset_id=None)`.
- `OffPolicyEvaluation.estimate_intervals` accepts the same inputs plus `alpha=0.05`, `ci="bootstrap"`, `n_bootstrap_samples=100`, and `random_state=None`.
- `CumulativeDistributionOPE.estimate_conditional_value_at_risk` accepts `input_dict`, optional estimator names, behavior-policy name, dataset ID, and alpha values.
- `CreateOPEInput.obtain_whole_inputs` constructs evaluation-policy inputs and may fit value/weight models and compute on-policy estimates. Its input is an OPE-specific logged-dataset contract, not arbitrary simulator output.

The named upstream files `tests/scope_rl/ope/test_ope.py`,
`test_estimators_continuous.py`, and `test_estimators_discrete.py` each contain
only a single `# TODO` line at this revision. They provide no executable test
coverage. No upstream tests or dependency checks were run. WP08 remains
conditional on verified behavior-policy probabilities/densities, trajectory
boundaries, action support, and estimator assumptions; otherwise report OPE as
unavailable. The implementation plan now records the signatures and the test
coverage limitation. This is source discovery only, not API compatibility or
finance-semantic validation.

## WP08 d3rlpy learner, buffer, and export audit — 2026-12-18

Read-only inspection of the user-provided `d3rlpy` clone at
`38c34b6f99fde82875e2ad81d1ba1f7a7da34137` confirmed:

- `CQLConfig.create` constructs continuous `CQL`; `DiscreteCQLConfig` is a
  separate discrete-action algorithm.
- `QLearningAlgoBase.fit(dataset: ReplayBufferBase, n_steps, ...)` is the
  inherited offline-training interface. The replay buffer supports episode
  append/clip, transition/trajectory sampling, dump, and load.
- `QLearningAlgoBase.save_policy` exports TorchScript (`.pt`) and ONNX
  (`.onnx`). `tests/algos/qlearning/test_cql.py` uses the shared algorithm test
  helper; `tests/algos/qlearning/algo_test.py` exports both formats and checks
  output shapes with ONNX Runtime. `tests/dataset/test_replay_buffer.py`
  covers terminal/timeout clipping, dump/load, and sampling.

The upstream export tests do not establish parity with the Quant serving
contract, causal feature production, action/risk adapters, or behavior on the
project's canonical Arrow episodes. No upstream tests or dependency checks were
run. The implementation plan now records the verified export support and
preserves local serving and episode-parity gates.

## WP09 skfolio CVaR and estimator-composition audit — 2026-12-18

Read-only inspection of the pinned `skfolio` clone at
`fbd426f8b428ed7323be4921a704efdc071473be` confirmed that
`HierarchicalRiskParity`, `NestedClustersOptimization`, and `RiskBudgeting` are
public exports from `skfolio.optimization`. HRP accepts `RiskMeasure.CVAR`, and
the pinned HRP tests include CVaR cases. RiskBudgeting accepts CVaR and a custom
risk-budget vector, and its parameterized risk-measure tests include CVaR. NCO
accepts injected inner/outer estimators; its documentation demonstrates an
outer `RiskBudgeting(risk_measure=CVAR)`, but the pinned NCO tests do not cover
that exact composition.

These APIs produce fractional portfolio weights and do not replace Quant's
integer-contract conversion, margin, account risk, or execution rules. No
upstream tests or dependency checks were run. The plan now records the
source-backed CVaR scope and preserves the untested NCO composition as an
implementation acceptance item.

## WP11 ib_async request and fill-event audit — 2026-12-18

Read-only inspection of the pinned `ib_async` clone at
`a99250062f825edf9bf273e041183220039eab10` confirmed that `placeOrder` sends
the request, creates/updates a local `Trade`, and returns it; a new local trade
starts in `PendingSubmit`. Subsequent broker status, fill, and commission
callbacks update that object. `reqOpenOrdersAsync` and `reqAllOpenOrdersAsync`
share a singleton response that does not encode which request scope was used;
`reqCompletedOrdersAsync` also refuses an overlapping request with a different
`apiOnly` argument.

Inspected upstream tests show request-argument sharing/refusal in
`tests/test_request_lifecycle.py`, fill-history/live deduplication and
execDetails/commission pairing in `tests/test_cross_handler_invariants.py`,
and event cleanup in `tests/test_clean_disconnect.py`. These cover useful
transport behavior, not an account-scoped complete snapshot or proof that a
completed-order interval is exhaustive. The implementation plan now makes
that distinction explicit. No upstream tests or dependency checks were run.

## Additional remote source anchors — 2026-12-18 15:23 UTC

These files were fetched read-only from GitHub at the same immutable
`main-native` commit above. Blob IDs are recorded for exact source provenance.
This narrows package-boundary evidence; it does not complete WP00 caller graphs
or provide runtime/test evidence.

| Remote source at `35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94` | Blob | Confirmed source contract | Audit implication |
|---|---|---|---|
| [`Cargo.toml`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/Cargo.toml) | `399103d2f12f7a77907147bed7a34874d8e00918` | Root workspace includes six crates, Rust 1.100, and forbids unsafe code while denying Clippy `all`. | Extend the existing workspace and honor pinned toolchain/lint contracts; no nested workspace. |
| [`learning/learner_factory.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/learning/learner_factory.py) | `309be809d28b5f7edca6e604679e41464f6b94ec` | `build_learner` lazily dispatches only `stable_baselines3` and `supervised_torch_reference` behind `learning.contracts.Learner`. | Add any learner through this factory/contract after tracing its callers; avoid eager optional-backend imports. |
| [`artifacts/promotion.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/artifacts/promotion.py) | `d6aebd36cd3c7f26cad74024681cef2410c30532` | Statistical promotion evidence validates DSR/PBO/seed thresholds and records command plus checks before accepting baseline validation. | Preserve the reusable promotion gate and bind any futures promotion to registered evidence; caller status remains separately audited. |
| [`evaluation/period_role.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/evaluation/period_role.py) | `18a96c6bb113e637f14f968009e2dfbc349765d0` | Evaluation roles are `development_validation` and `final_report_only`; final evaluation starts at the configured test boundary, while development-only returns no evaluation interval. | Reuse the existing period-role contract; no model/threshold selection on report-only dates. |
| [`market_data/execution_sources.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/market_data/execution_sources.py) | `decd2202f097f156240e9923ed7ee9292dd762a2` | Native market sources convert bars/quotes to integer ticks and yield deterministic `(time_ns, seq)` order; invalid layouts/prices fail rather than being silently dropped. | Extend the current source boundary for futures depth only after schema and ABI ownership is frozen. |

**WP00 remains incomplete.** These remote file fetches do not prove all caller
relationships, local environment availability, focused test results, or the
workspace acceptance gate. No source was changed and no tests/builds ran.

### Promotion caller search revision limit

The repository's GitHub code-search endpoint returned results at the default
`main` revision `60feddce906dc81b14f993343285b2c4e5388599` even when the request
included the `main-native` commit as a query parameter. At that default-branch
revision, `artifacts/promotion.py` has blob `9298b2f230ab75ad7c584619289a0429012f1e08`;
the pinned `main-native` file has different blob
`d6aebd36cd3c7f26cad74024681cef2410c30532`. Therefore that search cannot prove
the caller graph for this plan's exact source revision. The prior bounded
search result is retained as a lead only; the exact-commit scan below is the
caller evidence used for WP07.

The earlier candidate-path scan was superseded by an in-memory scan of the
remote source archive at exact commit
`35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94`. It examined all 1,191 non-test
Python files and found four direct-reference lines: the function definition
and package re-export in `artifacts/`, plus `evaluation/metrics/pbo.py`'s
import of `StatisticalGate` only. No non-test Python production caller of
`promote_to_baseline` exists at this revision. WP07 therefore needs to add a
registered caller through the existing artifact/registry owner. The scan does
not cover non-Python dynamic invocation or external callers; retain that limit
in the implementation review.

## WP07 registry extension seam — 2026-12-18 16:08 UTC

Exact-revision remote source confirms where a reusable promotion record should
live:

| Source | Blob | Current responsibility |
|---|---|---|
| `experiments/registry/schema.py` | `908c55a7e524f2ad48b36b9704ef587d3bdeaa90` | Declares 14 logical tables, keys, validation vocabularies, and projection DDL; none records baseline promotion. |
| `experiments/registry/publish.py` | `96c1f18ad8bef9ca1b0bc1bf7d16f7b86435c884` | Builds rows from canonical run/evaluation artifacts and publishes immutable registry records. |
| `experiments/registry/run_completion.py` | `76f11d4897e08991b26114257e3fd086fd741a68` | `record_run_completion` publishes one run attempt, not a baseline decision. |
| `tests/integration/parity/test_result_registry_run_completion.py` | `62a9005b1c3396586f27b6e548bcfa2489d8622a` | Existing cases cover completion identity validation and registry read-model reconstruction. |

The plan now points WP07 at the existing registry schema/publisher for an
immutable, reusable promotion record, while keeping run completion distinct
from model promotion. This identifies the extension seam; registry key and
record schema still require interface freeze after the workspace gate.

Remote test inventory at the same commit shows:

| Suite | Blob | Present coverage (not run) |
|---|---|---|
| `tests/unit/artifacts/test_artifact_promotion.py` | `c7da0e10f20bb1c860811c3214206647edcda0d1` | 10 cases cover validated file/directory publication, failed validation cleanup, staged-payload mutation, no-overwrite, retention/lineage, symlink identity, special entries, and validation evidence. |
| `tests/unit/artifacts/test_artifact_promotion_statistical_gate.py` | `a687e1a9e44ef8038792e4f9d3dad33c0e7d5d66` | 3 cases cover DSR/PBO/seed thresholds and the required-statistical-gate guard. |
| `tests/unit/experiments/test_result_registry_records.py` | `a2eda99deb29a4b90ba659ee3b949d17242e71a3` | 14 cases cover registry row constraints, canonical publication bytes, schema/version rejection, and integrity. |
| `tests/integration/parity/test_result_registry_run_completion.py` | `62a9005b1c3396586f27b6e548bcfa2489d8622a` | 5 cases cover run identity/completion publication and read-model rebuild; no baseline-promotion record exists to test. |

The plan now assigns the new behavior to a behavior-named registry promotion
integration suite and the existing owning unit suites; it does not overload
run-completion tests. Existing suite presence is not execution evidence.

## Caller-path audit refresh — 2026-12-18

The following additional callers were fetched from GitHub at the immutable
`main-native` commit above. This establishes concrete current call paths for two
shared contracts; these are source observations, not test results.

| Contract | Caller path and observed use | Blob |
|---|---|---|
| `build_learner` | [`training/setup/learner.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/training/setup/learner.py) wraps the stable-Baselines3 selection; [`training/runner/seed_runtime.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/training/runner/seed_runtime.py) invokes that wrapper in the training run path. | `training/setup/learner.py`: `5c6a7bc73e1e3d4066a4ab3d2efa064b43b4e794`; `training/runner/seed_runtime.py`: `86729cdc1d5d47a837ebc32f486a598fec0ccae2` |
| `evaluation_period_role` | [`training/runner/data_stage.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/training/runner/data_stage.py) chooses input end and split dates; `training/runner/seed_runtime.py` applies the role to checkpoint selection and evaluation artifacts; [`training/artifacts/aggregation.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/training/artifacts/aggregation.py) records aggregate period role; [`research_tools/trading/evaluation/score_rule_baselines.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/research_tools/trading/evaluation/score_rule_baselines.py) assigns the same role when splitting rule-baseline scoring data. | `training/runner/data_stage.py`: `382307a16c88720162a3ebd60f5536bcde637ae7`; `training/artifacts/aggregation.py`: `fe747b81911c5655d963c9032774ea553f5f43ae`; `research_tools/trading/evaluation/score_rule_baselines.py`: `cb83af4bad50f5bbc9737d971bd8065d1734d109` |

These paths narrow the implementation seams: futures data-window changes
must preserve the existing data-stage and evaluation-role contract; new
learners belong behind `build_training_learner` and `build_learner`. Remaining
WP00 gaps include complete caller/import graphs for the remaining shared
contracts, local environment availability, focused test results, and the
workspace acceptance gate. The exact-revision Python scan establishes that
WP07 must add a registered production promotion caller.

## WP17 orchestration owner and focused test inventory — 2026-12-18

Remote source inspection at `main-native` confirms WP17 has existing reusable
owners:

| Remote file | Blob | Source contract / test scope |
|---|---|---|
| [`experiments/runs/task_graph.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/experiments/runs/task_graph.py) | `c1a2b1fec7fe2a79c3848d3e7b6a942e5e7ecf65` | Immutable `TaskSpec` carries dependencies, retry policy and input digests; DAG errors cover duplicate/unknown dependencies and cycles. |
| [`experiments/runs/task_controller.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/experiments/runs/task_controller.py) | `ff61cf054c0123dda80407c68033140cf5a3e410` | `TaskController` is the sole `run_state.json` writer; each step reconciles committed worker state, applies retry policy, propagates dependency failures, and dispatches ready tasks within allocation capacity. |
| [`tests/unit/experiments/test_task_graph.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/tests/unit/experiments/test_task_graph.py) | `d1df653b15d3348515730a164c69adb49dc9b386` | Existing cases cover task-spec validation, cycle rejection, shared-arm deduplication, and dependency errors. |
| [`tests/unit/experiments/test_task_controller.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/tests/unit/experiments/test_task_controller.py) | `cd738a062b76e341a1e6dc61812780473b43d83d` | Existing acceptance cases cover DAG dispatch, retry, crash recovery, duplicate completion, resume, and dry resolve. |

WP17 therefore extends these modules and their focused suites only where the
tracking adapters require new behavior. Do not build a parallel orchestration
layer. These files were source-inspected remotely; the tests were not run.
This does not clear the overall WP00 gate or the workspace acceptance gate.

## WP10 OMS contract and focused suite anchors — 2026-12-18

Remote source at the pinned `main-native` commit confirms the existing lifecycle
and its limits:

| Remote file | Blob | Source observation | Existing focused coverage (present, not run) |
|---|---|---|---|
| [`live/contract/orders.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/live/contract/orders.py) | `4bd49eee2ac8fce842ec3c45f74bb22ab00ee297` | `OrderState` has INTENT/SENT/ACKED/PARTIALLY_FILLED/FILLED/REJECTED/CANCELED/EXPIRED. `OrderRecord` deduplicates executions and rejects overfills, side mismatch, stale status sequence, terminal-state updates, and backward transitions. UNKNOWN and PENDING_CANCEL are absent. | `tests/unit/live/test_contract_coverage.py`: transition paths, duplicate executions, partial/full fills, cancel/fill, overfill, side mismatch, stale/terminal/backward status. |
| [`live/contract/reconcile.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/live/contract/reconcile.py) | `03321f3d7616564a1f3894e8efed6b5a5910412d` | `ReconciliationReport` contains position mismatches and orphan execution IDs only; `clean` means those two collections are empty. No account/request scope, open-order set, or completeness indicator exists. | `tests/unit/live/test_contract_coverage.py`: clean positions, sorted mismatches, and sorted orphan IDs. |
| [`live/contract/runtime.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/live/contract/runtime.py) | `77c28ece16fc99f6b124cba29570ef578cd670ab` | Existing owner exposes replay, submit, cancel, process, operator resume, and broker-report application. This is the runtime seam for durable fail-closed handling. | Focused runtime cases are in the same behavior-named live contract suite; do not introduce a parallel runtime. |
| [`live/control_plane/repository.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/live/control_plane/repository.py) | `71b2ab7765a2941d671803e3b4992d9050602bc9` | LeaseStore, IntentStore, FillStore, and Outbox are separate repository owners; each public method manages its own connection/commit. | `tests/unit/live/test_control_plane_coverage.py` covers migration digests, fencing, intent idempotency, and store writes; `tests/integration/live/test_control_plane_postgres.py` contains a real PostgreSQL invariant test. |

WP10 should extend these owners with completeness-aware account/open-order
reconciliation and explicit UNKNOWN/PENDING_CANCEL semantics, then prove the
cross-store transaction boundary at an integration seam. Existing test presence
is not evidence that these future behaviors pass. No tests or builds ran.

## WP11 local broker test seam inventory — 2026-12-18 15:54 UTC

Remote `main-native` was rechecked immediately before this inventory and still
resolves to `35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94`, equal to the task
worktree HEAD. The following are remote source/test inventory results at that
immutable revision; no test was run:

| Remote path | Blob/tree | Evidence and consequence |
|---|---|---|
| `integrations/` | tree `7ce088891ad1de4516ff5020136fff6553590d3a` | Contains `README.md`, `__init__.py`, and `mt5/`; no IBKR package exists at this revision. WP11 must verify the integration package boundary/callers before creating an IBKR adapter path. |
| `tests/unit/live/test_contract_coverage.py` | blob `122aca3b780b9969dd4d5e708d9cebea13d5796d` | 92 test functions cover the synchronous `BrokerAdapter` protocol, mock broker, order transitions, runtime submit/cancel/process behavior, reconciliation, duplicate/orphan fills, and fail-closed paths. The suite does not exercise an IBKR adapter or asyncio bridge. |
| `tests/unit/live/test_control_plane_coverage.py` | blob `47de453f0d7a4f5f5c11027cb3c142452ed65883` | 20 test functions cover migration digests, fencing, intent idempotency, fill dedupe, and outbox operations; these are store-level cases, not proof of an aggregate OMS transaction. |
| `tests/integration/live/test_control_plane_postgres.py` | source is present at this revision | One PostgreSQL invariant test exists. Its presence does not establish that it was executed or that the WP10 transaction acceptance is met. |

The unit-live directory listing contains no IBKR-specific test module. Add
adapter behavior to the existing live contract suite where appropriate and a
focused integration test for the caller/runtime boundary; preserve the
separate WP10 PostgreSQL transaction proof. The plan's fake-transport cases
remain required, and this source inventory does not clear WP00 or the
workspace acceptance gate.

## WP11 pinned ib_async test behavior — 2026-12-18 15:55 UTC

The authorized shallow clone is clean at the plan's pinned commit
`a99250062f825edf9bf273e041183220039eab10`. Read-only test-name inspection
confirms:

- `tests/test_cross_handler_invariants.py` covers callback ordering and
  idempotency, partial/duplicate fills, execution/commission pairing,
  historical-versus-live events, and bracket parent/child wiring.
- `tests/test_request_lifecycle.py` covers cancellation/refusal/timeout and
  completion of asynchronous requests; it is not order lifecycle coverage.
- `tests/test_clean_disconnect.py` covers in-flight request failure,
  subscription teardown, and nonterminal live-trade disconnect state.

These are useful behavioral references for adapter fault tapes, especially
duplicate callbacks and disconnect handling. They do not prove the local
adapter bridge, account-scoped snapshot completeness, durable OMS behavior, or
provider capability/entitlement. No upstream or local tests were run.

## WP11 local runtime and MT5 boundary — 2026-12-18 16:00 UTC

Remote source at the verified `main-native` HEAD confirms the current seam:

| Remote path | Blob | Source observation | Plan consequence |
|---|---|---|---|
| [`live/app.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/live/app.py) | `f9c6bb4031909d93b8bafcc4dfbd1d1b8d72a635` | The `paper` command constructs `MockBroker` and passes it to `LiveExecutionRuntime.open`. | This is a mock-backed composition path, not an IBKR or MT5 live path. |
| [`live/contract/runtime.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/live/contract/runtime.py) | `77c28ece16fc99f6b124cba29570ef578cd670ab` | Runtime owns a `BrokerAdapter` and receives it through its constructor/open path. | Implement IBKR behind this protocol only after WP10 lifecycle and completeness contracts are frozen. |
| [`integrations/mt5/adapters/trader.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/integrations/mt5/adapters/trader.py) | `feceb28774078ec3f52fd7f38cc5105701e252b4` | Defines a separate abstract `Trader` surface (`open_position`, `close_positions`, position queries, break-even, sizing). | This is not the `BrokerAdapter` protocol; do not assume direct substitutability. |
| [`integrations/mt5/domain/trader.py`](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/35f2d76cc55085c52a541fe6b1fb6a9c63c8fb94/integrations/mt5/domain/trader.py) | `9b7a0801016d91bf30a3324d3631a7d868e4b947` | `MT5Trader` implements that legacy interface and calls MetaTrader5 APIs directly. Some result/position methods intentionally collapse broker failures to `None` or an empty frame. | Preserve the separate legacy API and entry points; do not claim it satisfies the stricter futures OMS contract or rewrite it as a side effect of WP11. |

This narrows the reviewed production composition surface but is not a
repository-wide complete caller graph. The WP11 plan now records the distinct
MT5 contract and avoids the earlier implication that every existing adapter
already implements `BrokerAdapter`. No tests ran and no product source changed.

## Integrated implementation and reviewer follow-up — 2026-12-19

- Integrated CPU unit shard in allocation `22395722`: **1,769 passed, 3 skipped, 4 warnings in 74.92s**. Log: `logs/agents/architect/20261219_quant_plan_phase1/review_integrated_shard.log`. This includes market data, live, trading, artifacts, configuration, Databento historical/normalization, and tracking adapter suites.
- Reviewer fixes: futures risk accepts signed tick prices; reservation cents include stop risk plus round-trip fees; durable submission refuses undersized reservations; unverified caller-provided futures risk state fails closed for live mode; normalized Databento provenance includes instrument specs/schema dependencies and DBN decoder version; legacy-only nonpositive-price refusal remains separate from futures signed ticks.
- OMS now retains canceled/expired reservation until a subsequent clean account reconciliation and refuses replacement of filled/other terminal predecessors. A follow-up audit found that ordinary snapshot completeness does not attest execution finality, and a late fill after a qualifying snapshot must invalidate it. `BrokerSnapshot` now carries optional `execution_final_through_ns`; snapshots containing canceled/expired orders require a watermark covering `as_of_ns` before they can qualify. Reservation release and replacement also require the watermark and no later execution event. Replacement lots cannot exceed predecessor remaining lots. Broker adapters that cannot attest this watermark cannot authorize automatic cancel/replace; the IBKR adapter is not yet implemented.
- Focused review-fix tests: **9 passed, 143 deselected** in `execution_finality_green.log`. The earlier RED run confirms the new finality behavior failed before implementation (`execution_finality_red2.log`). The live PostgreSQL test has been extended for late-fill invalidation and replacement sizing, but has not yet been run against a database.
- Live entry remains unavailable until durable risk-state verification is implemented and a provider-backed policy, entitlement, deployment approval, and account evidence are present. No provider or broker calls occurred.
- WP02 remains partial until the live stream, durable capture/spool, reconnect/gap recovery, entitlement, and capture-reconciliation contracts are implemented. An independent review led to source/test changes requiring an injected verifier before filesystem or SDK access, one byte quota across raw data and journal, finite capture duration, failure manifests with physical file evidence, and reconnect markers explicitly labeled as timestamp-discontinuity candidates rather than verified sequence gaps. Post-review fake-client tests passed **24 tests** in `logs/agents/architect/20261219_quant_plan_phase1/wp02_stream_review_green_final.log` and were included in the consolidated affected shard. No provider call occurred. The verifier is an interface only, so production capture remains blocked until an approved provider-backed verifier exists. WP17 remains an injected-client seam until concrete upstream backends, package compatibility, and registry/run-completion integration are verified.
- **Ruling:** Keep Databento source sequence as a feed-scoped field, not a unique row key. The pinned MBO fixture contains distinct records sharing publisher/channel/sequence/timestamp while order IDs differ; exact DBN-byte duplicates are removed within a timestamp cohort, then deterministic archive ordinal supplies `event_index`. Treating the sequence as unique would collapse legitimate records or quarantine valid data. If this ruling is wrong for a selected feed schema, duplicate/conflict detection could miss records; verify against each official schema before production entitlement.
- Phase 1 remains **INCOMPLETE**. CPU implementation/checks continue in this worktree; no GPU Phase 2 request or work has started. Campaign PART 7 remains separately NOT PASSED.
- WP02 live capture increment: added `integrations/databento/stream.py` with explicit symbols/schema, declared entitlement reference, finite raw-byte ceiling, injected SDK boundary, fsynced DBN writes, reconnect journal, and failure manifests. Post-review source requires an injected entitlement verifier before filesystem or SDK access, shares a byte quota across raw data and journal, enforces finite capture duration, retains physical file evidence on failure, and labels reconnect time changes as candidates rather than verified gaps. The updated fake-client tests pass **25 cases** (see the final review section). Feed sequence gaps, resumable sessions, normalization, and Parquet/QuestDB publication are still unimplemented; no provider connection was made.
- WP10 readiness follow-up: any `order_status` or `execution` event after the latest clean reconciliation now blocks durable entry readiness until another clean snapshot; intent and dispatch markers for the candidate do not self-invalidate. Replacement size is bounded by reconciled predecessor remaining lots. Focused combined safety tests passed **10 passed, 143 deselected** (`wp10_finality_readiness_green2.log`). The PostgreSQL regression now covers readiness false after a late fill and true after a subsequent finality reconciliation, but remains unexecuted because `PGDSN` is unset.
- Post-review consolidated affected unit shard ran on the existing CPU allocation `22395722` in the designated worktree: **3,724 passed, 3 skipped, 5 deselected, 4 warnings** in 228.02s (`logs/agents/architect/20261219_quant_plan_phase1/integrated_unit_shard_postreview_rerun.log`). The first collection attempt failed because an earlier environment sync had removed the pinned psycopg wheel from `.venv`; the pinned `psycopg[binary]==3.3.9` was restored in that worktree environment before the successful rerun. No PostgreSQL integration test was run and no database/provider calls occurred.
- Final scoped CPU validation on allocation `22395722`: **227 focused tests passed** across futures rollover/calendar/news, Databento history/normalization/stream, futures feature identity, OMS lifecycle/control plane, and account risk (`focused_tests_final.log`). Full-tree Ruff format check, scoped Ruff lint, and full-tree Mypy all pass (`static_gates_final4.log`). `qrl-study validate` reports **99 registered studies validated** (`study_validate_final.log`).
- Final documentation gate passes (`docs_gate_final5.log`): **49 passed**, **46 notebooks passed**, inventory current at **459 pages**, public API **883/883 documented** with zero Google-style gaps, links/inventory current, and strict Sphinx build succeeded to `docs/_build/html`. Generated API, usage, configuration, architecture, and diagram pages were refreshed after source/line changes. The first doc pass exposed 417 Google-style gaps; these were filled in the touched modules before the passing gate.
- WP03 initial software increment: added publication-aware effective-dated venue calendars, DST-safe local-time conversion, overnight session lookup, deterministic expiry/volume roll ledger, forward-linked continuous prices preserving raw prices, and futures calendar/roll provenance in feature/normalization cache identity. No official calendar or contract values were introduced. Focused tests initially found one unknown-schema error-order issue; after the minimal loader fix the focused suite passed **16 tests** (`wp03_focused_green2.log`). Subsequent independent causal/roll findings were fixed and focused-tested; the software review found no remaining defect. This does not verify venue production data or full market-data/storage integration.
- WP03 independent review identified an observed-release blackout anchored too late, nonpositive roll scaling for opposite-sign overlap prices, missing shared calendar sessions omitted from “consecutive” volume evidence, and higher-timeframe bars spanning breaks or close/reopen boundaries exposed before all included prints are available. Focused RED→GREEN selectors pass for blackout availability (**1 passed, 12 deselected**), opposite-sign overlap reset (**1 passed, 5 deselected**), missing expected paired sessions (**1 passed, 6 deselected**), and H1/D1 break/reopen alignment plus the early-close boundary (**3 passed, 8 deselected**). Re-review found no remaining defect in those specifically tested fixes. A later review still identifies session-calendar resolution and effective-time gaps, as well as missing production integrations; the WP03 increment is not fully accepted. The review also confirmed WP05 cache identity remains optional caller plumbing and calendar-wide hashes can include future revisions; every futures feature caller must pass the selected as-of revision identity, with append-future invariance as acceptance (`logs/agents/architect/20261219_quant_plan_phase1/wp05_wp17_review_brief.md`).
- Study/profile inventory was extended for Databento live capture, futures venue calendars/rolls, and feature identity tests. `qrl-study validate` now passes with **99 registered studies validated** (`wp03_study_validate2.log`).

## Final review and CPU validation update — 2026-12-19

- WP02 reconnect semantics were corrected after independent review: a later SDK timestamp is only a candidate interval, not proof of missing sequence. Capture now continues and preserves the raw bytes and hashed reconnect journal; both receipt and manifest keep source, sequence, and reconnect coverage explicitly false pending reconciliation. The updated stream suite passes **25 tests** (`logs/agents/architect/20261219_quant_plan_phase1/wp02_stream_review_fix.log`). Independent re-review found the provenance sufficient for later analysis and no concrete defect in this behavior. Sequence-level reconciliation, session resume, normalized publication, and a production entitlement verifier remain open.
- The pinned `databento-python` source (`fad69e2460ecf8136f063310deed6dac9e3ab2b1`) exposes record sequence as a raw DBN field but does not define continuity, reset, or wrap semantics. Its MBO test fixture contains non-monotone and duplicate sequence values (`1180, 1160, 1166, 1166`) on one channel; local TBBO/MBP normalization also lacks record-level channel identity. No validator was added because these facts do not support a sound gap rule. WP02 sequence validation needs an authoritative pinned DBN definition of sequence scope and allowed repetitions, plus bounded capture decoding that preserves channels and reconnect epochs.
- WP10 now bounds account, position, and open/completed-order source times by snapshot `as_of_ns`. Total-risk admission is checked atomically with reservation under the account lease. Global client-ID reuse across scopes latches a conflict, including the lost-insert race; exact same-scope replay remains idempotent and only successful inserts create reservations. The OMS race fix received independent source review. The live unit suites pass **145 tests** (`logs/agents/architect/20261219_quant_plan_phase1/wp10_final_after_reviews.log`). The PostgreSQL integration module was skipped because `PGDSN` is unset (`wp10_postgres_acceptance.log`); database transaction, concurrency, and migration behavior remain unverified.
- WP17 now publishes immutable Optuna trial outcomes in publication schema v4 and rejects mixed frozen design, objective, dataset, or sampler-seed identity for one study across publications. Development-only design projection is validated before publication. These changes and the WP02/WP10 updates pass the consolidated focused shard: **239 passed** (`logs/agents/architect/20261219_quant_plan_phase1/final_consolidated_after_reviews.log`).
- Final CPU static gates pass: full-tree Ruff format check, package-scoped Ruff lint, and full-tree Mypy (`logs/agents/architect/20261219_quant_plan_phase1/final_static_after_format.log`). The documentation gate passes: **49 checks**, **46 notebooks**, **459-page inventory**, **883/883 public callables**, and strict Sphinx build succeeded (`logs/agents/architect/20261219_quant_plan_phase1/final_docs_after_reviews.log`).
- All implementation and generated evidence remain in this worktree and branch. No changes were staged or committed; no GPU Phase 2 work or provider/database calls were started. Phase 1 remains **INCOMPLETE** because other required work packages and external verification gates remain.

## Independent-review addendum — 2026-12-19

- Allocation history correction: `22395635` failed after 14m25s and was
  replaced by `22395722`. At the latest live Slurm query, `22395722` was
  running on `csl2` with 16 CPUs, 32 GiB and a five-day limit. The WP11
  verification ran on that allocation (`logs/agents/architect/20261219_quant_plan_phase1/wp11_symbol_fix_review_package.md`);
  scheduler state is only asserted as of that query.
- WP11's final symbol-routing re-review was clean for both findings: submission
  rejects a mismatched configured symbol, and executions with absent or
  mismatched symbol attribution fail closed. The focused adapter suite passes
  **9 tests** on `22395722`. The adapter remains an injected normalized-client
  seam; concrete `ib_async` binding, account snapshot completeness and
  commission pairing remain unverified (`logs/agents/quantitative_trading_engineer/20261219_wp11_ibkr_adapter/final_focused.log`,
  `logs/agents/architect/20261219_quant_plan_phase1/wp11_symbol_fix_review_package.md`).
- WP03's initial review found session-calendar and effective-time gaps after
  earlier focused fixes. Those software gaps are now closed for the reviewed
  slice: the volume window resolves every traversed date as of decision time,
  hashes revision provenance for open and closed rows, and rejects roll
  effective times outside open sessions or inside maintenance breaks. The final
  focused calendar/roll selector passed **24 tests**, scoped Ruff/Mypy and
  whitespace checks passed, and independent round-2 review approved
  (`logs/agents/data_scientist_engineer/20261219_wp03_calendar_session_resolution/report.md`,
  `logs/agents/architect/20261219_quant_plan_phase1/independent_reviews.md`).
  Full WP03 readiness remains partial: no approved production venue-calendar
  values or production consumer are present, and contract-evidence provenance
  linkage to the instrument master remains unverified.
- WP05 caller-level identity propagation is implemented and independently
  approved in round 2. The real training data stage passes typed identity
  through cache hashing, cache paths, feature-build kwargs, and walk-forward;
  production caller tests show each identity component changes the key/path and
  an appended later-unpublished revision preserves the earlier as-of key/path.
  The focused selector passed **38 tests** and scoped Ruff/Mypy checks passed
  (`logs/agents/data_scientist_engineer/20261219_wp05_feature_caller_identity/report.md`,
  `logs/agents/architect/20261219_quant_plan_phase1/wp05_feature_identity_review_package.md`).
  The production futures resolver, approved identity values, and producer remain
  absent, so no production futures study readiness is claimed.
- WP17's sequential prepublication reference-integrity bug is fixed: the
  adapter now requires the study and its dataset references before persisting
  an Optuna trial publication. The combined adapter and registry-projection
  selector passes **42/42 in 35.20s** on allocation `22395722`; this final-code
  result supersedes the earlier **31 passed, 11 failed** snapshot
  (`logs/agents/architect/20261219_quant_plan_phase1/wp17_combined_registry_gate.log`).
  Independent re-review found no new blocking defect. Concrete upstream
  Optuna/DVC/MLflow client compatibility, full static checks, and PostgreSQL or
  provider verification remain unverified. See the task report and review record
  for scope and prior attribution limits
  (`logs/agents/ml_engineer/20261219_wp17_ref_integrity/report.md`,
  `logs/agents/architect/20261219_quant_plan_phase1/independent_reviews.md`).
- Databento channel identity is not established by the current normalized
  records: TBBO/MBP channel IDs are synthesized. The pinned Python source does
  not define sequence scope, reset, and ordering semantics sufficiently to
  verify continuity. Source/sequence/reconnect coverage therefore remains
  explicitly unverified; do not treat candidate timestamp intervals as
  sequence gaps (`integrations/databento/normalize.py`,
  `integrations/databento/stream.py`,
  `logs/agents/architect/20261219_quant_plan_phase1/wp02_stream_review_fix.log`).
- Phase 1 remains **INCOMPLETE**. The separate campaign-wide PART 7 workspace
  gate remains **NOT PASSED**; neither status is changed by this addendum.

## Final CPU validation and official-source follow-up — 2026-12-19

- The final docs run passed **49 selector tests**, **46 notebook checks**, a
  current **460-page** inventory, **908/908** public callables with no
  Google-style gaps, current configuration/diagram/API usage references, and a
  strict Sphinx build (`logs/agents/architect/20261219_quant_plan_phase1/docs_gate_final3_22395722.log`).
- The consolidated Rust quality command passed format, clippy, workspace build,
  workspace tests, documentation, `cargo audit`, and `cargo deny check` on
  allocation `22395722` (`logs/agents/architect/20261219_quant_plan_phase1/rust_quality_phase1_post_wp04_22395722.json`).
  `cargo deny` reported unmatched license-allowance warnings; all four deny
  checks passed.
- WP17 now accepts an optional injected MLflow projection client at the
  experiment execution boundary. Canonical run completion is published first;
  projection failures are recorded separately and leave engineering status,
  completion markers, and promotion decisions unchanged. Offline lifecycle
  tests passed (**12 passed, 4 deselected**), Ruff format/lint passed, and the
  independent review approved the change. No service credentials, deployment
  configuration, live MLflow calls, or pinned upstream compatibility checks
  were used. Receipts:
  `logs/agents/ml_engineer/20261219_wp17_projection_hook/final.log` and
  `logs/agents/independent_reviewer/20261219_wp17_projection_hook_review/report.md`.
- WP04 `TickBook` now rejects non-positive/crossed quote rows and returns no
  executable quote when arrival or capped-wait arithmetic overflows, including
  the randomized nearest-quote fallback. Test-first RED/GREEN package runs,
  formatting, and whitespace checks passed; detailed receipts are under
  `logs/agents/quantitative_trading_engineer/20261219_wp04_cpu_slice_audit/`.
- Official-source notes are under `logs/agents/data_scientist_engineer/`:
  CME product pages substantiate the reference tick/multiplier examples but do
  not provide the effective revision history required for an as-of catalog;
  CME trading-hours pages show regular sessions and scheduled breaks but do
  not expose stable row-level publication/effective revisions; Databento's
  reconnect callbacks expose timestamps, while sequence scope/reset semantics
  remain feed-specific. These sources do not clear production data gates.
- The WP00 cross-interface review records four remaining producer/consumer
  seams: capture-to-normalized publication/resume, calendar/roll evidence to
  production resolution/cache identity, provider snapshot completeness/source
  attestation (the local OMS PostgreSQL gate now passes), and futures risk
  policy across simulation/live admission. WP06's label contract
  still lacks a frozen bar-horizon-to-replay-exit mapping and a fully specified
  net-profit criterion; a source-backed design recommendation is recorded in
  its contract-recheck report. WP17 now accepts an optional injected MLflow
  client after canonical publication; focused tests and independent review
  verify failure isolation. Upstream client compatibility and deployment
  configuration remain unverified. WP10's local durable integration check now passes, but external
  provider snapshot attestation is still open. See
  `logs/agents/architect/20261219_wp00_interface_freeze_audit/report.md`,
  `logs/agents/data_scientist_engineer/20261219_wp06_labels_cpu_slice_audit/report.md`,
  `logs/agents/data_scientist_engineer/20261219_wp06_contract_recheck/report.md`,
  `logs/agents/ml_engineer/20261219_wp17_cpu_slice_audit/report.md`, and
  `logs/agents/ml_engineer/20261219_wp17_optional_projection_hook/report.md`,
  `logs/agents/independent_reviewer/20261219_wp17_projection_hook_review/report.md`,
  `logs/agents/independent_reviewer/20261219_wp10_cpu_slice_audit/report.md`,
  `logs/agents/independent_reviewer/20261219_phase1_cpu_readiness_sweep/report.md`.
- WP10 disposable-PostgreSQL integration passed **5 tests in 1.41s** using a
  private task-local PostgreSQL 16 instance in allocation `22395722`
  (`logs/agents/architect/20261219_quant_plan_phase1/wp10_postgres_scratch_22395722.log`).
  The test-only `psycopg[binary]==3.3.9` wheel came from the offline cache; no
  project dependency files changed. The test setup now commits its direct
  `_can_replace` probes before reusing the connection for OMS transactions.
- After the WP17 API signature change, the final docs gate passed: **49**
  documentation tests, **46** notebooks, current generated API and page
  inventories, and strict Sphinx HTML build (`logs/agents/architect/20261219_quant_plan_phase1/docs_gate_after_wp17_verified_22395722.log`).
  The first post-change run identified stale generated API pages and the page
  inventory; both were regenerated before this passing run.
- Phase 1 remains **INCOMPLETE**. No provider API, licensed market data, broker
  connection, or GPU Phase 2 work was used in this update. The disposable
  PostgreSQL instance was stopped after the passing run; its task-local data
  and logs remain in the worktree. Scheduler check after the run showed CPU
  allocation `22395722` still **RUNNING** on `csl2` with its five-day limit;
  no new allocation was requested.

## Integrated CPU gate and review update — 2026-12-20

- The consolidated affected-package CPU batch passed **527 tests** on the
  existing allocation `22395722`
  (`logs/agents/architect/20261220_quant_plan_phase1/integrated_cpu_final_22395722.log`).
  It includes the WP02 no-replace publication races, WP03 calendar-boundary
  evidence, WP05 feature identity, and WP14 matched-slippage denominator tests.
- Full-tree Ruff format/lint and Mypy passed
  (`logs/agents/architect/20261220_quant_plan_phase1/quality_gate_post_mypy_fixes_22395722.log`).
  The strict documentation gate passed on allocation `22395722`:
  **49 selector tests**, **46 notebook checks**, a current **461-page** inventory
  with no orphans, **638** valid documentation links, **915/915** public API
  callables documented, **212** current usage pages, and a successful Sphinx
  build (`logs/agents/architect/20261220_quant_plan_phase1/docs_gate_verified_final_22395722.log`).
- WP02 publication now uses a shared Linux `renameat2(RENAME_NOREPLACE)` helper
  and validates a raced-in dataset before treating it as an idempotent publish.
  It fails closed where the primitive is unavailable. Provider sequence,
  restart/reconciliation, entitlement, and fetch-cost evidence remain open.
- WP03 volume-crossover evidence now requires its claimed close to match the
  venue-session close resolved from the selected calendar revision at the
  requested as-of time. The synthetic boundary suite passed in the 527-test
  batch. Effective-dated production CME inputs and a production resolver caller
  remain unverified.
- WP14 `matched_sample_count` now includes only comparisons with a defined
  adverse-slippage delta; conflicts and unpaired residuals do not inflate that
  denominator. Its updated tests passed in the 527-test batch. Instrument and
  account-currency binding, provider event ordering, replay/mode isolation,
  and capture evidence remain incomplete.
- Independent WP04 review found that live risk admission checks
  `FuturesAccountPolicy`, but simulation/training still use the legacy float
  commission and price-based percentage-margin contract. The exact-cent,
  per-contract policy cannot be safely mapped without changing the broker
  margin contract and passing policy/time provenance into environment
  construction. No fees or margin values were invented; WP04 remains partial.
- Phase 1 remains **INCOMPLETE**. The WP15 readiness review also records open
  migration restore, native ABI, provider/account-policy, WP06/WP07, and
  evidence/replay gates. GPU Phase 2 was not started; no new allocation,
  provider request, commit, or push was made.


## Continuation — CPU interface contract freeze

The current normative interface semantics are recorded in `docs/operations/AGENT_IMPLEMENTATION_PLAN.md`, section “CPU Phase 1 interface freeze.” This supersedes prior wording that the proposed semantic contracts themselves remained unfrozen. It freezes source/channel/sequence uncertainty handling, as-of calendar/roll feature identity, broker snapshot completeness/finality and durable-state semantics, exact-cent futures policy parity, shadow/replay scope provenance, and registry-to-projection/promotion authority. Implementation and conformance remain partial as listed in the plan; this is not a Phase 1 pass and does not establish licensed data, provider, account, deployment, PostgreSQL restore, deterministic replay, or scientific evidence.
