# Public Python API inventory

This file is generated from production ``__all__`` declarations and the source definitions
they re-export. Do not edit it by hand. Regenerate it with ``python -m
tools.documentation.public_api --write``.

Package initializers define stable public boundaries. Names exported from individual
modules are recorded as cross-package internal contracts in the companion JSON file.
Compatibility names and experimental exports remain labeled explicitly.

| Classification | Exported names |
|---|---:|
| stable | 922 |
| experimental | 0 |
| compatibility-only | 12 |
| cross-package internal | 1042 |
| private implementation | 1815 |

## Public package exports

### `artifacts`

| Exported name | Kind | Source | Status |
|---|---|---|---|
| `ArtifactId` | class | [artifacts.identity](../../artifacts/identity.py#L11) | stable |
| `ArtifactLayout` | class | [artifacts.layout](../../artifacts/layout.py#L30) | stable |
| `ArtifactManifest` | class | [artifacts.manifest](../../artifacts/manifest.py#L14) | stable |
| `BaselineValidation` | class | [artifacts.promotion](../../artifacts/promotion.py#L66) | stable |
| `BlobStore` | class | [artifacts.blobs](../../artifacts/blobs.py#L64) | stable |
| `ExperimentRunArtifactLayout` | class | [artifacts.layout](../../artifacts/layout.py#L147) | stable |
| `InventoryEntry` | class | [artifacts.inventory](../../artifacts/inventory.py#L30) | stable |
| `RetentionClass` | class | [artifacts.retention](../../artifacts/retention.py#L6) | stable |
| `RetentionInventory` | class | [artifacts.inventory](../../artifacts/inventory.py#L76) | stable |
| `artifact_id` | function | [artifacts.identity](../../artifacts/identity.py#L31) | stable |
| `file_sha256` | function | [artifacts.identity](../../artifacts/identity.py#L65) | stable |
| `inventory_tree` | function | [artifacts.inventory](../../artifacts/inventory.py#L212) | stable |
| `mirror_verified_tree` | function | [artifacts.mirror](../../artifacts/mirror.py#L22) | stable |
| `promote_to_baseline` | function | [artifacts.promotion](../../artifacts/promotion.py#L164) | stable |
| `write_config_snapshot` | function | [artifacts.config_snapshot](../../artifacts/config_snapshot.py#L13) | stable |
| `write_json_atomic` | function | [artifacts.atomic](../../artifacts/atomic.py#L116) | stable |
| `write_text_atomic` | function | [artifacts.atomic](../../artifacts/atomic.py#L82) | stable |
| `BlobStore.path_for` | method | [artifacts.blobs](../../artifacts/blobs.py#L87) | stable |
| `BlobStore.put_bytes` | method | [artifacts.blobs](../../artifacts/blobs.py#L99) | stable |
| `BlobStore.put_file` | method | [artifacts.blobs](../../artifacts/blobs.py#L121) | stable |
| `BlobStore.read_bytes` | method | [artifacts.blobs](../../artifacts/blobs.py#L171) | stable |
| `BlobStore.root` | method | [artifacts.blobs](../../artifacts/blobs.py#L79) | stable |
| `BlobStore.verified_path` | method | [artifacts.blobs](../../artifacts/blobs.py#L153) | stable |
| `InventoryEntry.is_problem` | method | [artifacts.inventory](../../artifacts/inventory.py#L62) | stable |
| `RetentionInventory.problems` | method | [artifacts.inventory](../../artifacts/inventory.py#L87) | stable |
| `RetentionInventory.to_dict` | method | [artifacts.inventory](../../artifacts/inventory.py#L95) | stable |
| `ArtifactLayout.evaluation` | method | [artifacts.layout](../../artifacts/layout.py#L115) | stable |
| `ArtifactLayout.experiment_run` | method | [artifacts.layout](../../artifacts/layout.py#L83) | stable |
| `ArtifactLayout.experiment_runs` | method | [artifacts.layout](../../artifacts/layout.py#L75) | stable |
| `ArtifactLayout.gpu_experiment_run` | method | [artifacts.layout](../../artifacts/layout.py#L99) | stable |
| `ArtifactLayout.reports` | method | [artifacts.layout](../../artifacts/layout.py#L137) | stable |
| `ArtifactLayout.research` | method | [artifacts.layout](../../artifacts/layout.py#L129) | stable |
| `ArtifactLayout.run` | method | [artifacts.layout](../../artifacts/layout.py#L43) | stable |
| `ArtifactLayout.runs` | method | [artifacts.layout](../../artifacts/layout.py#L35) | stable |
| `ArtifactLayout.timestamped_run` | method | [artifacts.layout](../../artifacts/layout.py#L57) | stable |
| `ExperimentRunArtifactLayout.attempt` | method | [artifacts.layout](../../artifacts/layout.py#L301) | stable |
| `ExperimentRunArtifactLayout.bootstrap_checkpoint` | method | [artifacts.layout](../../artifacts/layout.py#L348) | stable |
| `ExperimentRunArtifactLayout.completion_marker` | method | [artifacts.layout](../../artifacts/layout.py#L333) | stable |
| `ExperimentRunArtifactLayout.controller_lock` | method | [artifacts.layout](../../artifacts/layout.py#L162) | stable |
| `ExperimentRunArtifactLayout.ensure_controller_directories` | method | [artifacts.layout](../../artifacts/layout.py#L404) | stable |
| `ExperimentRunArtifactLayout.failure_logs` | method | [artifacts.layout](../../artifacts/layout.py#L189) | stable |
| `ExperimentRunArtifactLayout.log` | method | [artifacts.layout](../../artifacts/layout.py#L270) | stable |
| `ExperimentRunArtifactLayout.logs` | method | [artifacts.layout](../../artifacts/layout.py#L171) | stable |
| `ExperimentRunArtifactLayout.manifest` | method | [artifacts.layout](../../artifacts/layout.py#L153) | stable |
| `ExperimentRunArtifactLayout.markers` | method | [artifacts.layout](../../artifacts/layout.py#L207) | stable |
| `ExperimentRunArtifactLayout.queue` | method | [artifacts.layout](../../artifacts/layout.py#L234) | stable |
| `ExperimentRunArtifactLayout.recovery_checkpoint` | method | [artifacts.layout](../../artifacts/layout.py#L385) | stable |
| `ExperimentRunArtifactLayout.report` | method | [artifacts.layout](../../artifacts/layout.py#L242) | stable |
| `ExperimentRunArtifactLayout.reports` | method | [artifacts.layout](../../artifacts/layout.py#L216) | stable |
| `ExperimentRunArtifactLayout.resolve_recorded_path` | method | [artifacts.layout](../../artifacts/layout.py#L363) | stable |
| `ExperimentRunArtifactLayout.root_file` | method | [artifacts.layout](../../artifacts/layout.py#L256) | stable |
| `ExperimentRunArtifactLayout.run_attempts` | method | [artifacts.layout](../../artifacts/layout.py#L318) | stable |
| `ExperimentRunArtifactLayout.runs` | method | [artifacts.layout](../../artifacts/layout.py#L198) | stable |
| `ExperimentRunArtifactLayout.source_snapshot` | method | [artifacts.layout](../../artifacts/layout.py#L225) | stable |
| `ExperimentRunArtifactLayout.worker_log` | method | [artifacts.layout](../../artifacts/layout.py#L284) | stable |
| `ExperimentRunArtifactLayout.worker_logs` | method | [artifacts.layout](../../artifacts/layout.py#L180) | stable |
| `ArtifactManifest.read` | method | [artifacts.manifest](../../artifacts/manifest.py#L65) | stable |
| `ArtifactManifest.to_dict` | method | [artifacts.manifest](../../artifacts/manifest.py#L54) | stable |
| `BaselineValidation.to_dict` | method | [artifacts.promotion](../../artifacts/promotion.py#L86) | stable |

### `compute`

| Exported name | Kind | Source | Status |
|---|---|---|---|
| `configure_accelerator_for_training` | function | [compute.environment.precision](../../compute/environment/precision.py#L99) | stable |
| `configure_cuda_for_training` | function | [compute.environment.precision](../../compute/environment/precision.py#L135) | stable |
| `discover_device_capabilities` | function | [compute.environment.capabilities](../../compute/environment/capabilities.py#L12) | stable |
| `get_autocast_context` | function | [compute.environment.precision](../../compute/environment/precision.py#L74) | stable |
| `get_autocast_dtype` | function | [compute.environment.precision](../../compute/environment/precision.py#L34) | stable |
| `get_device` | function | [compute.environment.device](../../compute/environment/device.py#L30) | stable |
| `scale_training_cfg` | function | [compute.environment.device](../../compute/environment/device.py#L177) | stable |

### `configuration`

| Exported name | Kind | Source | Status |
|---|---|---|---|
| `CURRENT_CONFIG_SCHEMA_VERSION` | value | [configuration.schema](../../configuration/schema.py#L6) | stable |
| `ConfigSchemaError` | class | [configuration.schema](../../configuration/schema.py#L52) | stable |
| `RepositoryPaths` | class | [configuration.paths](../../configuration/paths.py#L8) | stable |
| `apply_overrides` | function | [configuration.configuration_loader](../../configuration/configuration_loader.py#L134) | stable |
| `config_sha256` | function | [configuration.hashing](../../configuration/hashing.py#L23) | stable |
| `load_config` | function | [configuration.configuration_loader](../../configuration/configuration_loader.py#L30) | stable |
| `load_config_overlay` | function | [configuration.configuration_loader](../../configuration/configuration_loader.py#L51) | stable |
| `merge_config_overlay` | function | [configuration.configuration_loader](../../configuration/configuration_loader.py#L104) | stable |
| `RepositoryPaths.from_root` | method | [configuration.paths](../../configuration/paths.py#L30) | stable |

### `decisioning`

| Exported name | Kind | Source | Status |
|---|---|---|---|
| `ActionSchema` | class | [decisioning.actions](../../decisioning/actions.py#L119) | stable |
| `ActionSchemaRef` | class | [decisioning.contracts](../../decisioning/contracts.py#L15) | stable |
| `BASE_ACCOUNT_DIM` | value | [decisioning.observation_state](../../decisioning/observation_state.py#L8) | stable |
| `CANDIDATE_GEOMETRY_ENTRY_TYPES` | value | [decisioning.trade_setup](../../decisioning/trade_setup.py#L20) | stable |
| `CANDIDATE_GEOMETRY_FEATURE_NAMES` | value | [decisioning.trade_setup](../../decisioning/trade_setup.py#L21) | stable |
| `CANDIDATE_GEOMETRY_FEATURE_VERSION` | value | [decisioning.trade_setup](../../decisioning/trade_setup.py#L19) | stable |
| `CANDIDATE_GEOMETRY_OBSERVATION_VERSION` | value | [decisioning.trade_setup](../../decisioning/trade_setup.py#L18) | stable |
| `ContinuousAction` | class | [decisioning.contracts](../../decisioning/contracts.py#L58) | stable |
| `Decision` | class | [decisioning.contracts](../../decisioning/contracts.py#L83) | stable |
| `DecisionArtifactRef` | class | [decisioning.contracts](../../decisioning/contracts.py#L115) | stable |
| `DecisionInput` | class | [decisioning.contracts](../../decisioning/contracts.py#L32) | stable |
| `DecisionProvider` | class | [decisioning.contracts](../../decisioning/contracts.py#L129) | stable |
| `DiscreteAction` | class | [decisioning.contracts](../../decisioning/contracts.py#L45) | stable |
| `DiscreteActionSchema` | class | [decisioning.actions](../../decisioning/actions.py#L23) | stable |
| `ENTRY_STATES` | value | [decisioning.observation_state](../../decisioning/observation_state.py#L9) | stable |
| `ENTRY_STATE_DIM` | value | [decisioning.observation_state](../../decisioning/observation_state.py#L10) | stable |
| `NO_TRADE_ID` | value | [decisioning.trade_setup](../../decisioning/trade_setup.py#L50) | stable |
| `OBSERVATION_SCHEMA_REPEATED_PAYOUT` | value | [decisioning.observations](../../decisioning/observations.py#L132) | stable |
| `ObservationSchema` | class | [decisioning.observations](../../decisioning/observations.py#L177) | stable |
| `PredictorMetadata` | class | [decisioning.contracts](../../decisioning/contracts.py#L96) | stable |
| `StructuredAction` | class | [decisioning.contracts](../../decisioning/contracts.py#L69) | stable |
| `TRADE_SETUP_ACTION_VERSION` | value | [decisioning.trade_setup](../../decisioning/trade_setup.py#L16) | stable |
| `TRADE_SETUP_CANDIDATES` | value | [decisioning.trade_setup](../../decisioning/trade_setup.py#L565) | stable |
| `TRADE_SETUP_CATEGORY_COUNT` | value | [decisioning.trade_setup](../../decisioning/trade_setup.py#L566) | stable |
| `TRADE_SETUP_DIRECTIONS` | value | [decisioning.trade_setup](../../decisioning/trade_setup.py#L49) | stable |
| `TRADE_SETUP_EXECUTION_ACTION_VERSION` | value | [decisioning.trade_setup](../../decisioning/trade_setup.py#L17) | stable |
| `TRADE_SETUP_IDEAS` | value | [decisioning.trade_setup](../../decisioning/trade_setup.py#L40) | stable |
| `TRADE_SETUP_OBSERVATION_VERSION` | value | [decisioning.trade_setup](../../decisioning/trade_setup.py#L15) | stable |
| `TRADE_SETUP_SCHEMA_VERSION` | value | [decisioning.trade_setup](../../decisioning/trade_setup.py#L14) | stable |
| `TRADE_SETUP_TIMEFRAMES` | value | [decisioning.trade_setup](../../decisioning/trade_setup.py#L48) | stable |
| `TradeSetupActionSchema` | class | [decisioning.trade_setup](../../decisioning/trade_setup.py#L242) | stable |
| `TradeSetupCandidate` | class | [decisioning.trade_setup](../../decisioning/trade_setup.py#L170) | stable |
| `TradeSetupExecutionChoice` | class | [decisioning.trade_setup](../../decisioning/trade_setup.py#L196) | stable |
| `TradeSetupGeometryChoice` | class | [decisioning.trade_setup](../../decisioning/trade_setup.py#L211) | stable |
| `build_action_schema` | function | [decisioning.actions](../../decisioning/actions.py#L213) | stable |
| `build_action_schema_from_config` | function | [decisioning.actions](../../decisioning/actions.py#L260) | stable |
| `build_direction_action_schema` | function | [decisioning.actions](../../decisioning/actions.py#L106) | stable |
| `build_discrete_trading_action_schema` | function | [decisioning.actions](../../decisioning/actions.py#L74) | stable |
| `build_observation_schema` | function | [decisioning.observations](../../decisioning/observations.py#L214) | stable |
| `build_trade_setup_action_schema` | function | [decisioning.trade_setup](../../decisioning/trade_setup.py#L343) | stable |
| `candidate_geometry_observation_schema` | function | [decisioning.trade_setup](../../decisioning/trade_setup.py#L115) | stable |
| `candidate_geometry_slot` | function | [decisioning.trade_setup](../../decisioning/trade_setup.py#L53) | stable |
| `candidate_geometry_slot_count` | function | [decisioning.trade_setup](../../decisioning/trade_setup.py#L84) | stable |
| `candidate_geometry_slot_semantics` | function | [decisioning.trade_setup](../../decisioning/trade_setup.py#L94) | stable |
| `decode_trade_setup_execution_choice` | function | [decisioning.trade_setup](../../decisioning/trade_setup.py#L395) | stable |
| `decode_trade_setup_geometry_choice` | function | [decisioning.trade_setup](../../decisioning/trade_setup.py#L451) | stable |
| `entry_state_one_hot` | function | [decisioning.observation_state](../../decisioning/observation_state.py#L13) | stable |
| `normalized_account_vector` | function | [decisioning.observations](../../decisioning/observations.py#L62) | stable |
| `pad_observation_window` | function | [decisioning.observations](../../decisioning/observations.py#L18) | stable |
| `requires_normalized_account_observation` | function | [decisioning.observations](../../decisioning/observations.py#L267) | stable |
| `to_policy_action` | function | [decisioning.contracts](../../decisioning/contracts.py#L154) | stable |
| `trade_setup_candidate` | function | [decisioning.trade_setup](../../decisioning/trade_setup.py#L572) | stable |
| `trade_setup_candidate_id` | function | [decisioning.trade_setup](../../decisioning/trade_setup.py#L592) | stable |
| `trade_setup_center` | function | [decisioning.trade_setup](../../decisioning/trade_setup.py#L614) | stable |
| `trade_setup_id_from_box` | function | [decisioning.trade_setup](../../decisioning/trade_setup.py#L631) | stable |
| `trade_setup_observation_schema` | function | [decisioning.trade_setup](../../decisioning/trade_setup.py#L653) | stable |
| `validate_candidate_geometry_observation_schema` | function | [decisioning.trade_setup](../../decisioning/trade_setup.py#L703) | stable |
| `validate_trade_setup_observation_schema` | function | [decisioning.trade_setup](../../decisioning/trade_setup.py#L685) | stable |
| `ActionSchema.indices` | method | [decisioning.actions](../../decisioning/actions.py#L150) | stable |
| `ActionSchema.key` | method | [decisioning.actions](../../decisioning/actions.py#L163) | stable |
| `ActionSchema.to_dict` | method | [decisioning.actions](../../decisioning/actions.py#L193) | stable |
| `ActionSchema.width` | method | [decisioning.actions](../../decisioning/actions.py#L141) | stable |
| `DiscreteActionSchema.key` | method | [decisioning.actions](../../decisioning/actions.py#L44) | stable |
| `DiscreteActionSchema.to_dict` | method | [decisioning.actions](../../decisioning/actions.py#L52) | stable |
| `DiscreteActionSchema.width` | method | [decisioning.actions](../../decisioning/actions.py#L35) | stable |
| `DecisionProvider.metadata` | method | [decisioning.contracts](../../decisioning/contracts.py#L133) | stable |
| `DecisionProvider.predict` | method | [decisioning.contracts](../../decisioning/contracts.py#L141) | stable |
| `ObservationSchema.to_dict` | method | [decisioning.observations](../../decisioning/observations.py#L199) | stable |
| `ObservationSchema.width` | method | [decisioning.observations](../../decisioning/observations.py#L191) | stable |
| `TradeSetupActionSchema.indices` | method | [decisioning.trade_setup](../../decisioning/trade_setup.py#L273) | stable |
| `TradeSetupActionSchema.key` | method | [decisioning.trade_setup](../../decisioning/trade_setup.py#L286) | stable |
| `TradeSetupActionSchema.to_dict` | method | [decisioning.trade_setup](../../decisioning/trade_setup.py#L294) | stable |
| `TradeSetupActionSchema.width` | method | [decisioning.trade_setup](../../decisioning/trade_setup.py#L264) | stable |
| `TradeSetupCandidate.is_no_trade` | method | [decisioning.trade_setup](../../decisioning/trade_setup.py#L186) | stable |

### `evaluation`

| Exported name | Kind | Source | Status |
|---|---|---|---|
| `AlwaysNoTradePolicy` | class | [evaluation.rollout.random_eligible_setup](../../evaluation/rollout/random_eligible_setup.py#L215) | stable |
| `AlwaysNoTradeRolloutModel` | class | [evaluation.rollout.random_eligible_setup](../../evaluation/rollout/random_eligible_setup.py#L260) | stable |
| `CI` | class | [evaluation.metrics.bootstrap](../../evaluation/metrics/bootstrap.py#L62) | stable |
| `CalibrationReport` | class | [evaluation.metrics.calibration](../../evaluation/metrics/calibration.py#L22) | stable |
| `CandidateBinaryLabel` | class | [evaluation.candidate_outcomes](../../evaluation/candidate_outcomes.py#L246) | stable |
| `CandidateConditionalOutcome` | class | [evaluation.candidate_outcomes](../../evaluation/candidate_outcomes.py#L119) | stable |
| `CandidateLabelSplit` | class | [evaluation.candidate_outcomes](../../evaluation/candidate_outcomes.py#L277) | stable |
| `DEFAULT_PERIODS_PER_YEAR` | value | [evaluation.metrics.performance](../../evaluation/metrics/performance.py#L19) | stable |
| `DistributionMetrics` | class | [evaluation.metrics.distributions](../../evaluation/metrics/distributions.py#L31) | stable |
| `LEGACY_M1_PERIODS_PER_YEAR` | value | [evaluation.metrics.performance](../../evaluation/metrics/performance.py#L881) | compatibility-only |
| `PerformanceMetrics` | class | [evaluation.metrics.performance](../../evaluation/metrics/performance.py#L61) | stable |
| `RandomEligibleSetupPolicy` | class | [evaluation.rollout.random_eligible_setup](../../evaluation/rollout/random_eligible_setup.py#L17) | stable |
| `RandomEligibleSetupRolloutModel` | class | [evaluation.rollout.random_eligible_setup](../../evaluation/rollout/random_eligible_setup.py#L150) | stable |
| `WFSplit` | class | [market_data.splits.walkforward](../../market_data/splits/walkforward.py#L22) | stable |
| `account_path_metric_inputs` | function | [evaluation.metrics.performance](../../evaluation/metrics/performance.py#L913) | stable |
| `aggregate_seeds` | function | [evaluation.reporting.run_summary](../../evaluation/reporting/run_summary.py#L59) | stable |
| `bootstrap_ci` | function | [evaluation.metrics.bootstrap](../../evaluation/metrics/bootstrap.py#L79) | stable |
| `build_comparison_table` | function | [evaluation.reporting.run_summary](../../evaluation/reporting/run_summary.py#L395) | stable |
| `build_run_report` | function | [evaluation.reporting.run_summary](../../evaluation/reporting/run_summary.py#L460) | stable |
| `build_summary_table` | function | [evaluation.reporting.run_summary](../../evaluation/reporting/run_summary.py#L374) | stable |
| `calculate_metrics` | function | [evaluation.metrics.performance](../../evaluation/metrics/performance.py#L942) | stable |
| `calibration_report` | function | [evaluation.metrics.calibration](../../evaluation/metrics/calibration.py#L48) | stable |
| `candidate_interval_uniqueness_weights` | function | [evaluation.candidate_outcomes](../../evaluation/candidate_outcomes.py#L404) | stable |
| `candidate_supervised_label` | function | [evaluation.candidate_outcomes](../../evaluation/candidate_outcomes.py#L288) | stable |
| `compute_distribution_metrics` | function | [evaluation.metrics.distributions](../../evaluation/metrics/distributions.py#L56) | stable |
| `compute_metrics` | function | [evaluation.metrics.performance](../../evaluation/metrics/performance.py#L642) | stable |
| `conditional_pnl_distributions` | function | [evaluation.metrics.temporal](../../evaluation/metrics/temporal.py#L157) | stable |
| `conditional_pnl_groups` | function | [evaluation.metrics.temporal](../../evaluation/metrics/temporal.py#L136) | stable |
| `evaluate_provider` | function | [evaluation.rollout.trained_policy_rollout](../../evaluation/rollout/trained_policy_rollout.py#L955) | stable |
| `evaluation_input_end` | function | [evaluation.period_role](../../evaluation/period_role.py#L104) | stable |
| `evaluation_period_role` | function | [evaluation.period_role](../../evaluation/period_role.py#L26) | stable |
| `evaluation_period_start` | function | [evaluation.period_role](../../evaluation/period_role.py#L47) | stable |
| `evaluation_periods_per_year` | function | [evaluation.metrics.performance](../../evaluation/metrics/performance.py#L884) | stable |
| `holding_time_distribution` | function | [evaluation.metrics.temporal](../../evaluation/metrics/temporal.py#L63) | stable |
| `max_drawdown` | function | [evaluation.metrics.performance](../../evaluation/metrics/performance.py#L470) | stable |
| `partition_candidate_labels` | function | [evaluation.candidate_outcomes](../../evaluation/candidate_outcomes.py#L327) | stable |
| `plot_reliability_diagram` | function | [evaluation.metrics.calibration](../../evaluation/metrics/calibration.py#L105) | stable |
| `print_report` | function | [evaluation.reporting.run_summary](../../evaluation/reporting/run_summary.py#L91) | stable |
| `purged_walk_forward` | function | [market_data.splits.walkforward](../../market_data/splits/walkforward.py#L36) | stable |
| `run_episode` | function | [evaluation.rollout.episode_rollout](../../evaluation/rollout/episode_rollout.py#L84) | stable |
| `save_metrics_json` | function | [evaluation.reporting.run_summary](../../evaluation/reporting/run_summary.py#L437) | stable |
| `sharpe_stat` | function | [evaluation.metrics.bootstrap](../../evaluation/metrics/bootstrap.py#L193) | stable |
| `sweep_delay_breakdown` | function | [evaluation.metrics.performance](../../evaluation/metrics/performance.py#L227) | stable |
| `sweep_delay_distribution` | function | [evaluation.metrics.temporal](../../evaluation/metrics/temporal.py#L88) | stable |
| `CandidateConditionalOutcome.to_record` | method | [evaluation.candidate_outcomes](../../evaluation/candidate_outcomes.py#L236) | stable |
| `BlobChunk` | class | [evaluation.ledger.blobs](../../evaluation/ledger/blobs.py#L37) | stable |
| `CompactionReport` | class | [evaluation.ledger.compaction](../../evaluation/ledger/compaction.py#L23) | stable |
| `ENGINE_VERSION` | value | [evaluation.ledger.record](../../evaluation/ledger/record.py#L20) | stable |
| `EpisodeLedger` | class | [evaluation.ledger.reader](../../evaluation/ledger/reader.py#L54) | stable |
| `EpisodeLedgerError` | class | [evaluation.ledger.schema](../../evaluation/ledger/schema.py#L76) | stable |
| `EpisodeLedgerSpec` | class | [evaluation.ledger.schema](../../evaluation/ledger/schema.py#L81) | stable |
| `EpisodeMetrics` | class | [evaluation.ledger.record](../../evaluation/ledger/record.py#L24) | stable |
| `EvaluationRecord` | class | [evaluation.ledger.record](../../evaluation/ledger/record.py#L97) | stable |
| `LEDGER_SCHEMA_VERSION` | value | [evaluation.ledger.schema](../../evaluation/ledger/schema.py#L28) | stable |
| `LedgerBlobIndex` | class | [evaluation.ledger.blobs](../../evaluation/ledger/blobs.py#L54) | stable |
| `LedgerChunk` | class | [evaluation.ledger.reader](../../evaluation/ledger/reader.py#L39) | stable |
| `LedgerReconciliation` | class | [evaluation.ledger.reconciliation](../../evaluation/ledger/reconciliation.py#L40) | stable |
| `MAX_EVALUATION_WORKERS` | value | [evaluation.ledger.batch](../../evaluation/ledger/batch.py#L26) | stable |
| `OutcomeStatus` | value | [evaluation.ledger.record](../../evaluation/ledger/record.py#L17) | stable |
| `RECORD_SCHEMA_VERSION` | value | [evaluation.ledger.record](../../evaluation/ledger/record.py#L19) | stable |
| `TRADES_COMPLETION_MARKER_KEY` | value | [evaluation.ledger.schema](../../evaluation/ledger/schema.py#L41) | stable |
| `compact_episode_ledger` | function | [evaluation.ledger.compaction](../../evaluation/ledger/compaction.py#L41) | stable |
| `convert_legacy_run_artifacts` | function | [evaluation.ledger.legacy](../../evaluation/ledger/legacy.py#L42) | compatibility-only |
| `evaluate_episode_ledger` | function | [evaluation.ledger.engine](../../evaluation/ledger/engine.py#L48) | stable |
| `evaluate_episode_ledgers` | function | [evaluation.ledger.batch](../../evaluation/ledger/batch.py#L29) | stable |
| `ledger_logical_fingerprint` | function | [evaluation.ledger.fingerprint](../../evaluation/ledger/fingerprint.py#L29) | stable |
| `open_episode_ledger` | function | [evaluation.ledger.reader](../../evaluation/ledger/reader.py#L144) | stable |
| `read_ledger_blob_index` | function | [evaluation.ledger.blobs](../../evaluation/ledger/blobs.py#L119) | stable |
| `reconcile_ledger_with_account_trace` | function | [evaluation.ledger.reconciliation](../../evaluation/ledger/reconciliation.py#L60) | stable |
| `restore_ledger_from_blobs` | function | [evaluation.ledger.blobs](../../evaluation/ledger/blobs.py#L148) | stable |
| `store_ledger_blobs` | function | [evaluation.ledger.blobs](../../evaluation/ledger/blobs.py#L87) | stable |
| `write_episode_ledger` | function | [evaluation.ledger.writer](../../evaluation/ledger/writer.py#L37) | stable |
| `LedgerBlobIndex.to_payload` | method | [evaluation.ledger.blobs](../../evaluation/ledger/blobs.py#L69) | stable |
| `EpisodeLedger.iter_batches` | method | [evaluation.ledger.reader](../../evaluation/ledger/reader.py#L76) | stable |
| `EpisodeLedger.resolve_chunk` | method | [evaluation.ledger.reader](../../evaluation/ledger/reader.py#L123) | stable |
| `EvaluationRecord.to_dict` | method | [evaluation.ledger.record](../../evaluation/ledger/record.py#L137) | stable |
| `DEFAULT_PERIODS_PER_YEAR` | value | [evaluation.metrics.performance](../../evaluation/metrics/performance.py#L19) | stable |
| `LEGACY_M1_PERIODS_PER_YEAR` | value | [evaluation.metrics.performance](../../evaluation/metrics/performance.py#L881) | compatibility-only |
| `LIMIT_EXECUTION_SENSITIVITY_SCHEMA` | value | [evaluation.metrics.limit_execution_sensitivity](../../evaluation/metrics/limit_execution_sensitivity.py#L11) | stable |
| `PBOResult` | class | [evaluation.metrics.pbo](../../evaluation/metrics/pbo.py#L28) | stable |
| `PerformanceMetrics` | class | [evaluation.metrics.performance](../../evaluation/metrics/performance.py#L61) | stable |
| `account_path_metric_inputs` | function | [evaluation.metrics.performance](../../evaluation/metrics/performance.py#L913) | stable |
| `build_statistical_gate` | function | [evaluation.metrics.pbo](../../evaluation/metrics/pbo.py#L121) | stable |
| `calculate_metrics` | function | [evaluation.metrics.performance](../../evaluation/metrics/performance.py#L942) | stable |
| `compare_limit_execution_sensitivity` | function | [evaluation.metrics.limit_execution_sensitivity](../../evaluation/metrics/limit_execution_sensitivity.py#L303) | stable |
| `compute_metrics` | function | [evaluation.metrics.performance](../../evaluation/metrics/performance.py#L642) | stable |
| `evaluation_periods_per_year` | function | [evaluation.metrics.performance](../../evaluation/metrics/performance.py#L884) | stable |
| `max_drawdown` | function | [evaluation.metrics.performance](../../evaluation/metrics/performance.py#L470) | stable |
| `probability_of_backtest_overfitting` | function | [evaluation.metrics.pbo](../../evaluation/metrics/pbo.py#L53) | stable |
| `sweep_delay_breakdown` | function | [evaluation.metrics.performance](../../evaluation/metrics/performance.py#L227) | stable |
| `CI.as_tuple` | method | [evaluation.metrics.bootstrap](../../evaluation/metrics/bootstrap.py#L70) | stable |
| `CalibrationReport.summary` | method | [evaluation.metrics.calibration](../../evaluation/metrics/calibration.py#L36) | stable |
| `plot_drawdown` | function | [evaluation.plotting.performance.equity](../../evaluation/plotting/performance/equity.py#L248) | stable |
| `plot_equity_curve` | function | [evaluation.plotting.performance.equity](../../evaluation/plotting/performance/equity.py#L43) | stable |
| `plot_per_trade_orders` | external | [None](../../evaluation/plotting/__init__.py) | stable |
| `plot_per_trade_orders_html (alias for plot_per_trade_orders)` | function | [evaluation.plotting.interactive.orders](../../evaluation/plotting/interactive/orders.py#L217) | stable |
| `plot_price_with_orders` | external | [None](../../evaluation/plotting/__init__.py) | stable |
| `plot_activity_24h` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `plot_annotated_ny_session` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `plot_coverage_calendar` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `plot_coverage_with_gaps` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `plot_curated_feature_hists` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `plot_event_rates` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `plot_feature_histograms` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `plot_fvg_signals` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `plot_ifvg_event_study` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `plot_ifvg_occupancy_monthly` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `plot_log_return_dist` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `plot_ny_return_tails` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `plot_pca_ifvg` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `plot_session_profile` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `plot_signal_counts` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `plot_signals_for_day` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `plot_split_overlay` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `plot_spread_regime` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `write_data_eda` | external | [None](../../evaluation/plotting/data/__init__.py) | stable |
| `plot_hold_time_pnl` | external | [None](../../evaluation/plotting/diagnostics/__init__.py) | stable |
| `plot_hold_time_pnl_html` | external | [None](../../evaluation/plotting/diagnostics/__init__.py) | stable |
| `plot_holding_time_hist` | external | [None](../../evaluation/plotting/diagnostics/__init__.py) | stable |
| `plot_mae_mfe` | external | [None](../../evaluation/plotting/diagnostics/__init__.py) | stable |
| `plot_mae_mfe_html` | external | [None](../../evaluation/plotting/diagnostics/__init__.py) | stable |
| `plot_pnl_box_by_regime` | external | [None](../../evaluation/plotting/diagnostics/__init__.py) | stable |
| `plot_pnl_histogram` | external | [None](../../evaluation/plotting/diagnostics/__init__.py) | stable |
| `plot_rolling_winrate` | external | [None](../../evaluation/plotting/diagnostics/__init__.py) | stable |
| `plot_rolling_winrate_html` | external | [None](../../evaluation/plotting/diagnostics/__init__.py) | stable |
| `plot_tod_heatmap` | external | [None](../../evaluation/plotting/diagnostics/__init__.py) | stable |
| `plot_tod_heatmap_html` | external | [None](../../evaluation/plotting/diagnostics/__init__.py) | stable |
| `render_decision_diversity_figures` | external | [None](../../evaluation/plotting/diagnostics/__init__.py) | stable |
| `write_distribution_artifacts` | external | [None](../../evaluation/plotting/diagnostics/__init__.py) | stable |
| `write_trade_diagnostics` | external | [None](../../evaluation/plotting/diagnostics/__init__.py) | stable |
| `plot_baseline_comparison` | external | [None](../../evaluation/plotting/interactive/__init__.py) | stable |
| `plot_daily_pnl` | external | [None](../../evaluation/plotting/interactive/__init__.py) | stable |
| `plot_drawdown` | external | [None](../../evaluation/plotting/interactive/__init__.py) | stable |
| `plot_equity_curve` | external | [None](../../evaluation/plotting/interactive/__init__.py) | stable |
| `plot_fvg_signals_interactive` | external | [None](../../evaluation/plotting/interactive/__init__.py) | stable |
| `plot_monthly_returns_heatmap` | external | [None](../../evaluation/plotting/interactive/__init__.py) | stable |
| `plot_per_trade_orders` | external | [None](../../evaluation/plotting/interactive/__init__.py) | stable |
| `plot_price_with_orders` | external | [None](../../evaluation/plotting/interactive/__init__.py) | stable |
| `plot_returns_dist` | external | [None](../../evaluation/plotting/interactive/__init__.py) | stable |
| `plot_trade_pnl_hist` | external | [None](../../evaluation/plotting/interactive/__init__.py) | stable |
| `plot_per_trade_orders` | external | [None](../../evaluation/plotting/orders/__init__.py) | stable |
| `plot_price_with_orders` | external | [None](../../evaluation/plotting/orders/__init__.py) | stable |
| `plot_baseline_comparison` | external | [None](../../evaluation/plotting/performance/__init__.py) | stable |
| `plot_daily_pnl` | external | [None](../../evaluation/plotting/performance/__init__.py) | stable |
| `plot_direction_summary` | external | [None](../../evaluation/plotting/performance/__init__.py) | stable |
| `plot_drawdown` | external | [None](../../evaluation/plotting/performance/__init__.py) | stable |
| `plot_equity_curve` | external | [None](../../evaluation/plotting/performance/__init__.py) | stable |
| `plot_monthly_returns_heatmap` | external | [None](../../evaluation/plotting/performance/__init__.py) | stable |
| `plot_returns_dist` | external | [None](../../evaluation/plotting/performance/__init__.py) | stable |
| `plot_trade_pnl_hist` | external | [None](../../evaluation/plotting/performance/__init__.py) | stable |
| `BREACH_COLOR` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `CLOSE_COLOR` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `EQUITY_COLOR` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `LONG_COLOR` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `PEAK_COLOR` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `SHORT_COLOR` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `STYLE` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `apply_mpl_date_axis` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `at_sample_extreme` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `break_overlay_gaps` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `chart_ylim` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `compute_chart_overlays` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `compute_chart_overlays_full` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `compute_ema50` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `compute_macd_sma` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `compute_mtf_ema_overlays` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `daily_drawdown_pct` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `daily_drawdown_usd` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `daily_loss_limit_series` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `daily_pnl` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `deviation_levels` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `drawdown_ylim` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `isolated_spike_mask` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `level_near_candles` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `max_drawdown_pct` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `ohlc_ok_mask` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `select_ema_overlays` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `session_start_equity` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `slice_overlays` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `tradable_mask` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `wick_time` | external | [None](../../evaluation/plotting/shared/__init__.py) | stable |
| `main` | function | [evaluation.reanalysis](../../evaluation/reanalysis/__init__.py#L1) | stable |
| `aggregate_seeds` | function | [evaluation.reporting.run_summary](../../evaluation/reporting/run_summary.py#L59) | stable |
| `build_comparison_table` | function | [evaluation.reporting.run_summary](../../evaluation/reporting/run_summary.py#L395) | stable |
| `build_evaluation_manifest` | function | [evaluation.reporting.evaluation_manifest](../../evaluation/reporting/evaluation_manifest.py#L14) | stable |
| `build_run_report` | function | [evaluation.reporting.run_summary](../../evaluation/reporting/run_summary.py#L460) | stable |
| `build_summary_table` | function | [evaluation.reporting.run_summary](../../evaluation/reporting/run_summary.py#L374) | stable |
| `print_report` | function | [evaluation.reporting.run_summary](../../evaluation/reporting/run_summary.py#L91) | stable |
| `save_metrics_json` | function | [evaluation.reporting.run_summary](../../evaluation/reporting/run_summary.py#L437) | stable |
| `save_run` | function | [evaluation.reporting.run_artifact_writer](../../evaluation/reporting/run_artifact_writer.py#L850) | stable |
| `write_evaluation_manifest` | function | [evaluation.reporting.evaluation_manifest](../../evaluation/reporting/evaluation_manifest.py#L75) | stable |
| `AlwaysNoTradePolicy` | class | [evaluation.rollout.random_eligible_setup](../../evaluation/rollout/random_eligible_setup.py#L215) | stable |
| `AlwaysNoTradeRolloutModel` | class | [evaluation.rollout.random_eligible_setup](../../evaluation/rollout/random_eligible_setup.py#L260) | stable |
| `RandomEligibleSetupPolicy` | class | [evaluation.rollout.random_eligible_setup](../../evaluation/rollout/random_eligible_setup.py#L17) | stable |
| `RandomEligibleSetupRolloutModel` | class | [evaluation.rollout.random_eligible_setup](../../evaluation/rollout/random_eligible_setup.py#L150) | stable |
| `StructurePrioritySetupPolicy` | class | [evaluation.rollout.structure_priority_setup](../../evaluation/rollout/structure_priority_setup.py#L21) | stable |
| `StructurePrioritySetupRolloutModel` | class | [evaluation.rollout.structure_priority_setup](../../evaluation/rollout/structure_priority_setup.py#L170) | stable |
| `TechnicalRuleSetupPolicy` | class | [evaluation.rollout.technical_rule_setup](../../evaluation/rollout/technical_rule_setup.py#L19) | stable |
| `TechnicalRuleSetupRolloutModel` | class | [evaluation.rollout.technical_rule_setup](../../evaluation/rollout/technical_rule_setup.py#L158) | stable |
| `discrete_actions_for_position_targets` | function | [evaluation.rollout.baseline_signal_actions](../../evaluation/rollout/baseline_signal_actions.py#L11) | stable |
| `evaluate_model` | function | [evaluation.rollout.trained_policy_rollout](../../evaluation/rollout/trained_policy_rollout.py#L74) | stable |
| `evaluate_provider` | function | [evaluation.rollout.trained_policy_rollout](../../evaluation/rollout/trained_policy_rollout.py#L955) | stable |
| `make_action_fn` | function | [evaluation.rollout.trained_policy_decisions](../../evaluation/rollout/trained_policy_decisions.py#L256) | stable |
| `run_episode` | function | [evaluation.rollout.episode_rollout](../../evaluation/rollout/episode_rollout.py#L84) | stable |
| `AlwaysNoTradePolicy.metadata` | method | [evaluation.rollout.random_eligible_setup](../../evaluation/rollout/random_eligible_setup.py#L240) | stable |
| `RandomEligibleSetupPolicy.metadata` | method | [evaluation.rollout.random_eligible_setup](../../evaluation/rollout/random_eligible_setup.py#L117) | stable |
| `RandomEligibleSetupRolloutModel.hybrid_action_coordinates` | method | [evaluation.rollout.random_eligible_setup](../../evaluation/rollout/random_eligible_setup.py#L176) | stable |
| `RandomEligibleSetupRolloutModel.policy` | method | [evaluation.rollout.random_eligible_setup](../../evaluation/rollout/random_eligible_setup.py#L167) | stable |
| `RandomEligibleSetupRolloutModel.policy_metadata` | method | [evaluation.rollout.random_eligible_setup](../../evaluation/rollout/random_eligible_setup.py#L185) | stable |
| `RandomEligibleSetupRolloutModel.predict` | method | [evaluation.rollout.random_eligible_setup](../../evaluation/rollout/random_eligible_setup.py#L193) | stable |
| `StructurePrioritySetupPolicy.metadata` | method | [evaluation.rollout.structure_priority_setup](../../evaluation/rollout/structure_priority_setup.py#L139) | stable |
| `StructurePrioritySetupRolloutModel.hybrid_action_coordinates` | method | [evaluation.rollout.structure_priority_setup](../../evaluation/rollout/structure_priority_setup.py#L191) | stable |
| `StructurePrioritySetupRolloutModel.policy` | method | [evaluation.rollout.structure_priority_setup](../../evaluation/rollout/structure_priority_setup.py#L182) | stable |
| `StructurePrioritySetupRolloutModel.policy_metadata` | method | [evaluation.rollout.structure_priority_setup](../../evaluation/rollout/structure_priority_setup.py#L200) | stable |
| `StructurePrioritySetupRolloutModel.predict` | method | [evaluation.rollout.structure_priority_setup](../../evaluation/rollout/structure_priority_setup.py#L208) | stable |
| `TechnicalRuleSetupPolicy.metadata` | method | [evaluation.rollout.technical_rule_setup](../../evaluation/rollout/technical_rule_setup.py#L120) | stable |
| `TechnicalRuleSetupRolloutModel.hybrid_action_coordinates` | method | [evaluation.rollout.technical_rule_setup](../../evaluation/rollout/technical_rule_setup.py#L179) | stable |
| `TechnicalRuleSetupRolloutModel.policy` | method | [evaluation.rollout.technical_rule_setup](../../evaluation/rollout/technical_rule_setup.py#L170) | stable |
| `TechnicalRuleSetupRolloutModel.policy_metadata` | method | [evaluation.rollout.technical_rule_setup](../../evaluation/rollout/technical_rule_setup.py#L188) | stable |
| `TechnicalRuleSetupRolloutModel.predict` | method | [evaluation.rollout.technical_rule_setup](../../evaluation/rollout/technical_rule_setup.py#L196) | stable |

### `experiments`

| Exported name | Kind | Source | Status |
|---|---|---|---|
| `BatchSpec` | class | [experiments.orchestration.weekly](../../experiments/orchestration/weekly.py#L21) | stable |
| `RunSpec` | class | [experiments.orchestration.weekly](../../experiments/orchestration/weekly.py#L36) | stable |
| `WeeklyOrchestrator` | class | [experiments.orchestration.weekly](../../experiments/orchestration/weekly.py#L167) | stable |
| `render_batch_report` | function | [experiments.orchestration.weekly](../../experiments/orchestration/weekly.py#L105) | stable |
| `render_weekly_report` | function | [experiments.orchestration.weekly](../../experiments/orchestration/weekly.py#L130) | stable |
| `WeeklyOrchestrator.run_week` | method | [experiments.orchestration.weekly](../../experiments/orchestration/weekly.py#L175) | stable |
| `RebuildReport` | class | [experiments.registry.projection](../../experiments/registry/projection.py#L55) | stable |
| `RegistryConflictError` | class | [experiments.registry.records](../../experiments/registry/records.py#L42) | stable |
| `RegistryIntegrityError` | class | [experiments.registry.records](../../experiments/registry/records.py#L38) | stable |
| `RegistryLayout` | class | [experiments.registry.records](../../experiments/registry/records.py#L47) | stable |
| `ensure_registry` | function | [experiments.registry.projection](../../experiments/registry/projection.py#L409) | stable |
| `open_registry` | function | [experiments.registry.projection](../../experiments/registry/projection.py#L425) | stable |
| `rebuild_registry` | function | [experiments.registry.projection](../../experiments/registry/projection.py#L306) | stable |
| `RegistryLayout.blobs` | method | [experiments.registry.records](../../experiments/registry/records.py#L66) | stable |
| `RegistryLayout.database` | method | [experiments.registry.records](../../experiments/registry/records.py#L75) | stable |
| `RegistryLayout.publications` | method | [experiments.registry.records](../../experiments/registry/records.py#L57) | stable |
| `run_experiment` | function | [experiments.runs](../../experiments/runs/__init__.py#L6) | stable |

### `features`

| Exported name | Kind | Source | Status |
|---|---|---|---|
| `FEATURE_CACHE_VERSION` | value | [features.pipeline.feature_cache_identity](../../features/pipeline/feature_cache_identity.py#L18) | stable |
| `InputKind` | value | [features.contracts](../../features/contracts.py#L9) | stable |
| `InputSchema` | class | [features.contracts](../../features/contracts.py#L13) | stable |
| `InputView` | class | [features.contracts](../../features/contracts.py#L46) | stable |
| `OBS_RAW_PRICE_COLUMNS` | value | [features.pipeline.schema](../../features/pipeline/schema.py#L134) | stable |
| `attach_reachable_r` | function | [features.context.reachability](../../features/context/reachability.py#L201) | stable |
| `build_features` | function | [features.pipeline.feature_matrix_builder](../../features/pipeline/feature_matrix_builder.py#L217) | stable |
| `build_fvg_zone_features` | function | [features.po3.fvg](../../features/po3/fvg.py#L28) | stable |
| `build_po3_phase_features` | function | [features.po3.entries](../../features/po3/entries.py#L11) | stable |
| `build_walkforward_fold_features` | function | [features.pipeline.walkforward_feature_fitting](../../features/pipeline/walkforward_feature_fitting.py#L32) | stable |
| `ensure_london_atr_distances` | function | [features.pipeline.session_context_features](../../features/pipeline/session_context_features.py#L8) | stable |
| `feature_cache_content_hash` | function | [features.pipeline.feature_cache_identity](../../features/pipeline/feature_cache_identity.py#L21) | stable |
| `feature_cache_path` | function | [features.pipeline.feature_cache_identity](../../features/pipeline/feature_cache_identity.py#L237) | stable |
| `input_view_from_frame` | function | [features.input_view](../../features/input_view.py#L10) | stable |
| `select_legacy_obs_columns` | function | [features.pipeline.schema](../../features/pipeline/schema.py#L186) | compatibility-only |
| `select_obs_columns` | function | [features.pipeline.schema](../../features/pipeline/schema.py#L214) | stable |
| `attach_policy_market_context` | function | [features.context.policy_market](../../features/context/policy_market.py#L160) | stable |
| `attach_reachable_r` | function | [features.context.reachability](../../features/context/reachability.py#L201) | stable |
| `max_tp_distance` | function | [features.context.reachability](../../features/context/reachability.py#L17) | stable |
| `reachable_r_series` | function | [features.context.reachability](../../features/context/reachability.py#L171) | stable |
| `rr_reaches` | function | [features.context.reachability](../../features/context/reachability.py#L241) | stable |
| `FEATURE_CACHE_VERSION` | value | [features.pipeline.feature_cache_identity](../../features/pipeline/feature_cache_identity.py#L18) | stable |
| `OBS_RAW_PRICE_COLUMNS` | value | [features.pipeline.schema](../../features/pipeline/schema.py#L134) | stable |
| `apply_rolling_zscore_state` | function | [features.pipeline.normalization](../../features/pipeline/normalization.py#L117) | stable |
| `attach_reachable_r` | function | [features.context.reachability](../../features/context/reachability.py#L201) | stable |
| `build_features` | function | [features.pipeline.feature_matrix_builder](../../features/pipeline/feature_matrix_builder.py#L217) | stable |
| `build_walkforward_fold_features` | function | [features.pipeline.walkforward_feature_fitting](../../features/pipeline/walkforward_feature_fitting.py#L32) | stable |
| `ensure_london_atr_distances` | function | [features.pipeline.session_context_features](../../features/pipeline/session_context_features.py#L8) | stable |
| `feature_cache_content_hash` | function | [features.pipeline.feature_cache_identity](../../features/pipeline/feature_cache_identity.py#L21) | stable |
| `feature_cache_path` | function | [features.pipeline.feature_cache_identity](../../features/pipeline/feature_cache_identity.py#L237) | stable |
| `fit_rolling_zscore_state` | function | [features.pipeline.normalization](../../features/pipeline/normalization.py#L45) | stable |
| `rolling_zscore` | function | [features.pipeline.normalization](../../features/pipeline/normalization.py#L177) | stable |
| `select_legacy_obs_columns` | function | [features.pipeline.schema](../../features/pipeline/schema.py#L186) | compatibility-only |
| `select_obs_columns` | function | [features.pipeline.schema](../../features/pipeline/schema.py#L214) | stable |
| `EntryConfig` | class | [features.po3.trigger_rules](../../features/po3/trigger_rules.py#L16) | stable |
| `EntryTriggerType` | value | [features.po3.trigger_rules](../../features/po3/trigger_rules.py#L12) | stable |
| `FVGConfig` | class | [features.po3.fvg_detection](../../features/po3/fvg_detection.py#L9) | stable |
| `FVGZone` | class | [features.po3.zones](../../features/po3/zones.py#L32) | stable |
| `IFVGConfig` | class | [features.po3.ifvg_detection](../../features/po3/ifvg_detection.py#L32) | stable |
| `build_fvg_zones` | function | [features.po3.zones](../../features/po3/zones.py#L57) | stable |
| `build_fvg_zones_for_plot` | function | [features.po3.zones](../../features/po3/zones.py#L185) | stable |
| `build_po3_ifvg_state` | function | [features.po3.ifvg_state](../../features/po3/ifvg_state.py#L9) | stable |
| `build_po3_setup_lifecycle_ledger` | function | [features.po3.setup_lifecycle](../../features/po3/setup_lifecycle.py#L85) | stable |
| `detect_entry_trigger` | function | [features.po3.trigger_rules](../../features/po3/trigger_rules.py#L31) | stable |
| `detect_fvg` | function | [features.po3.fvg_detection](../../features/po3/fvg_detection.py#L25) | stable |
| `detect_htf_fvg` | function | [features.po3.trigger_rules](../../features/po3/trigger_rules.py#L211) | stable |
| `detect_ifvg_confirmation` | function | [features.po3.ifvg_detection](../../features/po3/ifvg_detection.py#L282) | stable |
| `detect_ltf_ifvg` | function | [features.po3.trigger_rules](../../features/po3/trigger_rules.py#L288) | stable |
| `detect_po3_entries` | function | [features.po3.trigger_rules](../../features/po3/trigger_rules.py#L368) | stable |
| `atr` | function | [features.technical.indicators](../../features/technical/indicators.py#L120) | stable |
| `build_indicators` | function | [features.technical.indicators](../../features/technical/indicators.py#L582) | stable |
| `classify_structure` | function | [features.technical.swings](../../features/technical/swings.py#L224) | stable |
| `detect_pivots` | function | [features.technical.swings](../../features/technical/swings.py#L26) | stable |
| `detect_swings` | function | [features.technical.swings](../../features/technical/swings.py#L86) | stable |

### `integrations`

| Exported name | Kind | Source | Status |
|---|---|---|---|
| `MT5Data` | class | [integrations.mt5.domain.data_sources.mt5_data](../../integrations/mt5/domain/data_sources/mt5_data.py#L7) | stable |
| `MT5Trader` | class | [integrations.mt5.domain.trader](../../integrations/mt5/domain/trader.py#L13) | stable |
| `RiskManager` | class | [integrations.mt5.domain.risk_manager](../../integrations/mt5/domain/risk_manager.py#L11) | stable |
| `ensure_mt5_logged_in` | function | [integrations.mt5.domain.mt5_connection](../../integrations/mt5/domain/mt5_connection.py#L9) | stable |
| `Trader` | class | [integrations.mt5.adapters.trader](../../integrations/mt5/adapters/trader.py#L5) | stable |
| `TradingData` | class | [integrations.mt5.adapters.data](../../integrations/mt5/adapters/data.py#L6) | stable |
| `TradingStrategy` | class | [integrations.mt5.adapters.strategy](../../integrations/mt5/adapters/strategy.py#L10) | stable |
| `TradingData.get_data` | method | [integrations.mt5.adapters.data](../../integrations/mt5/adapters/data.py#L10) | stable |
| `TradingData.get_symbol` | method | [integrations.mt5.adapters.data](../../integrations/mt5/adapters/data.py#L26) | stable |
| `TradingStrategy.signal` | method | [integrations.mt5.adapters.strategy](../../integrations/mt5/adapters/strategy.py#L14) | stable |
| `Trader.calculate_position_size` | method | [integrations.mt5.adapters.trader](../../integrations/mt5/adapters/trader.py#L89) | stable |
| `Trader.close_positions` | method | [integrations.mt5.adapters.trader](../../integrations/mt5/adapters/trader.py#L25) | stable |
| `Trader.get_all_positions` | method | [integrations.mt5.adapters.trader](../../integrations/mt5/adapters/trader.py#L57) | stable |
| `Trader.get_opened_positions` | method | [integrations.mt5.adapters.trader](../../integrations/mt5/adapters/trader.py#L41) | stable |
| `Trader.open_position` | method | [integrations.mt5.adapters.trader](../../integrations/mt5/adapters/trader.py#L9) | stable |
| `Trader.send_to_break_even` | method | [integrations.mt5.adapters.trader](../../integrations/mt5/adapters/trader.py#L73) | stable |
| `CombinedStrategy` | class | [integrations.mt5.domain.strategies.combined_strategy](../../integrations/mt5/domain/strategies/combined_strategy.py#L10) | stable |
| `CrossOverStrategy` | class | [integrations.mt5.domain.strategies.cross_over_strategy](../../integrations/mt5/domain/strategies/cross_over_strategy.py#L8) | stable |
| `MT5Data` | class | [integrations.mt5.domain.data_sources.mt5_data](../../integrations/mt5/domain/data_sources/mt5_data.py#L7) | stable |
| `MT5Trader` | class | [integrations.mt5.domain.trader](../../integrations/mt5/domain/trader.py#L13) | stable |
| `MultiSymbolManager` | class | [integrations.mt5.domain.multi_symbol_manager](../../integrations/mt5/domain/multi_symbol_manager.py#L11) | stable |
| `RiskManager` | class | [integrations.mt5.domain.risk_manager](../../integrations/mt5/domain/risk_manager.py#L11) | stable |
| `SMCStrategy` | class | [integrations.mt5.domain.strategies.smc_strategy](../../integrations/mt5/domain/strategies/smc_strategy.py#L7) | stable |
| `TrendBreakoutStrategy` | class | [integrations.mt5.domain.strategies.trend_breakout_strategy](../../integrations/mt5/domain/strategies/trend_breakout_strategy.py#L9) | stable |
| `VolatilityAnalyzer` | class | [integrations.mt5.domain.volatility_analyzer](../../integrations/mt5/domain/volatility_analyzer.py#L11) | stable |
| `MT5Data.get_data` | method | [integrations.mt5.domain.data_sources.mt5_data](../../integrations/mt5/domain/data_sources/mt5_data.py#L25) | stable |
| `MT5Data.get_symbol` | method | [integrations.mt5.domain.data_sources.mt5_data](../../integrations/mt5/domain/data_sources/mt5_data.py#L42) | stable |
| `MultiSymbolManager.add_symbol` | method | [integrations.mt5.domain.multi_symbol_manager](../../integrations/mt5/domain/multi_symbol_manager.py#L137) | stable |
| `MultiSymbolManager.get_active_symbols` | method | [integrations.mt5.domain.multi_symbol_manager](../../integrations/mt5/domain/multi_symbol_manager.py#L201) | stable |
| `MultiSymbolManager.get_all_data_sources` | method | [integrations.mt5.domain.multi_symbol_manager](../../integrations/mt5/domain/multi_symbol_manager.py#L92) | stable |
| `MultiSymbolManager.get_all_volatility_metrics` | method | [integrations.mt5.domain.multi_symbol_manager](../../integrations/mt5/domain/multi_symbol_manager.py#L129) | stable |
| `MultiSymbolManager.get_data_source` | method | [integrations.mt5.domain.multi_symbol_manager](../../integrations/mt5/domain/multi_symbol_manager.py#L81) | stable |
| `MultiSymbolManager.get_volatility_metrics` | method | [integrations.mt5.domain.multi_symbol_manager](../../integrations/mt5/domain/multi_symbol_manager.py#L118) | stable |
| `MultiSymbolManager.refresh_data` | method | [integrations.mt5.domain.multi_symbol_manager](../../integrations/mt5/domain/multi_symbol_manager.py#L193) | stable |
| `MultiSymbolManager.remove_symbol` | method | [integrations.mt5.domain.multi_symbol_manager](../../integrations/mt5/domain/multi_symbol_manager.py#L167) | stable |
| `MultiSymbolManager.update_volatility_metrics` | method | [integrations.mt5.domain.multi_symbol_manager](../../integrations/mt5/domain/multi_symbol_manager.py#L100) | stable |
| `RiskManager.calculate_position_size` | method | [integrations.mt5.domain.risk_manager](../../integrations/mt5/domain/risk_manager.py#L292) | stable |
| `RiskManager.calculate_stop_loss_price` | method | [integrations.mt5.domain.risk_manager](../../integrations/mt5/domain/risk_manager.py#L424) | stable |
| `RiskManager.check_risk_limits` | method | [integrations.mt5.domain.risk_manager](../../integrations/mt5/domain/risk_manager.py#L604) | stable |
| `RiskManager.get_account_balance` | method | [integrations.mt5.domain.risk_manager](../../integrations/mt5/domain/risk_manager.py#L139) | stable |
| `RiskManager.get_account_equity` | method | [integrations.mt5.domain.risk_manager](../../integrations/mt5/domain/risk_manager.py#L160) | stable |
| `RiskManager.get_total_exposure` | method | [integrations.mt5.domain.risk_manager](../../integrations/mt5/domain/risk_manager.py#L473) | stable |
| `RiskManager.get_volatility_multiplier` | method | [integrations.mt5.domain.risk_manager](../../integrations/mt5/domain/risk_manager.py#L705) | stable |
| `RiskManager.supports_training_account_loss_guardrails` | method | [integrations.mt5.domain.risk_manager](../../integrations/mt5/domain/risk_manager.py#L22) | stable |
| `CombinedStrategy` | class | [integrations.mt5.domain.strategies.combined_strategy](../../integrations/mt5/domain/strategies/combined_strategy.py#L10) | stable |
| `CrossOverStrategy` | class | [integrations.mt5.domain.strategies.cross_over_strategy](../../integrations/mt5/domain/strategies/cross_over_strategy.py#L8) | stable |
| `SMCStrategy` | class | [integrations.mt5.domain.strategies.smc_strategy](../../integrations/mt5/domain/strategies/smc_strategy.py#L7) | stable |
| `TrendBreakoutStrategy` | class | [integrations.mt5.domain.strategies.trend_breakout_strategy](../../integrations/mt5/domain/strategies/trend_breakout_strategy.py#L9) | stable |
| `CombinedStrategy.signal` | method | [integrations.mt5.domain.strategies.combined_strategy](../../integrations/mt5/domain/strategies/combined_strategy.py#L52) | stable |
| `CrossOverStrategy.signal` | method | [integrations.mt5.domain.strategies.cross_over_strategy](../../integrations/mt5/domain/strategies/cross_over_strategy.py#L23) | stable |
| `SMCStrategy.identify_fair_value_gaps` | method | [integrations.mt5.domain.strategies.smc_strategy](../../integrations/mt5/domain/strategies/smc_strategy.py#L75) | stable |
| `SMCStrategy.identify_market_structure` | method | [integrations.mt5.domain.strategies.smc_strategy](../../integrations/mt5/domain/strategies/smc_strategy.py#L110) | stable |
| `SMCStrategy.identify_order_blocks` | method | [integrations.mt5.domain.strategies.smc_strategy](../../integrations/mt5/domain/strategies/smc_strategy.py#L35) | stable |
| `SMCStrategy.signal` | method | [integrations.mt5.domain.strategies.smc_strategy](../../integrations/mt5/domain/strategies/smc_strategy.py#L153) | stable |
| `TrendBreakoutStrategy.calculate_trend_strength` | method | [integrations.mt5.domain.strategies.trend_breakout_strategy](../../integrations/mt5/domain/strategies/trend_breakout_strategy.py#L166) | stable |
| `TrendBreakoutStrategy.calculate_volume_profile` | method | [integrations.mt5.domain.strategies.trend_breakout_strategy](../../integrations/mt5/domain/strategies/trend_breakout_strategy.py#L92) | stable |
| `TrendBreakoutStrategy.detect_breakout` | method | [integrations.mt5.domain.strategies.trend_breakout_strategy](../../integrations/mt5/domain/strategies/trend_breakout_strategy.py#L121) | stable |
| `TrendBreakoutStrategy.identify_consolidation` | method | [integrations.mt5.domain.strategies.trend_breakout_strategy](../../integrations/mt5/domain/strategies/trend_breakout_strategy.py#L65) | stable |
| `TrendBreakoutStrategy.identify_support_resistance` | method | [integrations.mt5.domain.strategies.trend_breakout_strategy](../../integrations/mt5/domain/strategies/trend_breakout_strategy.py#L42) | stable |
| `TrendBreakoutStrategy.signal` | method | [integrations.mt5.domain.strategies.trend_breakout_strategy](../../integrations/mt5/domain/strategies/trend_breakout_strategy.py#L186) | stable |
| `MT5Trader.calculate_position_size` | method | [integrations.mt5.domain.trader](../../integrations/mt5/domain/trader.py#L365) | stable |
| `MT5Trader.close_positions` | method | [integrations.mt5.domain.trader](../../integrations/mt5/domain/trader.py#L90) | stable |
| `MT5Trader.get_all_positions` | method | [integrations.mt5.domain.trader](../../integrations/mt5/domain/trader.py#L237) | stable |
| `MT5Trader.get_opened_positions` | method | [integrations.mt5.domain.trader](../../integrations/mt5/domain/trader.py#L190) | stable |
| `MT5Trader.open_position` | method | [integrations.mt5.domain.trader](../../integrations/mt5/domain/trader.py#L16) | stable |
| `MT5Trader.send_to_break_even` | method | [integrations.mt5.domain.trader](../../integrations/mt5/domain/trader.py#L259) | stable |
| `VolatilityAnalyzer.calculate_atr` | method | [integrations.mt5.domain.volatility_analyzer](../../integrations/mt5/domain/volatility_analyzer.py#L55) | stable |
| `VolatilityAnalyzer.calculate_volatility_metrics` | method | [integrations.mt5.domain.volatility_analyzer](../../integrations/mt5/domain/volatility_analyzer.py#L97) | stable |
| `VolatilityAnalyzer.get_symbol_info` | method | [integrations.mt5.domain.volatility_analyzer](../../integrations/mt5/domain/volatility_analyzer.py#L236) | stable |
| `VolatilityAnalyzer.rank_symbols_by_volatility` | method | [integrations.mt5.domain.volatility_analyzer](../../integrations/mt5/domain/volatility_analyzer.py#L176) | stable |
| `VolatilityAnalyzer.select_top_volatile_symbols` | method | [integrations.mt5.domain.volatility_analyzer](../../integrations/mt5/domain/volatility_analyzer.py#L202) | stable |

### `learning`

| Exported name | Kind | Source | Status |
|---|---|---|---|
| `FitRequest` | class | [learning.contracts](../../learning/contracts.py#L14) | stable |
| `FitResult` | class | [learning.contracts](../../learning/contracts.py#L60) | stable |
| `Learner` | class | [learning.contracts](../../learning/contracts.py#L97) | stable |
| `build_learner` | function | [learning.learner_factory](../../learning/learner_factory.py#L10) | stable |
| `Learner.fit` | method | [learning.contracts](../../learning/contracts.py#L100) | stable |
| `ReferenceTorchLearner` | class | [learning.supervised.reference](../../learning/supervised/reference.py#L156) | stable |
| `ReferenceTorchProvider` | class | [learning.supervised.reference](../../learning/supervised/reference.py#L80) | stable |
| `build_reference_torch_learner` | function | [learning.supervised.reference](../../learning/supervised/reference.py#L336) | stable |
| `load_reference_torch_provider` | function | [learning.supervised.reference](../../learning/supervised/reference.py#L273) | stable |
| `ReferenceTorchLearner.fit` | method | [learning.supervised.reference](../../learning/supervised/reference.py#L183) | stable |
| `ReferenceTorchProvider.metadata` | method | [learning.supervised.reference](../../learning/supervised/reference.py#L107) | stable |
| `ReferenceTorchProvider.predict` | method | [learning.supervised.reference](../../learning/supervised/reference.py#L115) | stable |

### `live`

| Exported name | Kind | Source | Status |
|---|---|---|---|
| `RLStrategyAdapter` | class | [live.runtime.strategy](../../live/runtime/strategy.py#L78) | stable |
| `RLStrategyAdapter.as_strategy` | method | [live.runtime.strategy](../../live/runtime/strategy.py#L383) | stable |
| `RLStrategyAdapter.build_observation` | method | [live.runtime.strategy](../../live/runtime/strategy.py#L238) | stable |
| `RLStrategyAdapter.predict_signal` | method | [live.runtime.strategy](../../live/runtime/strategy.py#L352) | stable |
| `RLStrategyAdapter.update_bars` | method | [live.runtime.strategy](../../live/runtime/strategy.py#L205) | stable |

### `market_data`

| Exported name | Kind | Source | Status |
|---|---|---|---|
| `BAR_CACHE_VERSION` | value | [market_data.loading.market_data_ingestion](../../market_data/loading/market_data_ingestion.py#L46) | stable |
| `TickBook` | class | [market_data.loading.ticks](../../market_data/loading/ticks.py#L717) | stable |
| `build_tick_books` | function | [market_data.loading.tick_book_pipeline](../../market_data/loading/tick_book_pipeline.py#L23) | stable |
| `get_split_config` | function | [market_data.splits.definitions](../../market_data/splits/definitions.py#L370) | stable |
| `load_bars` | function | [market_data.loading.bars](../../market_data/loading/bars.py#L78) | stable |
| `make_train_mask` | function | [market_data.splits.definitions](../../market_data/splits/definitions.py#L407) | stable |
| `run_pipeline` | function | [market_data.loading.market_data_ingestion](../../market_data/loading/market_data_ingestion.py#L156) | stable |
| `split_train_test` | function | [market_data.splits.definitions](../../market_data/splits/definitions.py#L262) | stable |
| `BAR_CACHE_MANIFEST_SCHEMA_VERSION` | value | [market_data.cache.bars](../../market_data/cache/bars.py#L19) | stable |
| `BAR_CACHE_TRANSFORM_ID` | value | [market_data.cache.bars](../../market_data/cache/bars.py#L20) | stable |
| `TICK_CACHE_MANIFEST_SCHEMA_VERSION` | value | [market_data.cache.ticks](../../market_data/cache/ticks.py#L19) | stable |
| `TICK_CACHE_TRANSFORM_ID` | value | [market_data.cache.ticks](../../market_data/cache/ticks.py#L20) | stable |
| `bar_cache_is_complete` | function | [market_data.cache.bars](../../market_data/cache/bars.py#L50) | stable |
| `bar_cache_manifest_path` | function | [market_data.cache.bars](../../market_data/cache/bars.py#L38) | stable |
| `bar_cache_path` | function | [market_data.cache.bars](../../market_data/cache/bars.py#L23) | stable |
| `build_bar_cache_identity` | function | [market_data.cache.bars](../../market_data/cache/bars.py#L73) | stable |
| `build_tick_cache_identity` | function | [market_data.cache.ticks](../../market_data/cache/ticks.py#L35) | stable |
| `cache_is_complete` | function | [market_data.cache.storage](../../market_data/cache/storage.py#L44) | stable |
| `file_sha256` | function | [artifacts.identity](../../artifacts/identity.py#L65) | stable |
| `load_bar_cache` | function | [market_data.cache.bars](../../market_data/cache/bars.py#L138) | stable |
| `load_parquet_cache` | function | [market_data.cache.storage](../../market_data/cache/storage.py#L138) | stable |
| `load_tick_cache` | function | [market_data.cache.ticks](../../market_data/cache/ticks.py#L114) | stable |
| `mark_cache_complete` | function | [market_data.cache.storage](../../market_data/cache/storage.py#L26) | stable |
| `market_data_cache_id` | function | [market_data.cache.identity](../../market_data/cache/identity.py#L8) | stable |
| `parquet_cache_is_complete` | function | [market_data.cache.storage](../../market_data/cache/storage.py#L112) | stable |
| `parquet_cache_manifest_path` | function | [market_data.cache.storage](../../market_data/cache/storage.py#L56) | stable |
| `tick_cache_is_complete` | function | [market_data.cache.ticks](../../market_data/cache/ticks.py#L95) | stable |
| `tick_cache_manifest_path` | function | [market_data.cache.ticks](../../market_data/cache/ticks.py#L23) | stable |
| `write_bar_cache` | function | [market_data.cache.bars](../../market_data/cache/bars.py#L154) | stable |
| `write_parquet_cache` | function | [market_data.cache.storage](../../market_data/cache/storage.py#L193) | stable |
| `write_tick_cache` | function | [market_data.cache.ticks](../../market_data/cache/ticks.py#L134) | stable |
| `BAR_CACHE_VERSION` | value | [market_data.loading.market_data_ingestion](../../market_data/loading/market_data_ingestion.py#L46) | stable |
| `TickBook` | class | [market_data.loading.ticks](../../market_data/loading/ticks.py#L717) | stable |
| `build_tick_book` | function | [market_data.loading.ticks](../../market_data/loading/ticks.py#L1272) | stable |
| `build_tick_books` | function | [market_data.loading.tick_book_pipeline](../../market_data/loading/tick_book_pipeline.py#L23) | stable |
| `iter_ticks_chunks` | function | [market_data.loading.bars](../../market_data/loading/bars.py#L204) | stable |
| `load_bars` | function | [market_data.loading.bars](../../market_data/loading/bars.py#L78) | stable |
| `run_pipeline` | function | [market_data.loading.market_data_ingestion](../../market_data/loading/market_data_ingestion.py#L156) | stable |
| `TickBook.arrays` | method | [market_data.loading.ticks](../../market_data/loading/ticks.py#L890) | stable |
| `TickBook.bar_arrays` | method | [market_data.loading.ticks](../../market_data/loading/ticks.py#L985) | stable |
| `TickBook.bar_quote_ns` | method | [market_data.loading.ticks](../../market_data/loading/ticks.py#L966) | stable |
| `TickBook.bar_quotes` | method | [market_data.loading.ticks](../../market_data/loading/ticks.py#L1005) | stable |
| `TickBook.content_sha256` | method | [market_data.loading.ticks](../../market_data/loading/ticks.py#L906) | stable |
| `TickBook.delayed_exit_event` | method | [market_data.loading.ticks](../../market_data/loading/ticks.py#L1066) | stable |
| `TickBook.delayed_exit_quote` | method | [market_data.loading.ticks](../../market_data/loading/ticks.py#L1028) | stable |
| `TickBook.execution_quote_event_at` | method | [market_data.loading.ticks](../../market_data/loading/ticks.py#L798) | stable |
| `TickBook.first_limit_execution_event` | method | [market_data.loading.ticks](../../market_data/loading/ticks.py#L829) | stable |
| `TickBook.has_ticks_between` | method | [market_data.loading.ticks](../../market_data/loading/ticks.py#L926) | stable |
| `TickBook.last_bar_quote_ns` | method | [market_data.loading.ticks](../../market_data/loading/ticks.py#L945) | stable |
| `TickBook.quote_at` | method | [market_data.loading.ticks](../../market_data/loading/ticks.py#L745) | stable |
| `TickBook.quote_event_at` | method | [market_data.loading.ticks](../../market_data/loading/ticks.py#L766) | stable |
| `TickBook.slice` | method | [market_data.loading.ticks](../../market_data/loading/ticks.py#L1138) | stable |
| `CalendarEvent` | class | [market_data.news.calendar](../../market_data/news/calendar.py#L60) | stable |
| `NewsGuardConfig` | class | [market_data.news.guard](../../market_data/news/guard.py#L36) | stable |
| `blackout_mask` | function | [market_data.news.calendar](../../market_data/news/calendar.py#L255) | stable |
| `causal_atr5` | function | [market_data.news.guard](../../market_data/news/guard.py#L239) | stable |
| `classify` | function | [market_data.news.calendar](../../market_data/news/calendar.py#L152) | stable |
| `events_from_ics` | function | [market_data.news.calendar](../../market_data/news/calendar.py#L179) | stable |
| `fomc_events` | function | [market_data.news.calendar](../../market_data/news/calendar.py#L198) | stable |
| `load_release_times` | function | [market_data.news.guard](../../market_data/news/guard.py#L48) | stable |
| `news_block_mask` | function | [market_data.news.guard](../../market_data/news/guard.py#L103) | stable |
| `news_guard_config` | function | [market_data.news.guard](../../market_data/news/guard.py#L214) | stable |
| `ChronologicalIntervalSplit` | class | [market_data.splits.definitions](../../market_data/splits/definitions.py#L59) | stable |
| `ChronologicalRole` | class | [market_data.splits.definitions](../../market_data/splits/definitions.py#L18) | stable |
| `IntervalAssignment` | class | [market_data.splits.definitions](../../market_data/splits/definitions.py#L38) | stable |
| `ResolvedChronologicalRole` | class | [market_data.splits.definitions](../../market_data/splits/definitions.py#L27) | stable |
| `RoleSplitCounts` | class | [market_data.splits.definitions](../../market_data/splits/definitions.py#L49) | stable |
| `get_split_config` | function | [market_data.splits.definitions](../../market_data/splits/definitions.py#L370) | stable |
| `get_train_start_config` | function | [market_data.splits.definitions](../../market_data/splits/definitions.py#L391) | stable |
| `make_train_mask` | function | [market_data.splits.definitions](../../market_data/splits/definitions.py#L407) | stable |
| `split_bars` | function | [market_data.splits.definitions](../../market_data/splits/definitions.py#L321) | stable |
| `split_chronological_intervals` | function | [market_data.splits.definitions](../../market_data/splits/definitions.py#L163) | stable |
| `split_train_test` | function | [market_data.splits.definitions](../../market_data/splits/definitions.py#L262) | stable |
| `ChronologicalIntervalSplit.to_manifest` | method | [market_data.splits.definitions](../../market_data/splits/definitions.py#L68) | stable |
| `add_session_id` | function | [market_data.transforms.sessions](../../market_data/transforms/sessions.py#L264) | stable |
| `add_session_labels` | function | [market_data.transforms.sessions](../../market_data/transforms/sessions.py#L197) | stable |
| `align_timeframes` | function | [market_data.transforms.align](../../market_data/transforms/align.py#L88) | stable |
| `clean` | function | [market_data.transforms.cleaning](../../market_data/transforms/cleaning.py#L10) | stable |
| `ny_session_mask` | function | [market_data.transforms.sessions](../../market_data/transforms/sessions.py#L146) | stable |
| `resample` | function | [market_data.transforms.resample](../../market_data/transforms/resample.py#L35) | stable |
| `scheduled_session_close_map` | function | [market_data.transforms.session_schedule](../../market_data/transforms/session_schedule.py#L13) | stable |
| `timeframe_close_times` | function | [market_data.transforms.align](../../market_data/transforms/align.py#L25) | stable |

### `models`

| Exported name | Kind | Source | Status |
|---|---|---|---|
| `VAE` | class | [models.auxiliary.vae](../../models/auxiliary/vae.py#L236) | stable |
| `VAE.decode` | method | [models.auxiliary.vae](../../models/auxiliary/vae.py#L307) | stable |
| `VAE.encode` | method | [models.auxiliary.vae](../../models/auxiliary/vae.py#L293) | stable |
| `VAE.forward` | method | [models.auxiliary.vae](../../models/auxiliary/vae.py#L336) | stable |
| `VAE.reparameterize` | method | [models.auxiliary.vae](../../models/auxiliary/vae.py#L319) | stable |
| `GRUEncoder` | class | [models.encoders.gru](../../models/encoders/gru.py#L20) | stable |
| `LegacyTCNEncoderV1` | class | [models.encoders.tcn](../../models/encoders/tcn.py#L89) | compatibility-only |
| `LiteTCNEncoder` | class | [models.encoders.lite_tcn](../../models/encoders/lite_tcn.py#L125) | stable |
| `M1TCNHTFLiteReasoningEncoder` | class | [models.encoders.mtf_m1_htf_lite_reasoning](../../models/encoders/mtf_m1_htf_lite_reasoning.py#L19) | stable |
| `M1TCNHTFSnapshotReasoningEncoder` | class | [models.encoders.mtf_m1_htf_snapshot_reasoning](../../models/encoders/mtf_m1_htf_snapshot_reasoning.py#L19) | stable |
| `MTFEmptyStreamMaskedV1Encoder` | class | [models.encoders.mtf_empty_stream_masked](../../models/encoders/mtf_empty_stream_masked.py#L10) | stable |
| `MTFEncoder` | class | [models.encoders.mtf](../../models/encoders/mtf.py#L206) | stable |
| `MTFReasoningEncoder` | class | [models.encoders.mtf_reasoning](../../models/encoders/mtf_reasoning.py#L13) | stable |
| `SharedTCNMTFReasoningEncoder` | class | [models.encoders.mtf_shared_tcn_reasoning](../../models/encoders/mtf_shared_tcn_reasoning.py#L80) | stable |
| `TCNEncoder` | class | [models.encoders.tcn](../../models/encoders/tcn.py#L161) | stable |
| `TCNRegimeEncoder` | class | [models.encoders.tcn_regime](../../models/encoders/tcn_regime.py#L15) | stable |
| `TransformerEncoder` | class | [models.encoders.transformer](../../models/encoders/transformer.py#L57) | stable |
| `LegacyTCNEncoderV1` | class | [models.encoders.tcn](../../models/encoders/tcn.py#L89) | compatibility-only |
| `GRUEncoder.forward` | method | [models.encoders.gru](../../models/encoders/gru.py#L81) | stable |
| `LiteTCNEncoder.forward` | method | [models.encoders.lite_tcn](../../models/encoders/lite_tcn.py#L206) | stable |
| `LiteTCNEncoder.receptive_field` | method | [models.encoders.lite_tcn](../../models/encoders/lite_tcn.py#L184) | stable |
| `MTFEncoder.forward` | method | [models.encoders.mtf](../../models/encoders/mtf.py#L272) | stable |
| `MTFEmptyStreamMaskedV1Encoder.forward` | method | [models.encoders.mtf_empty_stream_masked](../../models/encoders/mtf_empty_stream_masked.py#L27) | stable |
| `M1TCNHTFLiteReasoningEncoder.encoder_provenance` | method | [models.encoders.mtf_m1_htf_lite_reasoning](../../models/encoders/mtf_m1_htf_lite_reasoning.py#L92) | stable |
| `M1TCNHTFLiteReasoningEncoder.forward` | method | [models.encoders.mtf_m1_htf_lite_reasoning](../../models/encoders/mtf_m1_htf_lite_reasoning.py#L112) | stable |
| `M1TCNHTFSnapshotReasoningEncoder.encoder_provenance` | method | [models.encoders.mtf_m1_htf_snapshot_reasoning](../../models/encoders/mtf_m1_htf_snapshot_reasoning.py#L92) | stable |
| `M1TCNHTFSnapshotReasoningEncoder.forward` | method | [models.encoders.mtf_m1_htf_snapshot_reasoning](../../models/encoders/mtf_m1_htf_snapshot_reasoning.py#L112) | stable |
| `MTFReasoningEncoder.forward` | method | [models.encoders.mtf_reasoning](../../models/encoders/mtf_reasoning.py#L92) | stable |
| `SharedTCNMTFReasoningEncoder.encoder_provenance` | method | [models.encoders.mtf_shared_tcn_reasoning](../../models/encoders/mtf_shared_tcn_reasoning.py#L147) | stable |
| `SharedTCNMTFReasoningEncoder.forward` | method | [models.encoders.mtf_shared_tcn_reasoning](../../models/encoders/mtf_shared_tcn_reasoning.py#L167) | stable |
| `LegacyTCNEncoderV1.forward` | method | [models.encoders.tcn](../../models/encoders/tcn.py#L142) | compatibility-only |
| `TCNEncoder.forward` | method | [models.encoders.tcn](../../models/encoders/tcn.py#L232) | stable |
| `TCNEncoder.receptive_field` | method | [models.encoders.tcn](../../models/encoders/tcn.py#L224) | stable |
| `TCNRegimeEncoder.forward` | method | [models.encoders.tcn_regime](../../models/encoders/tcn_regime.py#L60) | stable |
| `TransformerEncoder.forward` | method | [models.encoders.transformer](../../models/encoders/transformer.py#L155) | stable |
| `ENCODER_TYPES` | value | [models.factory.encoder_registry](../../models/factory/encoder_registry.py#L26) | stable |
| `encoder_for` | function | [models.factory.encoder_registry](../../models/factory/encoder_registry.py#L44) | stable |
| `enable_extractor_autocast` | function | [models.runtime.precision](../../models/runtime/precision.py#L13) | stable |

### `simulation`

| Exported name | Kind | Source | Status |
|---|---|---|---|
| `SimulationTransition` | class | [simulation.contracts.transition](../../simulation/contracts/transition.py#L13) | stable |
| `TradingEnv` | class | [simulation.environment.env](../../simulation/environment/env.py#L39) | stable |
| `run_backtest` | function | [simulation.backtest.event_driven_backtest](../../simulation/backtest/event_driven_backtest.py#L650) | stable |
| `CrossOverStrategy` | class | [simulation.backtest.cross_validation.strategies.cross_over](../../simulation/backtest/cross_validation/strategies/cross_over.py#L4) | stable |
| `EMAMACDStrategy` | class | [simulation.backtest.cross_validation.strategies.macd_strategy](../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L121) | stable |
| `MACDStrategy` | class | [simulation.backtest.cross_validation.strategies.macd_strategy](../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L6) | stable |
| `SignalFollowingStrategy` | class | [simulation.backtest.cross_validation.strategies.signal_following](../../simulation/backtest/cross_validation/strategies/signal_following.py#L12) | stable |
| `CrossOverStrategy.log` | method | [simulation.backtest.cross_validation.strategies.cross_over](../../simulation/backtest/cross_validation/strategies/cross_over.py#L41) | stable |
| `CrossOverStrategy.next` | method | [simulation.backtest.cross_validation.strategies.cross_over](../../simulation/backtest/cross_validation/strategies/cross_over.py#L94) | stable |
| `CrossOverStrategy.notify_order` | method | [simulation.backtest.cross_validation.strategies.cross_over](../../simulation/backtest/cross_validation/strategies/cross_over.py#L53) | stable |
| `CrossOverStrategy.notify_trade` | method | [simulation.backtest.cross_validation.strategies.cross_over](../../simulation/backtest/cross_validation/strategies/cross_over.py#L83) | stable |
| `CrossOverStrategy.stop` | method | [simulation.backtest.cross_validation.strategies.cross_over](../../simulation/backtest/cross_validation/strategies/cross_over.py#L111) | stable |
| `EMAMACDStrategy.log` | method | [simulation.backtest.cross_validation.strategies.macd_strategy](../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L169) | stable |
| `EMAMACDStrategy.next` | method | [simulation.backtest.cross_validation.strategies.macd_strategy](../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L211) | stable |
| `EMAMACDStrategy.notify_order` | method | [simulation.backtest.cross_validation.strategies.macd_strategy](../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L181) | stable |
| `MACDStrategy.log` | method | [simulation.backtest.cross_validation.strategies.macd_strategy](../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L41) | stable |
| `MACDStrategy.next` | method | [simulation.backtest.cross_validation.strategies.macd_strategy](../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L94) | stable |
| `MACDStrategy.notify_order` | method | [simulation.backtest.cross_validation.strategies.macd_strategy](../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L53) | stable |
| `MACDStrategy.notify_trade` | method | [simulation.backtest.cross_validation.strategies.macd_strategy](../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L83) | stable |
| `MACDStrategy.stop` | method | [simulation.backtest.cross_validation.strategies.macd_strategy](../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L112) | stable |
| `SignalFollowingStrategy.log` | method | [simulation.backtest.cross_validation.strategies.signal_following](../../simulation/backtest/cross_validation/strategies/signal_following.py#L30) | stable |
| `SignalFollowingStrategy.next` | method | [simulation.backtest.cross_validation.strategies.signal_following](../../simulation/backtest/cross_validation/strategies/signal_following.py#L59) | stable |
| `SignalFollowingStrategy.notify_order` | method | [simulation.backtest.cross_validation.strategies.signal_following](../../simulation/backtest/cross_validation/strategies/signal_following.py#L42) | stable |
| `SimulationTransition` | class | [simulation.contracts.transition](../../simulation/contracts/transition.py#L13) | stable |
| `SimulationTransition.as_gymnasium` | method | [simulation.contracts.transition](../../simulation/contracts/transition.py#L22) | stable |
| `TradingEnv` | class | [simulation.environment.env](../../simulation/environment/env.py#L39) | stable |
| `build_eval_common` | function | [simulation.environment.trading_environment_factory](../../simulation/environment/trading_environment_factory.py#L266) | stable |
| `configured_min_sl_points` | function | [simulation.environment.trading_environment_factory](../../simulation/environment/trading_environment_factory.py#L622) | stable |
| `cost_model` | function | [simulation.environment.trading_environment_factory](../../simulation/environment/trading_environment_factory.py#L594) | stable |
| `eval_guardrail_kwargs` | function | [simulation.environment.trading_environment_factory](../../simulation/environment/trading_environment_factory.py#L130) | stable |
| `fill_delay_ms` | function | [simulation.environment.trading_environment_factory](../../simulation/environment/trading_environment_factory.py#L425) | stable |
| `guardrail_kwargs` | function | [simulation.environment.trading_environment_factory](../../simulation/environment/trading_environment_factory.py#L84) | stable |
| `make_env` | function | [simulation.environment.trading_environment_factory](../../simulation/environment/trading_environment_factory.py#L638) | stable |
| `max_episode_steps` | function | [simulation.environment.trading_environment_factory](../../simulation/environment/trading_environment_factory.py#L147) | stable |
| `max_loss_per_trade` | function | [simulation.environment.trading_environment_factory](../../simulation/environment/trading_environment_factory.py#L64) | stable |
| `max_tick_quote_wait_ms` | function | [simulation.environment.trading_environment_factory](../../simulation/environment/trading_environment_factory.py#L528) | stable |
| `mtf_settings` | function | [simulation.environment.trading_environment_factory](../../simulation/environment/trading_environment_factory.py#L546) | stable |
| `randomized_fill_latency_ms` | function | [simulation.environment.trading_environment_factory](../../simulation/environment/trading_environment_factory.py#L470) | stable |
| `regime_observation_enabled` | function | [simulation.environment.trading_environment_factory](../../simulation/environment/trading_environment_factory.py#L501) | stable |
| `scheduled_session_closes` | function | [simulation.environment.trading_environment_factory](../../simulation/environment/trading_environment_factory.py#L580) | stable |
| `strategy_from_cfg` | function | [simulation.environment.trading_environment_factory](../../simulation/environment/trading_environment_factory.py#L183) | stable |
| `strategy_risk_ranges` | function | [simulation.environment.trading_environment_factory](../../simulation/environment/trading_environment_factory.py#L25) | stable |
| `tick_execution_required` | function | [simulation.environment.trading_environment_factory](../../simulation/environment/trading_environment_factory.py#L488) | stable |
| `DebugStepError` | class | [simulation.environment.diagnostics.errors](../../simulation/environment/diagnostics/errors.py#L18) | stable |
| `jsonable` | function | [simulation.environment.diagnostics.errors](../../simulation/environment/diagnostics/errors.py#L234) | stable |
| `new_debug_window` | function | [simulation.environment.diagnostics.errors](../../simulation/environment/diagnostics/errors.py#L40) | stable |
| `note_debug_step` | function | [simulation.environment.diagnostics.errors](../../simulation/environment/diagnostics/errors.py#L68) | stable |
| `summarize_window` | function | [simulation.environment.diagnostics.errors](../../simulation/environment/diagnostics/errors.py#L148) | stable |
| `wiring_from_env` | function | [simulation.environment.diagnostics.errors](../../simulation/environment/diagnostics/errors.py#L182) | stable |
| `TradingEnv.from_bundle` | method | [simulation.environment.env](../../simulation/environment/env.py#L577) | stable |
| `TradingEnv.reset` | method | [simulation.environment.env](../../simulation/environment/env.py#L557) | stable |
| `TradingEnv.step` | method | [simulation.environment.env](../../simulation/environment/env.py#L613) | stable |
| `TradingEnv.transition` | method | [simulation.environment.env](../../simulation/environment/env.py#L632) | stable |
| `AVAILABLE_OBSERVATION_TIMEFRAMES` | value | [simulation.environment.observations.schema](../../simulation/environment/observations/schema.py#L16) | stable |
| `DEFAULT_HTF_WINDOWS` | value | [simulation.environment.observations.schema](../../simulation/environment/observations/schema.py#L33) | stable |
| `DEFAULT_MTF_TIMEFRAMES` | value | [simulation.environment.observations.schema](../../simulation/environment/observations/schema.py#L32) | stable |
| `HTF_BRANCHES` | value | [simulation.environment.observations.schema](../../simulation/environment/observations/schema.py#L27) | stable |
| `closed_window` | function | [simulation.environment.observations.schema](../../simulation/environment/observations/schema.py#L724) | stable |
| `closed_window_raw` | function | [simulation.environment.observations.schema](../../simulation/environment/observations/schema.py#L178) | stable |
| `prepare_observation_feature_channels` | function | [simulation.environment.observations.schema](../../simulation/environment/observations/schema.py#L61) | stable |
| `prepare_observation_feature_channels_many` | function | [simulation.environment.observations.schema](../../simulation/environment/observations/schema.py#L680) | stable |
| `run_starts` | function | [simulation.environment.observations.schema](../../simulation/environment/observations/schema.py#L127) | stable |
| `sanitize_observation_values` | function | [simulation.environment.observations.schema](../../simulation/environment/observations/schema.py#L45) | stable |
| `split_obs_columns` | function | [simulation.environment.observations.schema](../../simulation/environment/observations/schema.py#L91) | stable |
| `timeframe_starts` | function | [simulation.environment.observations.schema](../../simulation/environment/observations/schema.py#L148) | stable |

### `trading`

| Exported name | Kind | Source | Status |
|---|---|---|---|
| `AccountState` | class | [trading.account.account_state](../../trading/account/account_state.py#L28) | stable |
| `TradingPolicyConfig` | class | [trading.policy.config](../../trading/policy/config.py#L24) | stable |
| `resolve_trading_policy` | function | [trading.policy.config](../../trading/policy/config.py#L233) | stable |
| `ACCOUNT_STATE_TRACE_SCHEMA` | value | [trading.account.snapshots](../../trading/account/snapshots.py#L9) | stable |
| `AccountState` | class | [trading.account.account_state](../../trading/account/account_state.py#L28) | stable |
| `account_state_snapshot` | function | [trading.account.snapshots](../../trading/account/snapshots.py#L12) | stable |
| `canonical_daily_loss` | function | [trading.account.limits](../../trading/account/limits.py#L6) | stable |
| `daily_floor` | function | [trading.account.limits](../../trading/account/limits.py#L19) | stable |
| `payout_amount` | function | [trading.account.accounting](../../trading/account/accounting.py#L19) | stable |
| `payout_due` | function | [trading.account.accounting](../../trading/account/accounting.py#L6) | stable |
| `remaining_account_capacity` | function | [trading.account.limits](../../trading/account/limits.py#L48) | stable |
| `remaining_daily_capacity` | function | [trading.account.limits](../../trading/account/limits.py#L32) | stable |
| `AccountState.canonical_daily_loss` | method | [trading.account.account_state](../../trading/account/account_state.py#L189) | stable |
| `AccountState.close_partial` | method | [trading.account.account_state](../../trading/account/account_state.py#L159) | stable |
| `AccountState.close_trade` | method | [trading.account.account_state](../../trading/account/account_state.py#L131) | stable |
| `AccountState.daily_floor` | method | [trading.account.account_state](../../trading/account/account_state.py#L259) | stable |
| `AccountState.daily_pnl_basis` | method | [trading.account.account_state](../../trading/account/account_state.py#L200) | stable |
| `AccountState.drawdown_pct` | method | [trading.account.account_state](../../trading/account/account_state.py#L375) | stable |
| `AccountState.loss_from_initial` | method | [trading.account.account_state](../../trading/account/account_state.py#L367) | stable |
| `AccountState.peak_eod_drawdown_usd` | method | [trading.account.account_state](../../trading/account/account_state.py#L409) | stable |
| `AccountState.record_eod_equity` | method | [trading.account.account_state](../../trading/account/account_state.py#L394) | stable |
| `AccountState.remaining_account_capacity` | method | [trading.account.account_state](../../trading/account/account_state.py#L297) | stable |
| `AccountState.remaining_daily_capacity` | method | [trading.account.account_state](../../trading/account/account_state.py#L278) | stable |
| `AccountState.reset_daily` | method | [trading.account.account_state](../../trading/account/account_state.py#L183) | stable |
| `AccountState.reset_operating_balance` | method | [trading.account.account_state](../../trading/account/account_state.py#L308) | stable |
| `AccountState.to_array` | method | [trading.account.account_state](../../trading/account/account_state.py#L417) | stable |
| `AccountState.to_risk_state` | method | [trading.account.account_state](../../trading/account/account_state.py#L220) | stable |
| `AccountState.trailing_drawdown_pct` | method | [trading.account.account_state](../../trading/account/account_state.py#L383) | stable |
| `AccountState.update_equity` | method | [trading.account.account_state](../../trading/account/account_state.py#L114) | stable |
| `BaseStrategy` | class | [trading.baselines.step_indexed_strategy](../../trading/baselines/step_indexed_strategy.py#L16) | stable |
| `BuyAndHoldStrategy` | class | [trading.baselines.classical](../../trading/baselines/classical.py#L37) | stable |
| `EMAMACDRSIStrategy` | class | [trading.baselines.classical](../../trading/baselines/classical.py#L110) | stable |
| `LSTMStrategy` | class | [trading.baselines.lstm_classifier](../../trading/baselines/lstm_classifier.py#L159) | stable |
| `LSTMSweepClassifier` | class | [trading.baselines.lstm_classifier](../../trading/baselines/lstm_classifier.py#L116) | stable |
| `MultiLevelBreakoutStrategy` | class | [trading.baselines.breakout](../../trading/baselines/breakout.py#L18) | stable |
| `SessionMomentumStrategy` | class | [trading.baselines.classical](../../trading/baselines/classical.py#L169) | stable |
| `SignalSeriesStrategy` | class | [trading.baselines.signal_series](../../trading/baselines/signal_series.py#L11) | stable |
| `build_sweep_dataset` | function | [trading.baselines.lstm_classifier](../../trading/baselines/lstm_classifier.py#L25) | stable |
| `ema_crossover` | function | [trading.baselines.rule_based](../../trading/baselines/rule_based.py#L28) | stable |
| `fit_hold_lots` | function | [trading.baselines.cash_hold](../../trading/baselines/cash_hold.py#L82) | stable |
| `macd_baseline` | function | [trading.baselines.rule_based](../../trading/baselines/rule_based.py#L60) | stable |
| `macd_ema50_baseline` | function | [trading.baselines.rule_based](../../trading/baselines/rule_based.py#L77) | stable |
| `rsi_mean_reversion` | function | [trading.baselines.rule_based](../../trading/baselines/rule_based.py#L169) | stable |
| `simulate_hold` | function | [trading.baselines.cash_hold](../../trading/baselines/cash_hold.py#L134) | stable |
| `swap_usd_per_lot` | function | [trading.baselines.cash_hold](../../trading/baselines/cash_hold.py#L32) | stable |
| `LSTMSweepClassifier.forward` | method | [trading.baselines.lstm_classifier](../../trading/baselines/lstm_classifier.py#L144) | stable |
| `BaseStrategy.act` | method | [trading.baselines.step_indexed_strategy](../../trading/baselines/step_indexed_strategy.py#L52) | stable |
| `BaseStrategy.act_at` | method | [trading.baselines.step_indexed_strategy](../../trading/baselines/step_indexed_strategy.py#L66) | stable |
| `BaseStrategy.fast_forward` | method | [trading.baselines.step_indexed_strategy](../../trading/baselines/step_indexed_strategy.py#L38) | stable |
| `BaseStrategy.reset` | method | [trading.baselines.step_indexed_strategy](../../trading/baselines/step_indexed_strategy.py#L34) | stable |
| `Broker` | class | [trading.execution.broker](../../trading/execution/broker.py#L138) | stable |
| `COST_US100` | value | [trading.execution.costs](../../trading/execution/costs.py#L151) | stable |
| `CostModel` | class | [trading.execution.costs](../../trading/execution/costs.py#L14) | stable |
| `FILL_COST_PROVENANCE_SCHEMA_VERSION` | value | [trading.execution.costs](../../trading/execution/costs.py#L10) | stable |
| `Position` | class | [trading.execution.broker](../../trading/execution/broker.py#L50) | stable |
| `TRADE_CASHFLOW_SCHEMA_VERSION` | value | [trading.execution.costs](../../trading/execution/costs.py#L9) | stable |
| `adverse_points_vs_reference` | function | [trading.execution.quotes](../../trading/execution/quotes.py#L52) | stable |
| `adverse_tick_fill_quote` | function | [trading.execution.quotes](../../trading/execution/quotes.py#L10) | stable |
| `bar_stop_fill_quote` | function | [trading.execution.quotes](../../trading/execution/quotes.py#L276) | stable |
| `bar_stop_trigger_price` | function | [trading.execution.quotes](../../trading/execution/quotes.py#L248) | stable |
| `exit_side_bar_range` | function | [trading.execution.quotes](../../trading/execution/quotes.py#L188) | stable |
| `min_sl_points_floor` | function | [trading.execution.costs](../../trading/execution/costs.py#L126) | stable |
| `protective_level_fill_quote` | function | [trading.execution.quotes](../../trading/execution/quotes.py#L223) | stable |
| `quote_from_bar_price` | function | [trading.execution.quotes](../../trading/execution/quotes.py#L170) | stable |
| `raw_spread_to_price` | function | [trading.execution.quotes](../../trading/execution/quotes.py#L153) | stable |
| `undo_adverse_quote_level_slippage` | function | [trading.execution.quotes](../../trading/execution/quotes.py#L125) | stable |
| `undo_adverse_tick_slippage_quote` | function | [trading.execution.quotes](../../trading/execution/quotes.py#L89) | stable |
| `Broker.close_position` | method | [trading.execution.broker](../../trading/execution/broker.py#L230) | stable |
| `Broker.mark_to_market` | method | [trading.execution.broker](../../trading/execution/broker.py#L295) | stable |
| `Broker.open_position` | method | [trading.execution.broker](../../trading/execution/broker.py#L183) | stable |
| `Broker.required_margin` | method | [trading.execution.broker](../../trading/execution/broker.py#L171) | stable |
| `CostModel.bar_quote` | method | [trading.execution.costs](../../trading/execution/costs.py#L106) | stable |
| `CostModel.fill_price` | method | [trading.execution.costs](../../trading/execution/costs.py#L76) | stable |
| `CostModel.total_cost` | method | [trading.execution.costs](../../trading/execution/costs.py#L59) | stable |
| `DEVIATION_KS` | value | [trading.orders.levels](../../trading/orders/levels.py#L7) | stable |
| `OrderGeometry` | class | [trading.orders.entries](../../trading/orders/entries.py#L58) | stable |
| `PATTERN_KEYS` | value | [trading.orders.patterns](../../trading/orders/patterns.py#L21) | stable |
| `TIMEFRAME_ORDER` | value | [trading.orders.timeframes](../../trading/orders/timeframes.py#L5) | stable |
| `TargetReference` | class | [trading.orders.entries](../../trading/orders/entries.py#L33) | stable |
| `collapse_levels` | function | [trading.orders.targets](../../trading/orders/targets.py#L21) | stable |
| `decode_tp_fractions` | function | [trading.orders.selection](../../trading/orders/selection.py#L164) | stable |
| `decode_tp_mode` | function | [trading.orders.selection](../../trading/orders/selection.py#L15) | stable |
| `decode_tp_selections` | function | [trading.orders.selection](../../trading/orders/selection.py#L87) | stable |
| `deviation_candidates` | function | [trading.orders.targets](../../trading/orders/targets.py#L241) | stable |
| `deviation_levels` | function | [trading.orders.levels](../../trading/orders/levels.py#L35) | stable |
| `dynamic_tp` | function | [trading.orders.entries](../../trading/orders/entries.py#L213) | stable |
| `filter_sl_candidates` | function | [trading.orders.stops](../../trading/orders/stops.py#L79) | stable |
| `level_near_candles` | function | [trading.orders.levels](../../trading/orders/levels.py#L10) | stable |
| `limit_order_expiry` | function | [trading.orders.entry_execution](../../trading/orders/entry_execution.py#L60) | stable |
| `limit_price_from_atr_offset` | function | [trading.orders.entry_execution](../../trading/orders/entry_execution.py#L10) | stable |
| `manipulation_state` | function | [trading.orders.stops](../../trading/orders/stops.py#L50) | stable |
| `normalize_timeframe` | function | [trading.orders.timeframes](../../trading/orders/timeframes.py#L8) | stable |
| `pattern_allowed` | function | [trading.orders.patterns](../../trading/orders/patterns.py#L269) | stable |
| `pattern_context` | function | [trading.orders.patterns](../../trading/orders/patterns.py#L82) | stable |
| `pattern_possible_before_stop` | function | [trading.orders.patterns](../../trading/orders/patterns.py#L326) | stable |
| `pattern_stop_bands` | function | [trading.orders.patterns](../../trading/orders/patterns.py#L376) | stable |
| `place_strategy_order` | function | [trading.orders.entries](../../trading/orders/entries.py#L257) | stable |
| `reference_timeframe` | function | [trading.orders.timeframes](../../trading/orders/timeframes.py#L35) | stable |
| `reference_timeframe_index` | function | [trading.orders.timeframes](../../trading/orders/timeframes.py#L83) | stable |
| `resolve_strategy_entry` | function | [trading.orders.entries](../../trading/orders/entries.py#L816) | stable |
| `session_of` | function | [trading.orders.patterns](../../trading/orders/patterns.py#L115) | stable |
| `source_timeframe` | function | [trading.orders.timeframes](../../trading/orders/timeframes.py#L61) | stable |
| `stop_buffer` | function | [trading.orders.stops](../../trading/orders/stops.py#L67) | stable |
| `stop_menu` | function | [trading.orders.stops](../../trading/orders/stops.py#L113) | stable |
| `target_menu` | function | [trading.orders.targets](../../trading/orders/targets.py#L67) | stable |
| `timeframe_index` | function | [trading.orders.timeframes](../../trading/orders/timeframes.py#L20) | stable |
| `validate_tp_levels` | function | [trading.orders.selection](../../trading/orders/selection.py#L219) | stable |
| `validate_trade_patterns` | function | [trading.orders.patterns](../../trading/orders/patterns.py#L155) | stable |
| `LEGACY_POLICY_MODE` | value | [trading.policy.fixed_risk](../../trading/policy/fixed_risk.py#L5) | compatibility-only |
| `PayoutDecision` | class | [trading.policy.repeated_payout](../../trading/policy/repeated_payout.py#L13) | stable |
| `TradingPolicyConfig` | class | [trading.policy.config](../../trading/policy/config.py#L24) | stable |
| `build_payout_reset_event` | function | [trading.policy.repeated_payout](../../trading/policy/repeated_payout.py#L55) | stable |
| `evaluate_payout` | function | [trading.policy.repeated_payout](../../trading/policy/repeated_payout.py#L25) | stable |
| `resolve_trading_policy` | function | [trading.policy.config](../../trading/policy/config.py#L233) | stable |
| `resolve_trading_policy_mapping` | function | [trading.policy.config](../../trading/policy/config.py#L319) | stable |
| `uses_fixed_risk_budget` | function | [trading.policy.fixed_risk](../../trading/policy/fixed_risk.py#L8) | stable |
| `TradingPolicyConfig.daily_loss_limit` | method | [trading.policy.config](../../trading/policy/config.py#L87) | stable |
| `TradingPolicyConfig.from_mapping` | method | [trading.policy.config](../../trading/policy/config.py#L96) | stable |
| `TradingPolicyConfig.repeated_payout` | method | [trading.policy.config](../../trading/policy/config.py#L78) | stable |
| `TradingPolicyConfig.to_dict` | method | [trading.policy.config](../../trading/policy/config.py#L224) | stable |
| `TradingPolicyConfig.validate` | method | [trading.policy.config](../../trading/policy/config.py#L158) | stable |
| `reorder_remaining_targets` | function | [trading.positions.multi_tp](../../trading/positions/multi_tp.py#L56) | stable |
| `target_close_size` | function | [trading.positions.multi_tp](../../trading/positions/multi_tp.py#L10) | stable |
| `FTMOGuardrails` | class | [trading.risk.guardrails](../../trading/risk/guardrails.py#L87) | stable |
| `FTMOMidnightSnapshotUnavailable` | class | [trading.risk.ftmo_clock](../../trading/risk/ftmo_clock.py#L16) | stable |
| `RISK_BREACH_EVENT_SCHEMA_V1` | value | [trading.risk.contracts](../../trading/risk/contracts.py#L14) | stable |
| `RISK_BREACH_EVENT_SCHEMA_V2` | value | [trading.risk.contracts](../../trading/risk/contracts.py#L16) | stable |
| `RISK_DAILY_PNL_BASIS_FTMO_MIDNIGHT` | value | [trading.risk.contracts](../../trading/risk/contracts.py#L19) | stable |
| `RISK_DAILY_PNL_BASIS_LEGACY_GROSS_LOSSES` | value | [trading.risk.contracts](../../trading/risk/contracts.py#L18) | compatibility-only |
| `RISK_DAILY_PNL_BASIS_SESSION_EQUITY` | value | [trading.risk.contracts](../../trading/risk/contracts.py#L17) | stable |
| `RISK_DECISION_SCHEMA_V1` | value | [trading.risk.contracts](../../trading/risk/contracts.py#L13) | stable |
| `RISK_STATE_SCHEMA_V1` | value | [trading.risk.contracts](../../trading/risk/contracts.py#L12) | stable |
| `RiskBudgetDecision` | class | [trading.risk.budget](../../trading/risk/budget.py#L9) | stable |
| `RiskDailyPnlBasis` | value | [trading.risk.contracts](../../trading/risk/contracts.py#L9) | stable |
| `RiskDecision` | class | [trading.risk.contracts](../../trading/risk/contracts.py#L70) | stable |
| `RiskPolicy` | class | [trading.risk.contracts](../../trading/risk/contracts.py#L100) | stable |
| `RiskState` | class | [trading.risk.contracts](../../trading/risk/contracts.py#L23) | stable |
| `adverse_position_loss_limit_usd` | function | [trading.risk.guardrails](../../trading/risk/guardrails.py#L49) | stable |
| `approve_dynamic_risk` | function | [trading.risk.budget](../../trading/risk/budget.py#L40) | stable |
| `breakeven_stop_price` | function | [trading.risk.stop_management](../../trading/risk/stop_management.py#L130) | stable |
| `compute_lots` | function | [trading.risk.sizing](../../trading/risk/sizing.py#L93) | stable |
| `compute_lots_with_execution_reserve` | function | [trading.risk.sizing](../../trading/risk/sizing.py#L152) | stable |
| `compute_sl_tp_long` | function | [trading.risk.sizing](../../trading/risk/sizing.py#L33) | stable |
| `compute_sl_tp_short` | function | [trading.risk.sizing](../../trading/risk/sizing.py#L63) | stable |
| `confirmed_swing_trailing_stop_price` | function | [trading.risk.stop_management](../../trading/risk/stop_management.py#L8) | stable |
| `ftmo_trading_day` | function | [trading.risk.ftmo_clock](../../trading/risk/ftmo_clock.py#L20) | stable |
| `guardrail_breach_scope` | function | [trading.risk.guardrails](../../trading/risk/guardrails.py#L25) | stable |
| `modeled_execution_reserve_usd` | function | [trading.risk.execution_reserve](../../trading/risk/execution_reserve.py#L6) | stable |
| `risk_budget_from_equity` | function | [trading.risk.budget](../../trading/risk/budget.py#L27) | stable |
| `stop_loss_risk_usd` | function | [trading.risk.sizing](../../trading/risk/sizing.py#L13) | stable |
| `tightened_breakeven_stop_price` | function | [trading.risk.stop_management](../../trading/risk/stop_management.py#L76) | stable |
| `RISK_DAILY_PNL_BASIS_LEGACY_GROSS_LOSSES` | value | [trading.risk.contracts](../../trading/risk/contracts.py#L18) | compatibility-only |
| `RiskPolicy.decide` | method | [trading.risk.contracts](../../trading/risk/contracts.py#L103) | stable |
| `FTMOGuardrails.any_breach` | method | [trading.risk.guardrails](../../trading/risk/guardrails.py#L378) | stable |
| `FTMOGuardrails.breach_reason` | method | [trading.risk.guardrails](../../trading/risk/guardrails.py#L390) | stable |
| `FTMOGuardrails.check_daily` | method | [trading.risk.guardrails](../../trading/risk/guardrails.py#L272) | stable |
| `FTMOGuardrails.check_max_drawdown` | method | [trading.risk.guardrails](../../trading/risk/guardrails.py#L307) | stable |
| `FTMOGuardrails.check_soft_daily` | method | [trading.risk.guardrails](../../trading/risk/guardrails.py#L289) | stable |
| `FTMOGuardrails.check_soft_trailing_dd` | method | [trading.risk.guardrails](../../trading/risk/guardrails.py#L341) | stable |
| `FTMOGuardrails.check_trade_risk` | method | [trading.risk.guardrails](../../trading/risk/guardrails.py#L359) | stable |
| `FTMOGuardrails.check_trailing_dd` | method | [trading.risk.guardrails](../../trading/risk/guardrails.py#L322) | stable |
| `FTMOGuardrails.daily_limit_for` | method | [trading.risk.guardrails](../../trading/risk/guardrails.py#L159) | stable |
| `FTMOGuardrails.max_drawdown_from_reference` | method | [trading.risk.guardrails](../../trading/risk/guardrails.py#L217) | stable |
| `FTMOGuardrails.max_loss_floor_for` | method | [trading.risk.guardrails](../../trading/risk/guardrails.py#L192) | stable |
| `FTMOGuardrails.max_loss_limit_for` | method | [trading.risk.guardrails](../../trading/risk/guardrails.py#L181) | stable |
| `FTMOGuardrails.risk_per_trade_limit_for` | method | [trading.risk.guardrails](../../trading/risk/guardrails.py#L245) | stable |
| `FTMOGuardrails.soft_daily_limit_for` | method | [trading.risk.guardrails](../../trading/risk/guardrails.py#L170) | stable |
| `FTMOGuardrails.soft_max_loss_limit_for` | method | [trading.risk.guardrails](../../trading/risk/guardrails.py#L234) | stable |
| `BaselineStrategy` | class | [trading.strategies.baseline](../../trading/strategies/baseline.py#L11) | stable |
| `DistributionStrategy` | class | [trading.strategies.distribution](../../trading/strategies/distribution.py#L73) | stable |
| `PO3IFVGStrategy` | class | [trading.strategies.po3_ifvg](../../trading/strategies/po3_ifvg.py#L16) | stable |
| `TradingStrategy` | class | [trading.strategies.strategy_contract](../../trading/strategies/strategy_contract.py#L27) | stable |
| `BaselineStrategy.sl_reference` | method | [trading.strategies.baseline](../../trading/strategies/baseline.py#L34) | stable |
| `BaselineStrategy.target_candidates` | method | [trading.strategies.baseline](../../trading/strategies/baseline.py#L46) | stable |
| `BaselineStrategy.validate_entry` | method | [trading.strategies.baseline](../../trading/strategies/baseline.py#L22) | stable |
| `DistributionStrategy.bind_columns` | method | [trading.strategies.distribution](../../trading/strategies/distribution.py#L151) | stable |
| `DistributionStrategy.context_direction` | method | [trading.strategies.distribution](../../trading/strategies/distribution.py#L276) | stable |
| `DistributionStrategy.distribution_ready` | method | [trading.strategies.distribution](../../trading/strategies/distribution.py#L294) | stable |
| `DistributionStrategy.entry_rejection_reason` | method | [trading.strategies.distribution](../../trading/strategies/distribution.py#L179) | stable |
| `DistributionStrategy.previous_session_pd_eligible` | method | [trading.strategies.distribution](../../trading/strategies/distribution.py#L203) | stable |
| `DistributionStrategy.sl_candidates` | method | [trading.strategies.distribution](../../trading/strategies/distribution.py#L338) | stable |
| `DistributionStrategy.sl_reference` | method | [trading.strategies.distribution](../../trading/strategies/distribution.py#L225) | stable |
| `DistributionStrategy.target_candidates` | method | [trading.strategies.distribution](../../trading/strategies/distribution.py#L242) | stable |
| `DistributionStrategy.validate_entry` | method | [trading.strategies.distribution](../../trading/strategies/distribution.py#L164) | stable |
| `PO3IFVGStrategy.bind_columns` | method | [trading.strategies.po3_ifvg](../../trading/strategies/po3_ifvg.py#L123) | stable |
| `PO3IFVGStrategy.context_direction` | method | [trading.strategies.po3_ifvg](../../trading/strategies/po3_ifvg.py#L244) | stable |
| `PO3IFVGStrategy.entry_gap` | method | [trading.strategies.po3_ifvg](../../trading/strategies/po3_ifvg.py#L218) | stable |
| `PO3IFVGStrategy.entry_liquidity` | method | [trading.strategies.po3_ifvg](../../trading/strategies/po3_ifvg.py#L201) | stable |
| `PO3IFVGStrategy.entry_setup` | method | [trading.strategies.po3_ifvg](../../trading/strategies/po3_ifvg.py#L270) | stable |
| `PO3IFVGStrategy.sl_candidates` | method | [trading.strategies.po3_ifvg](../../trading/strategies/po3_ifvg.py#L418) | stable |
| `PO3IFVGStrategy.sl_reference` | method | [trading.strategies.po3_ifvg](../../trading/strategies/po3_ifvg.py#L150) | stable |
| `PO3IFVGStrategy.target_candidates` | method | [trading.strategies.po3_ifvg](../../trading/strategies/po3_ifvg.py#L167) | stable |
| `PO3IFVGStrategy.validate_entry` | method | [trading.strategies.po3_ifvg](../../trading/strategies/po3_ifvg.py#L136) | stable |
| `TradingStrategy.bind_columns` | method | [trading.strategies.strategy_contract](../../trading/strategies/strategy_contract.py#L90) | stable |
| `TradingStrategy.context_direction` | method | [trading.strategies.strategy_contract](../../trading/strategies/strategy_contract.py#L98) | stable |
| `TradingStrategy.sl_candidates` | method | [trading.strategies.strategy_contract](../../trading/strategies/strategy_contract.py#L111) | stable |
| `TradingStrategy.sl_reference` | method | [trading.strategies.strategy_contract](../../trading/strategies/strategy_contract.py#L67) | stable |
| `TradingStrategy.target_candidates` | method | [trading.strategies.strategy_contract](../../trading/strategies/strategy_contract.py#L79) | stable |
| `TradingStrategy.validate_entry` | method | [trading.strategies.strategy_contract](../../trading/strategies/strategy_contract.py#L54) | stable |

### `training`

| Exported name | Kind | Source | Status |
|---|---|---|---|
| `RUN_LOG_FILENAME` | value | [training.artifacts.logging](../../training/artifacts/logging.py#L8) | stable |
| `action_schema_manifest` | function | [training.artifacts.manifests](../../training/artifacts/manifests.py#L232) | stable |
| `action_space_width` | function | [training.artifacts.manifests](../../training/artifacts/manifests.py#L212) | stable |
| `aggregate_seed_results` | function | [training.artifacts.aggregation](../../training/artifacts/aggregation.py#L82) | stable |
| `attach_run_log` | function | [training.artifacts.logging](../../training/artifacts/logging.py#L11) | stable |
| `build_training_log` | function | [training.artifacts.manifests](../../training/artifacts/manifests.py#L44) | stable |
| `entry_funnel_by_split` | function | [training.artifacts.manifests](../../training/artifacts/manifests.py#L19) | stable |
| `observation_account_dim` | function | [training.artifacts.manifests](../../training/artifacts/manifests.py#L564) | stable |
| `observation_schema_manifest` | function | [training.artifacts.manifests](../../training/artifacts/manifests.py#L249) | stable |
| `observation_space_shapes` | function | [training.artifacts.manifests](../../training/artifacts/manifests.py#L582) | stable |
| `save_seed_artifacts` | function | [training.artifacts.aggregation](../../training/artifacts/aggregation.py#L30) | stable |
| `sequence_feature_schema_manifest` | function | [training.artifacts.manifests](../../training/artifacts/manifests.py#L382) | stable |
| `training_protocol_manifest` | function | [training.artifacts.manifests](../../training/artifacts/manifests.py#L407) | stable |
| `write_evaluation_artifacts` | function | [training.artifacts.evaluation_result_writer](../../training/artifacts/evaluation_result_writer.py#L16) | stable |
| `write_run_config_snapshot` | function | [training.artifacts.snapshots](../../training/artifacts/snapshots.py#L9) | stable |
| `resolve_variant` | function | [training.configuration.variant_resolution](../../training/configuration/variant_resolution.py#L169) | stable |
| `train_args` | function | [training.configuration.variant_resolution](../../training/configuration/variant_resolution.py#L561) | stable |
| `legacy_facts` | function | [training.configuration.variant_registry](../../training/configuration/variant_registry.py#L1203) | compatibility-only |
| `save_dashboard_plots` | function | [training.reporting.training_curves](../../training/reporting/training_curves.py#L767) | stable |
| `save_training_plots` | function | [training.reporting.training_curves](../../training/reporting/training_curves.py#L536) | stable |
| `main` | function | [training.runner](../../training/runner/__init__.py#L1) | stable |
| `make_env` | function | [simulation.environment.trading_environment_factory](../../simulation/environment/trading_environment_factory.py#L638) | stable |

## Installed commands

| Command | Entry point | Source |
|---|---|---|
| `qrl` | `qrl.cli:main` | [qrl/cli.py](../../qrl/cli.py) |
| `qrl-compute` | `compute.cli:main` | [compute/cli.py](../../compute/cli.py) |
| `qrl-data` | `market_data.cli:main` | [market_data/cli.py](../../market_data/cli.py) |
| `qrl-evaluate` | `evaluation.cli:main` | [evaluation/cli.py](../../evaluation/cli.py) |
| `qrl-experiment` | `experiments.cli:main` | [experiments/cli.py](../../experiments/cli.py) |
| `qrl-study` | `research_tools.studies.study_cli:main` | [pyproject.toml](../../pyproject.toml) |
| `qrl-train` | `training.cli:main` | [training/cli.py](../../training/cli.py) |
