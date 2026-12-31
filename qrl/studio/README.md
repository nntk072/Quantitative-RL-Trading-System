# Studio action admission

Studio lists locally registered actions from `logs/studio/admissions.json`.
The local operator controls this file. The Studio file manager can modify only
`logs/studio/notes`. An absent registry leaves launch unavailable.

The registry uses schema `studio-admissions-v1` and an `actions` list.
Each entry identifies an `action` of `train`, `evaluate`, or `resume`,
a registered empirical `study_id`, and a `revision`. Entries also carry
`source_commit`, `config_path`, `config_file_sha256`,
`resolved_config_sha256`, `data_manifest_path`, `data_manifest_sha256`,
`args`, `output`, `receipt_path`, `receipt_sha256`, and `resource_context`.
The resource context includes the host, execution mode, minimum CPU count,
minimum memory bytes and minimum free GPU bytes. Slurm mode also requires
the allocation job ID and an active compute step. Local mode is unavailable
in the Triton scratch checkout. Capacity is checked again on submission.

The supported input manifest uses `market-inputs-v1` with a `files` mapping
from repository-relative paths to SHA-256 digests. It lists all configured
non-futures bar, enabled tick and session schedule files. The loader verifies
the exact set and bytes before and after loading. Futures and sources outside
the repository require a separate verified consumer and are currently refused
by Studio.

Training arguments use the `train` subcommand and explicit config, new output,
`--registered-study-id`, `--verified-input-manifest`, and
`--verified-input-sha256`. Registered PPO and SAC fits retain the resolved
configuration without hardware-dependent scaling. Both use `ppo.total_timesteps`
and `ppo.checkpoint_freq` as the shared budget and checkpoint schedule. PPO
uses its rollout length and SAC uses its positive step-based `sac.train_freq`.
Both require a serial vector environment and a checkpoint boundary before the
training budget ends.

A registered training action may include `--walk-forward` and the fold options.
Its `walk_forward_contract` must match the resolved `n_splits`, `purge_bars`,
`embargo_bars`, `label_horizon_bars` and `fold_steps`. The runner checks every
configured seed and requires the complete purged fold set. Fold results have
individual receipts. Registered folds also save checkpoints at completed
collection boundaries.

Evaluation arguments use `reanalyze` with an explicit run, checkpoint, new
output, `--development-validation`, and the verified input manifest arguments.
The source snapshot must contain only development stages. Evaluation entries
pin `run_manifest_sha256` and `checkpoint_sha256`.

Resume entries require `checkpoint_run`, `checkpoint_identity`,
`checkpoint_sha256`, `checkpoint_receipt_sha256`, and `maximum_timesteps`.
The arguments also include `--resume-checkpoint`,
`--resume-checkpoint-sha256`, and `--resume-receipt-sha256`.
To resume a walk-forward fold, add `--studio-resume-fold N` and the original
walk-forward options. Use one seed and a new output directory. The registry
also pins `walk_forward_contract` and `fold_split_sha256`, and
`maximum_timesteps` must equal the fold budget. The source run must be
inactive and have receipts for every preceding fold. The continuation copies
those receipts and records their provenance in `walk_forward_resume.json`.
The source run remains unchanged. A failure after the final collection and
before evaluation cannot resume from an earlier checkpoint.
Only numbered checkpoints from completed collection cycles of an interrupted
fit are eligible. The `ppo_ckpt` filename is retained for both algorithms.
SAC runtime sidecars also contain the replay buffer, which can require
substantial memory and disk space. The fit lease must be released and no terminal latch may
exist. The receipt binds the runtime sidecar and independently reconstructed
fit identity. A pinned
best model, when present, is copied into the new output before continuation.

An independent study process must produce the `run-admission-v1` receipt
before the operator registers the action. Its identity must match the identity
computed by `resolve_registered_action`. Required gates are study, data,
period, risk, resources, source and output. Evaluation and resume also require
the checkpoint gate. Every gate must have status `PASS` and a matching
checksummed evidence file under the workspace. A receipt alone grants no
launch permission.

Preview and submission both resolve the registration and validate the receipt.
Submission requires the current preview ID and a stable request ID. A changed
source, config, data manifest, receipt, checkpoint or action revision blocks
submission. A clean checkout is required to establish the source identity.
Studio never creates admission evidence or registers a revision on behalf of
the operator. The current development checkout cannot launch registered actions
while it has uncommitted changes.

## Training drafts and diagnostics

The training draft resolves the selected repository configuration through the
training CLI parser. It shows the requested device, batch and rollout settings,
seed and fold matrix, checkpoint frequency, and a separate evaluation boundary.
Resolving a draft never submits a job. SAC drafts and walk-forward matrices
remain previews until a supported action is independently admitted.

An optional `training_baselines` list in the operator-controlled admission
registry binds `study_id`, `study_revision`, `algorithm`,
`candidate_config_sha256`, `baseline_config_path`,
`baseline_config_sha256`, both `candidate_resolved_config_sha256` and
`baseline_resolved_config_sha256`, and ordered `seeds` and `folds`. For walk-forward
drafts, `split_contract` must match the resolved `n_splits`, `purge_bars`,
`embargo_bars`, `label_horizon_bars` and `fold_steps`. File hashes refer to
the configuration files. Shared resolved settings must match. Only explicitly
registered `model` or `features` fields may differ through
`allowed_config_differences`. This comparison grants no execution permission.

For registered training jobs, the Logs view reads bounded diagnostics from
the job's output and displays the actual device when the callback recorded it.
Training-prefix monitors are labelled separately from frozen evaluation.
Missing or non-finite measurements remain unknown.

The training draft also compares the requested configuration, algorithm,
seeds and split contract with registered training actions. A matching draft
shows the registered resource minimums. A match does not verify the current
host, source, data or admission receipt. Preview and submit perform those
checks separately. Registered walk-forward runs check every configured seed.

## Configured paper account

The configured account uses the canonical policy and persists its ledger in
`logs/studio/paper/configured.json`. The file includes the resolved
configuration digest, market source identity and content digest, risk anchors,
breach latches, open protection, trades, and ticket receipts. The Studio file
manager cannot edit this directory. The account cannot be reset, deleted, or
rewound through Studio. Demo accounts remain separate.

Execution uses server-loaded bars. Client tick submissions are rejected.
Changing a feed while configured exposure is open requires the same source,
symbol, timeframe and local path, with an exact overlap at the previous bar.
Every following bar is processed in order. The browser's live display is
visual only for paper execution. Use server replay bars for executable events.

Each paper mutation writes a durable intent before execution and publishes the
new ledger atomically before responding. A version two intent records the
previous copy revision. If publication did not occur, startup discards the
uncommitted intent. If publication occurred, startup restores the configured
checkpoint from the same copy transaction. An interrupted first publication
and an unchanged legacy starter profile can also resume from their journals.
An unmatched intent, checksum mismatch, or changed configuration stops
configured account startup. Preserve the files and reconcile the ledger,
copy receipts, and source evidence before restoring verified state.
Do not remove an unresolved intent or replace the ledger with a fresh account.
Concurrent servers cannot overwrite a newer generation. This is paper-state
recovery and grants no broker execution authority.

The provisioning record `configured.provisioned.json` binds the ledger's
execution namespace and configuration. An established ledger that is missing
cannot be recreated automatically. Preserve the provisioning record and
restore only the verified original ledger after reconciliation.

The shared `control.json` records pause and flatten state under a
cross-process lock. Pause and flatten first persist a closed entry gate.
An interrupted flatten therefore leaves entries paused until an explicit
resume. A missing or invalid established control state blocks startup.
Configured ticket mutations require the journaled server transaction.

The control provisioning record binds the gate to the configured account's
configuration digest and execution namespace. If control files are lost,
restore the verified original control state. A previously provisioned
configured account cannot initialize a replacement gate. Studio copy entries
require a scoped principal ticket and share its idempotent receipt.

Copy profiles, positions and receipts are published in one DuckDB transaction
under the same paper control lock and configured journal. A second Studio
instance with an older copy snapshot must restart before changing the ledger.
Copy manager construction only reads or seeds memory. Direct store-backed
manager mutations are rejected outside the Studio transaction. Preserve the
database and configured journal together during recovery.
The first copy publication creates `copy.provisioned.json` before committing
the database. The configured intent permits recovery of a partially published
first copy identity. A missing or mismatched established ledger or provisioning
record blocks startup.

Demo principal state and ticket receipts are committed in the same DuckDB
transaction as the copy ledger. A failed publication restores the in-memory
principal and receipts before another request can run. Configured principals
also require their journaled ledger. The copy checkpoint restores the configured
state if a crash interrupts the configured commit. The copy identity is anchored in the control and
configured provisioning records, so losing both the database and the copy
provisioning file still blocks startup. Demo replay history before the restored
bar is unavailable after restart.

The configured ledger retains the verified chart bars for display after restart.
Opening the saved chart leaves the ledger and shared execution feed unchanged.
For a remote or local file source, select **Reload chart source** to explicitly
load the source before continuing execution. A legacy remote chart without a
saved cache requires an explicit reload. The offline demo can resume from its
verified saved bars at startup.

Emergency pause closes the durable control gate before accessing either ledger.
If storage is unavailable, the response reports deferred pending-order
cancellation. Resume requires the verified copy database and the configured
journal where applicable. Restore and reconcile storage before resuming.

Flatten also closes the entry gate before checking storage or quotes. A failed
or interrupted flatten retains a durable pending intent. Restore the required
data and journals, complete flatten, then explicitly resume. The control
status reports `flatten_pending` while that intent remains open.

## Development workspace evidence

Study Workspace revisions are local, content-addressed drafts. Registering and
freezing a draft does not authorize a run. Execution and feature promotion
require independent operator records in `logs/studio/admissions.json`.
The Studio file manager cannot write that registry.

The registry schema is `studio-admissions-v1`. Its `feature_studies` entries
bind `study_id`, catalog `revision`, clean `source_commit`, `config_path`,
`config_sha256`, `data_manifest_path`, `data_manifest_sha256`, `name`,
`expression_sha256`, `timeframe` and `seed`. The research config is separate
from the run config containing the promoted binding. The manifest uses the
`market-inputs-v1` contract described above. Feature evaluation uses the
production ingestion and feature builders through the development end. Its
evidence includes the resolved research config, native and M1 row identities,
clock and schedule, train-only fit and five-M1-bar development IC. A separate
`feature_promotions` entry binds `study_id`, `name` and the recomputed
`evidence_sha256`. Missing or changed identities block promotion. The source
checkout must be clean. Interactive evaluation limits each input to 8 MiB and
each returned frame to 100,000 rows.

Promoted runs require the same verified input manifest and matching resolved
research settings. Live-capable studies must declare `features.live_source`
in the registered research config before evaluation. Evidence v3 binds the
source identity and calendar hash to the operator's study and promotion
approval. Evidence v2 is for offline use and cannot authorize live inference.
The run config must retain the approved source settings. Live inference requires
`features.live_source` with
the pinned `provider`, `feed_id`, `clock` (`utc_open`), `calendar_path`
and `calendar_sha256`, native closed-bar sources for configured timeframes,
and the original fitted history. The MT5
source requests closed rates from position 1 and identifies the terminal
server. Configure enough `history_bars` to cover the fitted history. Missing,
stale or changed history prevents a decision. The calendar must come from an
independently verified source. It declares complete coverage, including closed
sessions and breaks, using UTC trading segments and per-timeframe grid anchors.
Its JSON schema is `live-bar-calendar-v1` with `symbol`, `provider`,
`feed_id`, `clock`, `coverage_start`, `coverage_end` and `segments`.
Each segment has `open`, `close` and an `anchors` mapping such as
`{"M1":"1970-01-01T00:00:00Z","H1":"1970-01-01T00:00:00Z"}`.
All timestamps require time zones. Missing coverage, changed calendar bytes,
future timestamps or gaps within a declared segment prevent a decision.
Promoted live SMT and legacy secondary data are currently unsupported and
are rejected before reading secondary bars. The trusted launcher must obtain
`QRL_LIVE_RUN_MANIFEST_SHA256` from an independent deployment record. The
launcher verifies the manifest, checkpoint, config, fit, cache and schemas
before loading any policy, including legacy policies. The approved registry, research config, evidence,
calendar and deployment artifacts must remain unchanged during inference.
A clean checkout at the approved source revision is required. Normalized
account schemas also require a trusted `account_state_source` on the robot.
The launcher uses the trader's `get_policy_account_state` method when available.
An operator can select an installed `qrl.live_account_state` entry point with
`--account-state-provider` or `QRL_LIVE_ACCOUNT_STATE_PROVIDER`. Its factory
receives `trader`, `risk_manager`, `config` and `symbol` as keyword arguments
and returns a zero-argument callable supplying the complete account observation.
The provider must obtain authoritative, current account and position lifecycle
state, including initial and session equity and drawdown. It must reject missing
or stale data. The standard MT5 trader does not supply this full contract, so
normalized policies require an operator-provided implementation. The launcher
rejects an absent provider, and incomplete observations produce no decision.

The `hpo_studies` entries bind the same study, source, config and data
identities through `data_path` and `data_sha256`, plus `objective`, `param_space`, `n_trials`, `n_splits`,
`purge_bars`, `embargo_bars`, `label_horizon`, `seed` and `strategy`.
The interactive runner accepts bounded normalized CSV inputs and development
windows only. Its output is diagnostic and grants no model-selection or
training permission. See the fixture in
`tests/unit/qrl/test_studio_research_workspace.py` for record shapes.

Reproduction archives contain verified ledger summaries and redacted metadata,
with the export host runtime recorded separately from the original run.
Verify an archive without extracting it using

```bash
python -m qrl.studio.reproduction bundle.zip
```

Raw data and checkpoints are excluded. Review exported metadata before sharing.

## Historical trade charts

The evidence view requires an operator-registered history source and result
run. The source binds the ledger, run manifest, evaluation manifest, partition,
bar file and the recorded dataset fingerprint. The chart reconstructs the
recorded bar split and checks its columns, timestamps, row count and content
hash before returning candles. CSV, MT5 bar exports and timestamp-indexed
Parquet are read in batches. The chart retains up to 100 preceding bars and
1,000 following bars within the recorded position. Verified windows are cached
until the file identity or metadata changes. The first request scans the source
and can take time for large files. A source that cannot reproduce the recorded
split is rejected.

Open a recorded position from Compare & Evidence, then choose
Open in chart workspace. Replay advances through closed bars up to the
recorded position exit. Positions without a verified exit clock can be viewed
at the decision only. Archived ticks, when available, are streamed and only the
last 100 quotes through the selected cutoff are shown. Trade notes remain
separate from the recorded evidence.

The operator maintains the following entries in `logs/studio/admissions.json`.
Keep the existing registry contents and use the `studio-admissions-v1` schema.
The Studio file manager cannot modify this registry.

| Entry | Required fields |
| --- | --- |
| `result_runs` | `run`, `ledger_sha256`, `run_manifest_sha256` |
| `history_sources` | `run`, `ledger_sha256`, `run_manifest_sha256`, `evaluation_manifest_sha256`, `partition`, `bars_dataset_key`, `bars_dataset_sha256`, `bars_path`, `bars_sha256`, `bar_seconds`, `symbol`, `timeframe` |
| Optional history fields | `timezone` for source wall times, `ticks_path` and `ticks_sha256` together for archived quotes |

Use repository-relative paths for `run`, `bars_path` and `ticks_path`.
`partition` is `training`, `validation` or `testing`. `bars_dataset_key`
selects `train_bars` or `test_bars` in the run manifest. Obtain the ledger,
manifest and file digests from the independently retained run evidence.
`bars_dataset_sha256` is the recorded dataframe fingerprint, while
`bars_sha256` identifies the source file bytes. The two values serve different
checks. The evaluation manifest must bind the run manifest and list the
partition's `positions.csv` and `policy_decisions.csv` with their digests.
The decision table must contain the recorded feature clock, features, mask and
action. Without those records the historical view remains unavailable.

The isolated browser soak can serve a verified candidate bundle without
changing the installed bundle. For example

```bash
python -m tools.studio_browser_soak --bundle /path/to/build --seconds 3600 --interval 60 --tick-ms 500 --ticks-per-burst 1
```

Provide a local Node executable and Playwright module with `--node` and
`--playwright-module` when they are not on the default paths. This low-rate
lifecycle check complements the separate burst and frame measurements.

## Assistant and workspace tools

The workspace drawer works without a model. Ask searches and opens explicit
local references, Plan produces a checklist, and Edit requires a preview and
an expiring approval for changes to private notes. Run exposes typed workspace
actions. It cannot submit orders, launch training, cancel allocations or change
frozen configurations. The editor can copy Python, TypeScript, CSS and Rust
source from supported packages into a private draft. Python drafts also show
syntax diagnostics and symbol navigation. After saving the draft, preview its source diff and explicitly
confirm application. The target must be tracked and clean, with the same Git
revision and content at application time. Changed drafts or source files
require a new preview. The editor records owned revisions for undo and recovery
after an interrupted write. Undo refuses to overwrite subsequent changes.
The assistant tool registry has no source-application authority.

Editor and notebook drafts are saved per account with revision checks.
Concurrent changes from another window produce a conflict. Drafts are
limited to 48 KiB. Save larger content through the appropriate local
workflow before leaving. The task terminal runs only registered Studio
contract tests, with Run mode and an expiring approval. It accepts no shell
commands or extra arguments. Its output is bounded and the task times out
after 30 seconds. The assistant can also read a bounded job log snapshot
and explain a recorded paper trade or rejection. Historical cutoffs are
supported for trade evidence. Missing evidence remains unknown.

The Data Explorer reads bounded CSV snapshots. Notebook cells contain
Markdown, read-only queries or charts of query results. Opening a notebook
never executes a cell. Queries are diagnostic views and do not establish
research evidence. Search indexes are opt-in local metadata and opening a
run rechecks its manifest identity.

An optional local model on Linux requires three environment settings.
`QRL_STUDIO_LOCAL_MODEL` names an already installed model.
`QRL_STUDIO_LOCAL_MODEL_EXECUTABLE` is the absolute path to the trusted
Ollama executable. `QRL_STUDIO_LOCAL_MODEL_DIRECTORY` is the absolute path
to its installed model directory. Use a dedicated model directory when
possible. Missing configuration leaves the manual workspace available.

The adapter starts its own loopback server for each response and stops it
afterward. The server and its descendants inherit the address-space limit
from `studio.local_assistant.memory_bytes` in the base configuration.
The adapter also samples their combined resident memory and stops the server
if it exceeds that budget. The limit applies per process and the combined
measurement is sampled. GPU visibility is disabled and requests specify CPU
inference. Context, output and generation time are bounded. The adapter
does not request model downloads or cloud inference. Only explicitly attached
references are included in the prompt. Stop and resume apply to the assistant
response alone. Offline fixtures verify the process limits and cleanup.
Actual model inference has not been evaluated.

For offline state backup and restore, follow the
[deployment runbook](../../deploy/studio/README.md). Browser settings are
exported separately. Keep paper journals and provisioning records intact.

## Registered job submission

Preview a registered action through `/api/actions/preview` using its
`action`, `study_id` and `revision`. Submit the returned `preview_id` with
an idempotency `request_id`. The action endpoints and `/api/jobs` use the
same admission and receipt checks. For `/api/jobs`, send `kind` as
`train`, `evaluate` or `resume` together with `study_id`, `revision`,
`preview_id` and `request_id`. Commands and extra arguments are rejected.
The same request ID returns the existing job when the command matches.
Preview and submission can fail when registered inputs or receipts change.


## Continuous integration

The required CI jobs cover Python contracts, TypeScript lint and type checking,
browser workflows, package and container startup, and offline Rithmic protocol
fixtures. PPO and SAC checkpoint tests use small CPU-only synthetic environments
without fitting models or contacting a broker. Native Windows launcher checks run
on the Windows hosted runner. Run local equivalents with
`./tools/check studio-frontend`, `studio-models`, `studio-browser`,
`studio-container` and `rithmic-offline` as arguments to `./tools/check`.
Browser checks require Chromium system dependencies and container checks require
Docker. The Rithmic check requires the broker-providers extra.

The CI design follows the upstream projects used for these components.
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3/blob/master/.github/workflows/ci.yml)
uses CPU PyTorch and pytest, [RiskLabAI](https://github.com/RiskLabAI/RiskLabAI.py/blob/main/.github/workflows/ci.yml)
separates optional dependency tests, and
[maturin](https://github.com/PyO3/maturin/blob/main/.github/workflows/test.yml)
checks Rust formatting, Clippy and Python interoperability.
[Playwright](https://github.com/microsoft/playwright/blob/main/.github/workflows/pr-tests-primary.yml)
separates build and browser tests.
[async_rithmic](https://github.com/rundef/async_rithmic/blob/main/.github/workflows/ci.yml)
runs Python protocol tests. The project keeps its own pinned toolchains and
supports the Python and platform versions declared in its configuration.

ESLint enforces rules across the frontend and browser test scripts. The checked-in
suppression file records existing TypeScript and React hook findings per file
and rule. New findings fail CI. Reduce the recorded counts with
`npx eslint . --prune-suppressions` after fixing findings. Review hook dependency
changes against the rendered workflow tests.
