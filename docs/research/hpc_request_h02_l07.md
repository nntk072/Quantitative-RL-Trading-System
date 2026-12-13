# HPC request: H02_L07 full-window feature prefix check

Status: **requested, not submitted.** Use this document to continue the run in a later session.

## Purpose

Run the full-window feature prefix invariance check for all 15 effective feature-builder groups on the registered training window, then check the report-only 2026-03-09 cutoff. The laptop cannot run it: each shard peaks near 19.5 GiB, and the local attempts (2026-11-30) stopped under memory and swap limits. No shard produced a report. Local logs and progress: `outputs/pre_experiment_readiness/20261130T014000Z-plan1-feature-evidence/fresh_helsinki/features/prefix_shards_training_only_full_window_local/`.

This is H02_L07 in `plan1_handoff/manifest/hpc_pending_tasks.json`. Its command list is the source of truth for exact arguments.

## Authorization

- Authorized by the user for this job only: running H02_L07 on the HPC cluster.
- Raw data is already present on the server. No transfer is needed.
- Not authorized by this request: scientific or confirmatory training, GPU runs for other items (H03, H04, H05), PRICE_D, pushing or merging, or any change to registered thresholds.

## Inputs to verify before submission

| Input | Pinned in task | Earlier laptop snapshot | Action |
| --- | --- | --- | --- |
| `data_identity/raw_data_manifest_current.json` | `20d1a180…` | `20d1a180…` | Verify the 20 raw files on the cluster match this manifest. |
| `fresh_helsinki/features/profile_inventory/feature_configuration_inventory.json` | `7aa7d366…` | `a7d37453…` | Superseded by the current-source inventory below; use the refreshed pin for this run. |
| `research_tools/features/features/verify_real_market_feature_prefix_invariance.py` | `92f3f553…` | `92f3f553…` | Matches. |
| `config/base/default.yaml` | `fa049a91…` | `fa049a91…` | Matches. |
| `fresh_helsinki/features/prefix_shards_training_only/coverage_summary.json` | `f4772428…` | `f4772428…` | Matches. |

Current-source refresh on 2026-12-02: the inventory generated from source commit
`abf905cbba4e2f0b1f95def3c1dd28868a61a7e7` is
`outputs/pre_experiment_readiness/20261202_plan2_resume/audit/features/current_source_inventory/feature_configuration_inventory.json`
with SHA-256
`bfed18a7183960a85ad20b7e23c19006fc7789a96d318969ebfee81b8d2f2e5c`.
It contains 72 profiles and the verifier resolves 15 effective feature-builder
groups; the 14-shard layout still covers all groups. This replaces the stale
inventory pin above for the current-source H02 run.

Also confirm the commit being run. Use the PR head (`dc7976aa`, local `24d72e00`) or a newer commit that includes the same source.

## Commands

Run the staged shard commands from `hpc_pending_tasks.json` (`commands_sequential_only`), in order, for shards `0/14` through `13/14`, writing to `<H02_OUTPUT_ROOT>/training_build_a/group_NN.json`. The same verifier also runs the report-only cutoff. Keep the cutoff and time-zone arguments exactly as staged.

Current checkout audit on 2026-12-02: the referenced
`plan1_handoff/manifest/hpc_pending_tasks.json` is absent from the canonical
checkout and was not found in its preserved local worktrees or Git history.
The refreshed inventory above is verified, but the original exact cutoff and
time-zone arguments are not recoverable from this request. A current-source
replacement command manifest is recorded at
`logs/agents/architect/20261202_plan2_campaign_goal/h02_l07_current_source_command_manifest.json`
(SHA-256 `6f8d4f1fb1c245ce19945a3ef53f62b36622abe0ac901b027dcb98b5b463447d`).
It binds the current verifier, refreshed inventory, 14 sequential shards, and
the task's 2025-12-15 training plus 2026-03-09 report-only cutoffs in the
configured Europe/Helsinki timezone. This is a transparent current-source
replacement, not a claim that the original argv was recovered.

Run shards sequentially. Do not run them in parallel. The earlier estimate of about 19.5 GiB per shard is not a safe allocation bound for the current-source run.

## Resources

- The current-source shard 0 run (job `21994072`) reached `MaxRSS=32275640K` (about 30.8 GiB) while running under a 32 GiB allocation; it was still in progress at that observation. The laptop-derived 19.5 GiB estimate therefore understates measured peak usage. Preserve this job; for a future retry or fresh H02 run, request at least 64 GiB and keep one shard at a time unless complete per-shard measurements justify a different limit.
- Wall time is unmeasured. Laptop shard attempts ran for 10–17 minutes before stopping, so plan for tens of minutes per shard and check the first shard before queuing the rest.
- Replace `<H02_OUTPUT_ROOT>`, the Slurm account, the partition, and the scratch path with values chosen on the cluster. None of these are in the repository.

## Acceptance

- Each of the 14 shard reports exists, records `passed` for every group it covers, and includes the `feature_content_hash` values.
- The 15 effective feature-builder groups are covered across the shards (the laptop count of 15 groups is from the profile inventory).
- Peak RSS, elapsed time, and the exact command for each shard are recorded.
- Failures and memory stops are recorded as failures. They are not dropped.

## Known limitations

- This verifies feature prefix invariance only. It does not establish feature causality on new data, candidate acceptance, execution parity, or scientific readiness.
- The 2026 exposed period is not part of this training-window check. The report-only cutoff is not an acceptance gate.

## Continuing later

1. Re-verify the pins in the table above, and update the inventory pin only after confirming the new file.
2. Fill in the placeholders on the cluster (output root, Slurm account, partition, scratch).
3. Submit shard 0 first. Check its report and peak memory, then queue the rest.
4. Collect the reports and update `plan1_handoff/manifest/hpc_pending_tasks.json` (H02_L07) and the readiness doc with the results and any failures.
5. Do not treat a partial set of shards as passing.
