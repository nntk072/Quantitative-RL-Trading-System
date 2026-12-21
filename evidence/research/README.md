# Research evidence

The repository was reset to the current source and retained local dataset on
2026-11-15. Historical run outputs are absent. The raw CSV identity manifest in
`data_identity/` records byte identity only; it is not scientific evidence or
cache-compatibility approval.

`data_quality/raw_market_data_quality_profile_20261116.json` is a descriptive
scan of the 20 full-period local bar and tick exports. It records structural
quality and hash stability, but does not apply a session calendar or timezone,
prove quote freshness at order arrival, qualify features, or report experiment
results. It includes the exposed 2026 report-only interval for description
only; it was not used for selection. Regenerate research artifacts from
current source under the active campaign plan before making empirical claims.

Bulk per-row tables (account equity paths, per-minute benchmark and quote coverage,
candidate pools, tick costs, trade-idea rule tables and the full report PDF) are not
tracked. `local_only_tables.sha256` records each one's repository path and SHA-256. The
files are kept under `outputs/evidence_raw_tables/` in the canonical checkout.
