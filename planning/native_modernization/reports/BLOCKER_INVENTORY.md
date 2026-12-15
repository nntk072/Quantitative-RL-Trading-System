# Blocker inventory (main-native)

Generated from work_package_ledger.json on head 73755edd (128 commits ahead of origin/main).
Do not edit by hand; regenerate with generate_reports.py.

Packages: 35. accepted 17, partial 18, active 0, blocked 0, rejected_with_evidence 0, not_applicable_with_evidence 0.

Every package that is not accepted, with its exact remaining need from the ledger.

## partial

| Package | Gate | Remaining need (authorization_or_resource) |
|---|---|---|
| PERFORMANCE-BASELINE | BENCH | GPU benchmark allocation for full learner/PPO throughput baseline. |
| NATIVE-TOOLCHAIN | OFFLINE | Slurm CPU allocation on a GH200 aarch64 node for the aarch64 wheel build. |
| ENGINE-REUSE-TRIAL | OFFLINE/BENCH | Optional Nautilus multi-lane comparator benchmark if owner still requires side-by-side comparison. |
| DATA-SCHEMAS | OFFLINE | Full pre-2026 56M-row tick reconciliation and US100/US500 session calendar export (full CSVs excluded from git). |
| DATA-INGESTION | OFFLINE/BENCH | Full pre-2026 source CSV set for full-scale cold/warm I/O and RAM parity. |
| FEATURE-KERNELS | OFFLINE/BENCH | Full-window pre-2026 feature kernel check on real market data root. |
| NATIVE-EXECUTION | OFFLINE | Captured broker execution report export for real-latency stress comparison. |
| NATIVE-ENVIRONMENT | OFFLINE/BENCH | Optional porting of remaining named refusals (trade_pattern_filter, non-sequential reset_start_mode_*). |
| LEARNER-OPTIMIZATION | OFFLINE/BENCH | GPU allocation and profiling before enabling conditional CUDA graphs or torch.compile. |
| RESOURCE-RUNTIME | OFFLINE/BENCH | GH200 interactive allocation for online O1-O3 GPU runtime checks. |
| RESEARCH-STATISTICS | OFFLINE | Independent read-only review of final research claims on frozen post-sync campaign. |
| EVIDENCE-GENERATION | OFFLINE | Production qrl.evidence_manifest.v1 manifests from an owner-named training campaign. |
| INTEGRATED-BENCHMARK | BENCH | GPU benchmark allocation and owner approval for 2M-transition integrated runs. |
| SCIENTIFIC-RELEASE | OFFLINE | Owner authorization and frozen design for 20M multi-seed GPU campaign. |
| LIVE-CONTRACT | PRODUCTION | Owner approval required to enable live broker connectivity beyond paper/mock mode. |
| PRODUCTION-CONTROL-PLANE | PRODUCTION | Owner approval for PostgreSQL/Alembic production control-plane deployment. |
| OPERABILITY | PRODUCTION | Owner approval for production telemetry/alerting deployment. |
| FINAL-PRODUCT-APPLICATION | PRODUCT | Owner approval for product stage UI/API deployment. |
