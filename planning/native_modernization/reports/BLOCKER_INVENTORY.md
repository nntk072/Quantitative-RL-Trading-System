# Blocker inventory (main-native)

Generated from work_package_ledger.json on head 24528233 (132 commits ahead of origin/main).
Do not edit by hand; regenerate with generate_reports.py.

Packages: 35. accepted 22, partial 13, active 0, blocked 0, rejected_with_evidence 0, not_applicable_with_evidence 0.

Every package that is not accepted, with its exact remaining need from the ledger.

## partial

| Package | Gate | Remaining need (authorization_or_resource) |
|---|---|---|
| PERFORMANCE-BASELINE | BENCH | GPU benchmark allocation for full learner/PPO throughput baseline. |
| NATIVE-TOOLCHAIN | OFFLINE | Slurm CPU allocation on a GH200 aarch64 node for the aarch64 wheel build. |
| NATIVE-EXECUTION | OFFLINE | Captured broker execution report export for real-latency stress comparison. |
| NATIVE-ENVIRONMENT | OFFLINE/BENCH | Optional porting of remaining named refusal (trade_pattern_filter). |
| LEARNER-OPTIMIZATION | OFFLINE/BENCH | GPU allocation and profiling before enabling conditional CUDA graphs or torch.compile. |
| RESOURCE-RUNTIME | OFFLINE/BENCH | GH200 interactive allocation for online O1-O3 GPU runtime checks. |
| EVIDENCE-GENERATION | OFFLINE | Production qrl.evidence_manifest.v1 manifests from an owner-named training campaign. |
| INTEGRATED-BENCHMARK | BENCH | GPU benchmark allocation and owner approval for 2M-transition integrated runs. |
| SCIENTIFIC-RELEASE | OFFLINE | Owner authorization and frozen design for 20M multi-seed GPU campaign. |
| LIVE-CONTRACT | PRODUCTION | Owner approval required to enable live broker connectivity beyond paper/mock mode. |
| PRODUCTION-CONTROL-PLANE | PRODUCTION | Owner approval for PostgreSQL/Alembic production control-plane deployment. |
| OPERABILITY | PRODUCTION | Owner approval for production telemetry/alerting deployment. |
| FINAL-PRODUCT-APPLICATION | PRODUCT | Owner approval for product stage UI/API deployment. |
