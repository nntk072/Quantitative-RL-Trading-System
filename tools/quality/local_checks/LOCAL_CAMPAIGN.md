# Local quality campaign

Run from a clean checkout of the authorized feature branch. Previously existing
mandatory CI checks and coverage thresholds remain unchanged; the required Rust
quality job is included in the required CI aggregate. Other new quality groups remain bounded
advisory checks, and exhaustive execution stays local. Do not dispatch heavy
GitHub campaigns. See README.md for the hosted group inventory and budget.

## Preparation (network access only if needed)

Use the existing matched Python environment; set QRL_PYTHON to its executable.
Install the optional analyzer tools into an isolated environment, and Atheris
and mutmut into a compatible product environment. Use the existing locked dev
and mutation extras. Provision CodeQL query packs, licensed Coverity and cached
OSV/Trivy vulnerability databases where applicable. Do not alter the runtime
lock. Air-gapped pip-audit cannot query live vulnerability services; record
unavailable or stale databases, not clean results. Use Slurm allocations for
heavy HPC work, never login nodes.

## Execute locally

Run each command independently, preserve exit codes and manifests, and continue
unrelated groups after a failure. Set worker counts to measured CPU affinity and
RAM capacity. Avoid overlapping full coverage, mutation and large GPU jobs
unless resources are explicitly partitioned.

```bash
q() { ./tools/check local-quality "$@"; }
q doctor --versions
q inventory
q repo-audit
q debt
q --timeout 1800 static ruff mypy bandit semgrep
q --timeout 1800 static vulture radon xenon
q --timeout 1800 static actionlint shellcheck hadolint sqlfluff
q --timeout 1800 static pip-audit gitleaks osv-scanner trivy checkov
q sbom
q --timeout 1800 codeql
q --timeout 1800 coverity
q --timeout 7200 coverage --full --workers 4 --base main
q exclusions --base main
q semantic
q --timeout 1800 semantic --run --include-slow
for pair in frame-bundle gym-transition backtest rollout-buffer ppo-math; do
    q --timeout 1800 product-parity "$pair"
done
q --timeout 1800 properties --target all --profile nightly
for target in risk actions ticks chronology accounting provenance; do
    q --timeout 900 fuzz --target "$target" --seconds 300
done
q native
q native rust fmt
q native cpp cppcheck
q native sql lint
q native web lint
for profile in cpu gpu analyzers; do
    q environment "$profile" plan
done
q cache --profile gpu
```

On actual matching accelerator hardware, separately execute
`q --timeout 1800 semantic --platform cuda --run` or
`q --timeout 1800 semantic --platform rocm --run`. Missing hardware,
unsupported precision and unmapped requirements remain outstanding.

## Mutation campaign

Use the clean committed tree; detached worktrees are retained for review.
Run the nine previously exercised scopes with explicit test selection:

```bash
q --timeout 3600 mutation --scope account-limits --test tests/unit/trading/test_semantic_oracle_limits_sizing.py --children 4
q --timeout 3600 mutation --scope risk-sizing --test tests/unit/trading/test_semantic_oracle_limits_sizing.py --children 4
q --timeout 3600 mutation --scope walkforward --test tests/unit/market_data/test_walkforward_properties.py --test tests/unit/market_data/test_walkforward.py --children 4
q --timeout 3600 mutation --scope bootstrap --test tests/unit/evaluation/test_bootstrap_edge_cases.py --children 4
q --timeout 3600 mutation --scope costs --test tests/unit/trading/test_cost_model.py --children 4
q --timeout 3600 mutation --scope alignment --test tests/unit/features/test_alignment_properties.py --children 4
q --timeout 3600 mutation --scope artifact-identity --test tests/unit/artifacts/test_artifact_lifecycle.py --children 4
q --timeout 3600 mutation --scope config-hashing --test tests/unit/configuration/test_configuration_helpers.py --children 4
q --timeout 3600 mutation --scope host-mask --test tests/unit/learning/test_host_mask_check.py --children 4
```

Expand by named product scopes from mutation_campaign.py, selecting actual
relevant tests for each. Validate the unmutated baseline. Never count
timeouts, skipped or untested mutants as kills. Inspect retained worktrees
before explicit cleanup.

## Review and certification

Run the existing required checks locally with ./tools/check full where
applicable. Compare source-identified coverage and static manifests using
coverage-diff, impacted, baseline-candidate and findings-diff as appropriate.
Do not promote baselines without approval. Compare real benchmark evidence
using performance BEFORE AFTER --metrics METRICS.json; no training experiment
is required merely to validate the comparison engine. Use test-inventory and
test-shards for resource-aware targeted testing. Run dashboard (optionally
--parquet) and verify each relevant manifest with verify MANIFEST.

Run infrastructure tests in tests/unit/tooling/test_local_quality_impact.py,
test_local_quality_normalization.py and test_local_quality_product_oracles.py.
Audit all A–P requirements: traceability, execution semantics, scope, integrity,
detector positive/negative fixtures, scientific reconciliation, resources,
historical comparisons, documentation and compatibility. Record actual source
SHA, commands, outcomes, artifact paths and blocked or unimplemented items.
Do not claim completion merely from green CI. Fix infrastructure errors,
not all historical product findings. Keep raw reports local. No merge or
main push without owner permission.

## Required Rust CI contract

The required `rust-quality` job runs on every push and pull request. A Python-only
checkout reports Rust as not applicable. If any Rust source or manifest is added,
the gate requires a root Cargo workspace, tracked `Cargo.lock`, exact pinned
`rust-toolchain.toml` (or dated toolchain file), and `deny.toml` policy. It then
runs workspace format, Clippy with warnings denied, build, tests, docs with
warnings denied, cargo-audit, and cargo-deny. This gives Rust code a required
baseline without reporting an absent language as a successful analysis.
The CodeQL job switches to Python and Rust autobuild when the workspace
is present.

The conditional local native adapter also exposes Miri, coverage, mutation, and
fuzzing. Those need a real crate and target-specific budgets before they can be
execution-certified; GPU and timing benchmarks remain outside this plan run.
