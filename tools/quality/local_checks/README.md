# Local quality engineering

This opt-in infrastructure extends, but does not replace, the repository's
existing required gates. New measurements are advisory by default. It never
automatically runs training, uploads source or findings, promotes coverage
baselines, modifies the primary lock, or installs an optional analyzer.

Use the existing matched architecture Python environment. For example:

```bash
QRL_PYTHON=.venv-x86/bin/python ./tools/check local-quality doctor
./tools/check local-quality --help
./tools/check local-quality inventory
./tools/check local-quality repo-audit
./tools/check local-quality debt
./tools/check local-quality coverage --test tests/unit/decisioning
./tools/check local-quality --timeout 900 coverage --full --workers 4 --base main
./tools/check local-quality coverage-diff /path/to/coverage.json --base main
./tools/check local-quality baseline-candidate /path/to/full/manifest.json --ref main
./tools/check local-quality impacted /path/to/full/manifest.json --base main
./tools/check local-quality exclusions --base main
./tools/check local-quality static --profile fast
./tools/check local-quality static --profile deep
./tools/check local-quality static --profile security
./tools/check local-quality static --profile infrastructure
./tools/check local-quality sbom
./tools/check local-quality --timeout 1800 coverity
./tools/check local-quality --timeout 1800 codeql
./tools/check local-quality import-findings codeql /path/to/results.sarif
./tools/check local-quality --timeout 600 mutation --scope risk --test tests/unit/trading
./tools/check local-quality properties --target risk --profile dev
./tools/check local-quality fuzz --target ticks --seconds 10
./tools/check local-quality semantic
./tools/check local-quality semantic --run --domain trading
./tools/check local-quality semantic --manifest /path/to/semantic/manifest.json
./tools/check local-quality product-parity frame-bundle
./tools/check local-quality product-parity ppo-math
./tools/check local-quality differential reference.json candidate.json --fields tolerances.json
./tools/check local-quality test-inventory --path tests/unit/decisioning
./tools/check local-quality test-shards --path tests/unit/decisioning --count 4 --workers 2
./tools/check local-quality native
./tools/check local-quality environment analyzers plan
./tools/check local-quality --timeout 1200 environment analyzers resolve
./tools/check local-quality --timeout 1200 environment analyzers sync
./tools/check local-quality environment cpu plan
./tools/check local-quality cache --profile gpu
./tools/check local-quality dashboard
./tools/check local-quality dashboard --parquet
./tools/check local-quality verify /path/to/manifest.json
```

The new command defaults to no package sync. Set QRL_PYTHON to a suitable
environment or use the existing uv environment. On Triton follow the canonical
resource and Slurm rules; do not run heavyweight checks on login nodes.

Policy: `policy.json` controls new actions (off/advisory/blocking). Existing
coverage floors and all required CI commands stay untouched. Exit 0 means
successful execution, advisory findings, disabled or not applicable; exit 1
means blocking findings; a scope-limited audit returns zero only in advisory
mode and retains its unassessed inventory. Exit 2 means incomplete, unavailable, invalid or
failed execution. Read the explicit manifest status. A timed-out analyzer is
not a clean scan. `--timeout` bounds each external process, not the sum.

Evidence: every command writes an isolated run directory under
`outputs/quality-local/`, with SHA-256 manifests, source/lock identity, raw logs,
JSON, SARIF where supported and test receipts. Keep raw reports local;
third-party analyzers may query external services. The dashboard renders
actual results, not zeros for missing metrics. Optional DuckDB/Parquet requires
the selected Python environment to have DuckDB. The analyzer venv may be
selected via QRL_ANALYZER_BIN for executable tools. Atheris needs to be
installed into a compatible product Python environment; do not silently mix
incompatible ABI/site-packages.

Coverage: selected tests never establish a complete product baseline. Full
collection combines raw coverage from the existing unit and integration
profiles, reconciles test inventories and per-phase receipts, and validates
executable product source inventory. Changed branch arcs are not MC/DC.
Baseline candidates require a clean complete measurement at an explicitly
trusted local Git ref; they never promote the baseline. Local hash integrity
is not remote authenticity. Impact selection combines historical test
contexts and static reverse imports. Dynamic imports, unknown paths, stale
evidence and shared fixtures require full validation. Impacted tests never
replace the required full gate. Exclusion changes require explicit review.

Static: Coverity needs a licensed installed kit (coverity, cov-analyze,
cov-format-errors, cov-manage-emit), and CodeQL needs an eligible installed
CLI and query packs. Neither adapter uploads or submits reports. Tool versions
and native report schemas differ; unsupported formats produce explicit
errors. Coverity capture lists are retained; check installed version and
language capabilities. Security tooling may need local vulnerability databases.
No credentials are stored. Domain Semgrep rules are review leads, not proof
of causal leakage or invalid finance.

Mutation: clean committed tree required. The adapter creates a detached
worktree inside ignored output storage; it never mutates the active checkout.
Configured scope reuses existing mutmut settings; named expanded scopes
require explicit test selectors. Raw stats and mutant details remain visible.
Timeouts and untested mutants are not kills. Remove retained worktrees
explicitly after reviewing evidence.

Scientific: the semantic registry covers the current product families and
actual test paths. Mapping does not mean execution. CPU fakes are not CUDA
hardware evidence. Native/GPU/ROCm and future-language checks activate only
on applicable components or explicit targets. Product parity uses the
existing authoritative frame/bundle, Gym/transition, backtest, rollout and
PPO math tests. Hypothesis and Atheris exercise independent product oracles
on bounded synthetic inputs. Expensive campaigns, historical debt remediation
and training benchmarks are outside this infrastructure campaign.

Dependencies: analyzer, CPU and GPU profiles resolve in ignored directories.
The GPU profile copies the original lock; the CPU profile switches to the
existing CPU index and checks accelerator and non-accelerator drift. Resolve
and sync are explicit network-capable operations; the primary runtime
environment and lock remain unchanged. Optional native tools require an
existing build configuration, actual instrumentation and local toolchain.

## Hosted advisory groups

Every push and pull-request opening, synchronization, reopening or readiness
event runs independent bounded advisory groups. Manual dispatch is also
supported. Fail-fast is disabled; advisory execution failures remain visible
but do not enter the existing required ci-success dependency chain.

| Group | Hosted scope |
| --- | --- |
| Infrastructure | Quality infrastructure regression tests, workflow and shell/container/SQL analysis |
| Static analysis | Bandit and Semgrep; required CI already runs Ruff and Mypy |
| Technical debt | Debt inventory, Vulture, Radon and Xenon |
| Security | Pip-audit, OSV, Trivy, Gitleaks, Checkov |
| Scientific parity | CPU scenarios, independent oracles and five parity contracts |
| Property testing | Six product oracles, dev budget (12 generated examples per target) |
| Fuzzing | Six independent Atheris targets, 10 seconds per target |
| Mutation | One bounded account-limits scope, not all nine scopes |
| Native | Inventory and applicable Rust/C++/SQL/web checks |
| Environment | Tool and dependency profile inventory, cache and dashboard |
| Performance evidence | Controlled comparator regression fixture, not real benchmarking |
| Coverity | Conditional licensed analyzer; unavailable is explicit |
| CodeQL | Hosted Python scan, no upload to code scanning |
| Coverage | Reuse the required CI artifact, verify source identity and exclusions |
| Consolidated report | Reconcile expected group receipts and evidence |

Full mutation scopes, longer property/fuzz campaigns, actual GPU/native
instrumentation, licensed Coverity execution and real performance benchmarks
remain local. See [local campaign](LOCAL_CAMPAIGN.md). Required CI already
performs ordinary lint, typing, unit/integration, architecture and security
gates; avoid unnecessary duplication except where an advisory measurement
requires distinct evidence. The hosted profile never certifies the full local
campaign. An execution error is not an advisory finding or a clean scan.

The PyPI audit explicitly distinguishes the installed editable project and
the exact locked CUDA PyTorch wheel from PyPI-indexed dependencies. If the
PyPI service skips one of those exact locked versions, the tool reports
`scope_limited` and records the unassessed package and version. Any unknown
or mismatched skip remains incomplete. This is not evidence that the
non-PyPI wheel is vulnerability-free; OSV and Trivy provide complementary
checks, not a guarantee of complete vulnerability coverage.

Semantic execution now collects the unfiltered selector inventory before the
bounded CPU run and reconciles every expected parameterized case against its
receipt. Filtered cases remain unexecuted; older manifests without that inventory
cannot certify a full scenario. The hosted report includes the reconciled counts.
Previously verified mutation jobs assessed risk sizing, walk-forward splitting
and bootstrap metrics, with explicit unmutated baseline tests. These are bounded
scopes, not repository-wide mutation adequacy. Hosted property testing uses the dev budget; the local deep campaign uses the nightly budget.

Static analysis now records intended and natively reported assessed inventories
separately. Exact inventories are available for supported Bandit, Semgrep and
Radon reports; other tools retain an explicit unverified inventory status.
A completed scan is not proof of complete source assessment. Tool version
probes and known configuration digests qualify historical comparisons.
Normalized finding identities version 2 use source-content anchors where
available. Compare two verified static manifests with:

```bash
./tools/check local-quality findings-diff /path/to/before/manifest.json /path/to/after/manifest.json
```

Comparisons refuse legacy or ambiguous identities, partial scope, missing
version probes, and changed assessment inventories. Unassessed findings are
never reported as resolved.

The hosted coverage producer now attaches a same-run provenance record
(repository, run, checked-out commit/tree, lock/config digest and report hash).
The advisory consumer validates it and independently checks the executable
product statement inventory against coverage.py. An unavailable or mismatched
provenance record cannot certify complete imported coverage. A status-only
`advisory-coverage` artifact is published alongside the required coverage report.

CPU semantic campaigns hide accelerator devices. Hardware-marked cases are
excluded from a CPU scenario only when explicitly mapped to separate CUDA or
ROCm requirements. The local CPU campaign can include the previously slow-marked seed replay test. `semantic --platform cuda --run` and
`semantic --platform rocm --run` require actual matching hardware and a device
smoke computation; their evidence stays platform-specific. Unsupported BF16
and broader unmapped graph/precision requirements remain visible.

The local bounded mutation campaign additionally covers transaction costs,
timeframe alignment, artifact identity, configuration hashing and action-mask
validation. All product families have named local mutation scopes; expanded
scopes still require explicit relevant test selections and resource budgets.

Hosted consolidation verifies each group manifest, run/head/checkout identity, exact check receipts and action counts. Missing, duplicate or incomplete reports fail the advisory report; a missing licensed Coverity tool is explicitly unavailable, not a successful scan. Coverage has a separate same-run provenance report in the existing required CI workflow.

## Hosted environment provisioning

All hosted Python jobs use the common `.github/actions/qrl-environment`
composite action. It pins Python 3.12 and uv 0.12.17, separates bootstrap,
minimal, dev, docs and mutation profiles, and restores downloaded dependency
packages using a key bound to the authoritative lock and project configuration.
Cache pruning is disabled for this wheel cache: pruning previously discarded
large prebuilt accelerator wheels. A seed step primes the complete locked
extras cache before dependent jobs start; a cache miss or unavailable seed
falls back to a normal frozen synchronization. Static analysis and conditional
Coverity use a lightweight Python interpreter, not the product environment.
Optional analyzer downloads have a separate per-group cache. Each job still
creates its own isolated environment when needed; the primary lock and all
required checks remain unchanged. The prepare-dependencies job is provisioning,
not an additional advisory quality domain. Push and PR events remain independent
because the checked-out merge tree can differ from the pushed head.

The positive and negative scanner controls and their product-oracle mappings
are listed in [DETECTOR_CONTROLS.md](DETECTOR_CONTROLS.md).

## Required language checks

The hosted `language-quality` job runs ShellCheck and shfmt on maintained shell scripts,
YAML duplicate-key and syntax checks, Actionlint and the GitHub workflow schema,
Hadolint on Dockerfiles, and SQLFluff's PostgreSQL structural rules on migrations.
The analyzer versions and binary checksums are pinned in `.github/workflows/ci.yml`.
Run the same checks with `./tools/check language-quality` after installing the
listed tools and putting them on `PATH`. The detector controls must reject their
invalid fixtures.

Studio runs ESLint and TypeScript checks, Stylelint on its source CSS, and
HTML-Validate on its entry document. The Windows job runs PSScriptAnalyzer on the
launcher. The browser job compares chart control snapshots in dark and light
themes and exercises panel docking, chart interactions and responsive layouts.
Snapshot updates require reviewing the resulting images. To regenerate them in
a local browser fixture, set `QRL_UPDATE_VISUAL_BASELINE=1` when running
`python -m tools.studio_browser_workflow --output <directory> --playwright-module <module>`.

The required Python compatibility matrix runs focused contracts on 3.12 and
3.13. The full product CI remains on 3.12. PostgreSQL integration uses a
disposable PostgreSQL 16 service and rejects skipped database, restore and
paper-scenario tests. Never point the restore tests at a persistent database.
The Rust gate also runs doctests and checks each feature without defaults.

Studio's Node coverage thresholds apply to the explicitly listed chart,
settings, workspace and localization modules in `test:coverage`. Rendered
components are exercised by browser workflows. Run `npm run test:coverage`
from `qrl/studio/frontend` with Node 24.24.0. The browser compatibility job
checks portable interactions in Chromium, Firefox and WebKit. Install
Playwright 1.66.1 and its browser dependencies to reproduce it with
`python -m tools.studio_browser_workflow --engine <engine> --output <directory> --playwright-module <module>`.

### Upstream CI references

The [NautilusTrader test workflow](https://github.com/nautechsystems/nautilus_trader/blob/develop/.github/workflows/test.yml)
uses Python-version matrices and a PostgreSQL service with a readiness check.
The [Arrow Python workflow](https://github.com/apache/arrow/blob/main/.github/workflows/python.yml)
separates environment and platform combinations. The
[Lean syntax workflow](https://github.com/QuantConnect/Lean/blob/master/.github/workflows/syntax-tests.yml)
runs language-specific type checks. QRL applies these patterns to its supported
Python versions, disposable PostgreSQL service, and language-specific gates.
