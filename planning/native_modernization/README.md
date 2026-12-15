# Native modernization plan: working notes

This folder holds the architecture plan and tracking artifacts for the `main-native` branch.

- Branch: `main-native` (synchronized with `origin/main` at `60feddce` via PR #60).
- Plan: [ARCHITECTURE_MODERNIZATION_PLAN.md](ARCHITECTURE_MODERNIZATION_PLAN.md).
- Target stack: [TARGET_STACK.md](TARGET_STACK.md).
- Work-package ledger: [work_package_ledger.json](work_package_ledger.json). Statuses: pending, active, blocked,
  accepted, rejected_with_evidence, not_applicable_with_evidence. Only executed tests and evidence may move a
  package to accepted.
- BASELINE-AUDIT inventory: [baseline_audit/baseline_inventory.json](baseline_audit/baseline_inventory.json).

## Current Status (Post-Sync with `origin/main` `60feddce`)

- **Rust workspace (`native/`)**: 6 crates built and verified (`qrl-domain`, `qrl-decisioning`, `qrl-execution`,
  `qrl-environment`, `qrl-broker-f64`, `qrl-native`). Zero repository-owned `unsafe` (`unsafe_code = "forbid"`).
  `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and
  `cargo doc --workspace --no-deps` with `-D warnings` all pass.
- **Native Python facade (`simulation/environment/native_facade.py`, `native_environment_builder.py`)**:
  Full step-level parity with `main` execution, intrabar OHLC extreme breach, post-window protective tick exits,
  tick entry/exit slippage caps, M1/unswept stop menus, and observation `seq` projection; unsupported `main`
  features (`trade_pattern_filter`, `max_room_risk_frac`, non-sequential `reset_start_mode_*`) are refused by name.
- **Data & analytical layer (`market_data/`, `evaluation/ledger/`)**: Polars/PyArrow schemas, partitioned Parquet
  bar storage, DuckDB SQL views, tick/timeframe reconciliation, and retained episode ledger storage/reanalysis
  are implemented and verified.
- **Verification**: Full test suite (`11,866+` tests), Ruff, full-tree Mypy, docs/catalog checks, and hosted CI
  all pass. Single-env bar-mode throughput benchmark measured `60,945.8` vs `2,861.0` steps/s (`21.30x`).
- **Remaining / deferred**: aarch64 GH200 wheel build, live Rust/Tokio networking (mock/paper only until owner
  approval), conditional GPU kernel optimizations (`torch.compile` / CUDA graphs) gated on profiling, and
  optional UI/control-plane layers.
