# Native modernization plan: working notes

This folder holds the architecture plan and tracking artifacts for the `main-native` branch.

- Branch: `main-native` (synchronized with `origin/main` at `60feddce`, head `24528233`+).
- Plan: [ARCHITECTURE_MODERNIZATION_PLAN.md](ARCHITECTURE_MODERNIZATION_PLAN.md).
- Target stack: [TARGET_STACK.md](TARGET_STACK.md).
- Work-package ledger: [work_package_ledger.json](work_package_ledger.json) (**22 accepted, 13 partial, 0 blocked**).
- Reports: [reports/FINAL_REPORT.md](reports/FINAL_REPORT.md), [reports/BLOCKER_INVENTORY.md](reports/BLOCKER_INVENTORY.md), [reports/VERIFICATION_REPORT.md](reports/VERIFICATION_REPORT.md), [reports/BENCHMARK_COMPARISON.md](reports/BENCHMARK_COMPARISON.md).

## Current Status (Post-Sync & Finalization)

- **Rust workspace (`native/`)**: 6 crates built and verified (`qrl-domain`, `qrl-decisioning`, `qrl-execution`,
  `qrl-environment`, `qrl-broker-f64`, `qrl-native`). Zero repository-owned `unsafe` (`unsafe_code = "forbid"`).
  `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and
  `cargo doc --workspace --no-deps` with `-D warnings` all pass.
- **Native Python facade (`simulation/environment/native_facade.py`, `native_environment_builder.py`)**:
  Full step-level parity with `main` execution, intrabar OHLC extreme breach, post-window protective tick exits,
  tick entry/exit slippage caps, M1/unswept stop menus, `max_room_risk_frac`, `reset_start_mode="random_session"`,
  and observation `seq` projection; `trade_pattern_filter` and unknown reset modes are refused by name.
- **Pre-2026 Data & Engine Validation (`pht4`)**: `DATA-SCHEMAS` (US100 56,245,046 rows, US500 16,784,324 rows,
  0 unexplained), `DATA-INGESTION` (1,234,015/1,234,015 rows), `FEATURE-KERNELS` (Polars ~2.1x Pandas),
  `ENGINE-REUSE-TRIAL` (390/390 identical steps vs NautilusTrader `2.0.0rc6`), and `RESEARCH-STATISTICS`
  independent review all accepted.
- **Benchmarks (`pht7`)**: `35,836.0` vs `3,063.7` steps/s single-env (`11.70x`, 0 cent diffs); `156,447.4` agg
  steps/s at 16 batched lanes; Polars `4.62 ms` / DuckDB `5.87 ms` vs Pandas `18.46 ms` on 100k Parquet rows.
- **Remaining gated items**: aarch64 GH200 wheel build + online checks, GPU learner/2M/20M benchmark runs,
  captured broker execution report, production campaign manifests, and live-broker/UI/control-plane activation.
