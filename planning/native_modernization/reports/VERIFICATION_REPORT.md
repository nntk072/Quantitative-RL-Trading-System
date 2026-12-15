# Verification report (`main-native`, 2026-12-15)

Checks run, with exact observed results on `main-native` (`24528233`) and `feat/cpu-wp-closure`. Nothing here is inferred.

| Check | Where | Result |
|---|---|---|
| Full repository pytest suite (PR #60) | `pht2` (job `22311441`, 16 CPUs) | **11,866 passed, 0 failed, 0 errors, 50 skipped, 3 xfailed** |
| Subsystem suite (15 WP domains, PR #61) | `pht7` (job `22322688`, 16 CPUs) | **9,170 passed**, 33 skipped, 1 xfailed; 2,964 scoped final gate passed |
| Native `max_room_risk_frac` & `random_session` parity + refusals | `pht4` (job `22324108`) | **42 passed, 0 failed** (`1.06s`) |
| `DATA-SCHEMAS`: Pre-2026 tick reconciliation (US100 + US500) | `pht4` (`build_tick_reconciliation.py`, `< 2026.01.01`) | **US100: 56,245,046 rows**; **US500: 16,784,324 rows** (both `0` quarantined, `0` unexplained, `reconciles=True`, `parquet_round_trip=True`) |
| `DATA-INGESTION`: Pre-2026 CSV-to-Parquet parity | `pht4` (`build_ingestion_parity.py`, `training` dataset) | **1,234,015 returned == 1,234,015 written rows** (`9.831s`, `650.25 MB` peak RSS) |
| `FEATURE-KERNELS`: Pre-2026 Polars rolling parity | `pht4` (`US100` `351,432` rows, `US500` `349,973` rows, `w=5,20,60`) | `0.0`–`9.1e-13` `mean`/`min`/`max` err; `<= 3.74e-5` `std` err |
| `ENGINE-REUSE-TRIAL`: Nautilus `2.0.0rc6` parity | `pht4` (all 8 spike scenarios) | **390/390 steps identical** (`0` field mismatches) |
| `RESEARCH-STATISTICS`: Independent review | `independent_reviewer` subagent (read-only) | **PASS** (`0` blockers; `20261215_research_statistics_review.md`) |
| Rust workspace checks | `pht7` / `pht4`, `cargo fmt/clippy/test/doc` | **Exit 0** across all 6 crates (`0` repo `unsafe`) |

Still GH200/GPU/external-data/owner-gated (13 `partial` WPs in `BLOCKER_INVENTORY.md`): `aarch64` GH200 wheel + online checks, GPU learner / 2M / 20M runs, captured live MT5 execution report, production run manifests, and owner approval for live-broker / UI / control-plane activation.
