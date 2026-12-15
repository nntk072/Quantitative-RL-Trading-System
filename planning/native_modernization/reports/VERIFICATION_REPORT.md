# Verification report (`main-native`, 2026-12-15)

Checks run, with exact observed results on head `73755edd` (post-PR-#60 `main-native`, synced with `origin/main` `60feddce`) and the `feat/finalize-native-modernization` additions (`max_room_risk_frac` port + parity test). Nothing here is inferred.

| Check | Where | Result |
|---|---|---|
| Full repository pytest suite (PR #60 final tree) | `pht2` (job `22311441`, 16 CPUs), `pytest -q -p no:cacheprovider -n 16 tests` | **11,866 passed, 0 failed, 0 errors, 50 skipped, 3 xfailed** (`wp6_final_tree_pytest.log`) |
| Subsystem suite (15 WP domains) | `pht7` (job `22322688`, 16 CPUs), `pytest -q -p no:cacheprovider -n 16 ...` | **9,170 passed**, 33 skipped, 1 xfailed (`subsystem_pytest.log`; 2 items fixed & re-verified below) |
| Native `max_room_risk_frac`, refusal & builder suite | `pht7` (`qrl-nat-fin`), `pytest -q tests/unit/native_environment/test_step_parity_production_bar_mode.py tests/unit/simulation/test_native_facade_refusal.py tests/unit/simulation/test_environment/test_native_environment_builder.py` | **38 passed, 0 failed** (`0.73s`) |
| Rust workspace checks | `pht7`, `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | **Exit 0** across all 6 crates (`qrl-domain`, `qrl-decisioning`, `qrl-execution`, `qrl-environment`, `qrl-broker-f64`, `qrl-native`); 0 repo `unsafe` |
| Native Python extension build (`x86_64`) | `pht7`, `cargo build --release -p qrl-native` -> `.venv-x86/.../qrl_native.cpython-312-x86_64-linux-gnu.so` | **Exit 0**; direct import verified |
| GitHub Hosted CI (PR #60) | GitHub Actions (`bee995a0`) | **77/77 passed** (`CI` 46/46, `Advisory quality` 30/30, `GitGuardian` 1/1) |

Still hardware/data/owner-gated (see `BLOCKER_INVENTORY.md`): `aarch64` GH200 wheel build, GPU learner/2M/20M benchmark runs, full 56M-row pre-2026 CSV/tick dataset reconciliation, independent review of final research campaign, and live-broker activation beyond paper/mock mode.
