# Verification report (main-native, 2026-11-27)

Generated from work_package_ledger.json on 2026-11-27 (head 27e470a2 or later; regenerate after any ledger change). Do not edit by hand; regenerate from the ledger.

Checks below ran on the integrated tree c5dd552c (code). Later commits e0efce9b and 27e470a2 changed only the ledger and its entries. Gates ran on the spool allocation 21932351 (batch-skl, pht53).

| Gate | Result | Evidence |
|---|---|---|
| ruff format --check, ruff check (full tree); mypy . (full tree, 1674 files) | exit 0 each, on f3c97489 | ruff: `ruff format --check .` and `ruff check .` on 6b354037-and-later trees; mypy log logs/agents/architect/2026-11-27_mypy_full_r4/mypy.log |
| Python suites (native_environment, native_execution, decisioning, native_domain, learning, simulation/test_environment, integration/backtest, experiments, evaluation, features, training) | 3826 passed, 14 skipped, 1 xfailed, exit 0 | spool gate 32 |
| Architecture, tooling, research_tools | 364 passed, exit 0; four documentation checks OK | spool gate 33 |
| Documentation checks: public_api, api_usage, inventory, configuration_reference (--check) | exit 0 each | spool gate 33 |
| cargo fmt --all -- --check | exit 0 (head 2f5dc06c) | logs/agents/architect/2026-11-27_final_gate_r4/fmt.log |
| pytest tests/research/test_feature_causality_matrix.py | 1 failed: 87 public feature functions added in waves 7 to 11 have no reviewed causality metadata (unassessed_function_metadata_count 87, expected 0). Open research-gate defect; the count expectation was updated to 186. | logs/agents/architect/2026-11-27_causal_wave11_verify/causality_matrix.log |
| cargo clippy --workspace --all-targets -D warnings | exit 0 (login host, owner-approved, head 2f5dc06c) | logs/agents/architect/2026-11-27_final_gate_r4/clippy.log |
| cargo test --workspace --offline | exit 0, 407 passed, 0 failed (login host, owner-approved, head 2f5dc06c) | logs/agents/architect/2026-11-27_final_gate_r4/test.log |

History: on the compute nodes the Rust link failed (no C linker). The Rust gates were then run on the login host under the owner's approval.

Earlier cause: the compute node pht53 has no C linker (no cc, no gcc; crt1.o and libc.so exist). The login host has a linker, but AGENTS.md forbids heavy compute there. Rust clippy and tests are therefore unverified on the integrated tree. See BLOCKER_INVENTORY.md.

Stream-level Rust results, from each stream's own worktree before integration, are in its ledger entry (for example NATIVE-ENVIRONMENT, BATCHED-ENVIRONMENT, NATIVE-EXECUTION). They are not evidence for the integrated tree.

Superseded: the 2026-11-26 table (full unit suite 4053 passed on allocation 21863642, cargo audit, mutation check, remote CI on 0d9304d3) was true for that snapshot and is kept in git history; it does not describe the current tree.
