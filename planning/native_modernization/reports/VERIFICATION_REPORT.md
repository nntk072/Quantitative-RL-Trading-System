# Verification report (main-native, 2026-11-27)

## Current head 2f3daa12 (2026-12-02)

Checks run on this head. Logs are in `logs/agents/architect/2026-12-02_goal/`.

| Check | Result | Evidence |
|---|---|---|
| cargo fmt --all -- --check | exit 0 | `logs/agents/architect/2026-12-02_goal/cargo_fmt.log` |
| pytest tests/unit/experiments/test_task_{graph,state,commit,controller,dispatch}.py | exit 0, 55 passed | `logs/agents/architect/2026-12-02_goal/execution_dag_pytest.log` |
| pytest tests/unit/artifacts, test_result_manifest_verifier.py, test_eval_run_provenance.py | exit 0, 197 passed | `logs/agents/architect/2026-12-02_goal/artifact_store_pytest.log` |
| documentation public_api, api_usage, inventory (--check) | exit 0 each | `logs/agents/architect/2026-12-02_goal/docs_public_api.log`, `docs_api_usage.log`, `docs_inventory.log` |
| cargo clippy --workspace --all-targets --offline -- -D warnings | exit 0 | `logs/agents/architect/2026-12-02_goal/cargo_clippy.log` |
| cargo test --workspace --offline | exit 0, 419 passed, 0 failed | `logs/agents/architect/2026-12-02_goal/cargo_test.log` |

Committed-tree check (2026-12-02): the committed tree at HEAD 2f3daa12 was exported with `git archive` to a scratch directory, and the same gates were run there. cargo fmt --check exit 0; cargo clippy --workspace --all-targets -D warnings exit 0; cargo test --workspace --offline exit 0, 419 passed, 0 failed. Logs: `logs/agents/architect/2026-12-02_goal/cargo_clippy_committed_head.log`, `cargo_test_committed_head.log`. These results are the evidence for the committed tree; the working-tree caveat below applies only to the working-tree runs.

Caveat: the two Rust gate rows above ran on the working tree, which has 83 uncommitted changes under native/ (53 deleted, 30 modified, including native/decisioning/Cargo.toml dependency lines and fixtures). They are not evidence for the committed 2f3daa12 tree until those changes are reviewed and committed or reverted.

Run on the login host under the owner's earlier approval for Rust gates (see History below). Not run on 2f3daa12: the full Python suite. The 54ff4183 rows below are kept as history and are not evidence for 2f3daa12.


Generated from work_package_ledger.json on 2026-11-27 (head 27e470a2 or later; regenerate after any ledger change). Do not edit by hand; regenerate from the ledger.

Checks below ran on the integrated tree c5dd552c (code). Later commits e0efce9b and 27e470a2 changed only the ledger and its entries. Gates ran on the spool allocation 21932351 (batch-skl, pht53).

| Gate | Result | Evidence |
|---|---|---|
| ruff format --check, ruff check (full tree); mypy . (full tree, 1674 files) | exit 0 each, on f3c97489 | ruff: `ruff format --check .` and `ruff check .` on 6b354037-and-later trees; mypy log logs/agents/architect/2026-11-27_mypy_full_r4/mypy.log |
| Python suites (native_environment, native_execution, decisioning, native_domain, learning, simulation/test_environment, integration/backtest, experiments, evaluation, features, training) | 3826 passed, 14 skipped, 1 xfailed, exit 0 | spool gate 32 |
| Architecture, tooling, research_tools | 364 passed, exit 0; four documentation checks OK | spool gate 33 |
| Documentation checks: public_api, api_usage, inventory, configuration_reference (--check) | exit 0 each | spool gate 33 |
| cargo fmt --all -- --check | exit 0 (integrated head 54ff4183) | logs/agents/architect/2026-11-28_final_gate_main/fmt.log |
| pytest tests/research/test_feature_causality_matrix.py | 2 passed, exit 0. The 90 public functions added in waves 7 to 13 are reviewed at source level only (evidence_status source_reviewed_only; no fixture claimed). | logs/agents/architect/2026-11-27_causal_wave11_verify/causality_matrix.log |
| cargo clippy --workspace --all-targets -D warnings | exit 0 (login host, owner-approved, integrated head 54ff4183) | logs/agents/architect/2026-11-28_final_gate_main/clippy.log |
| cargo test --workspace --offline | exit 0, 419 passed, 0 failed (login host, owner-approved, integrated head 54ff4183) | logs/agents/architect/2026-11-28_final_gate_main/test.log |

History: on the compute nodes the Rust link failed (no C linker). The Rust gates were then run on the login host under the owner's approval.

Earlier cause: the compute node pht53 has no C linker (no cc, no gcc; crt1.o and libc.so exist). The login host has a linker, but AGENTS.md forbids heavy compute there. Rust clippy and tests are therefore unverified on the integrated tree. See BLOCKER_INVENTORY.md.

Stream-level Rust results, from each stream's own worktree before integration, are in its ledger entry (for example NATIVE-ENVIRONMENT, BATCHED-ENVIRONMENT, NATIVE-EXECUTION). They are not evidence for the integrated tree.

Superseded: the 2026-11-26 table (full unit suite 4053 passed on allocation 21863642, cargo audit, mutation check, remote CI on 0d9304d3) was true for that snapshot and is kept in git history; it does not describe the current tree.
