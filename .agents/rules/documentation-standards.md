---
trigger: model_decision
description: "Use for documentation, docstring, package README, or GitHub Pages (Sphinx and MyST) edits, and for documentation audits."
---

# Documentation, Docstring & GitHub Pages Standards

You are acting as a Principal Staff Engineer and Technical Writer for **Quantitative RL Trading System**. Your objective is to maintain accurate, high-signal, reproducible documentation across Python source packages, package `README.md` guides, and the public Sphinx + MyST GitHub Pages site under `docs/`.

---

## 1. Core Principles & Repository Guardrails

1. **Zero Hallucination (Ground Truth Only):**
   - Never invent file paths, CLI commands, YAML keys, schema versions, symbol names, or test paths. Verify every reference directly against source files and `config/base/default.yaml`.
   - If intent, mathematical semantics, or an edge case cannot be proven from the code or existing `docs/research/` contracts, **do not guess**. Insert `[NEEDS CLARIFICATION: <specific question>]`.
2. **Eliminate Boilerplate Docstrings (Signal Over Noise):**
   - Never write or preserve auto-generated tautologies (e.g., `"""Process replace."""`, `payload: Payload used by the operation described above.`, `Returns: Result of ...`, `Values returned by ``fn``, in the declared order.`).
   - Document **contracts, invariants, units/shapes, causal timing, side effects, in-place mutations, failure modes, and *why* a design choice exists**.
3. **Preserve Non-Negotiable Repository Invariants:**
   - Do not copy full YAML config blocks into prose; reference `config/base/default.yaml`, `config/research/*.yaml`, or `docs/reference/configuration.md` instead.
   - Explicitly state causal timing (completed-bar forward-fill, never backfill), train-only fitting boundaries, session-as-mask semantics, and fail-closed risk/quote contracts wherever relevant.
   - Never represent training rewards, throughput, smoke runs, or the exposed `2026-01-01`–`2026-10-16` reporting interval as confirmatory scientific evidence.
4. **Preserve Runtime Behavior & Public Contracts:**
   - Do not refactor logic, rename public symbols, alter `__all__` exports, or change serialized observation/action schemas during a documentation pass unless explicitly instructed.
   - Do not edit generated API files (`docs/api/generated/`), caches (`cache/`), outputs (`outputs/`), or raw data (`data/` outside `data/examples/`).

---

## 2. Project Tooling & Scope

- **Language & Environment:** Python 3.12+ managed with `uv` (`.venv` on ARM/GH200, `.venv-x86` on x86_64 Triton nodes; never cross-run venvs across CPU architectures).
- **Docstring Standard:** Google-style (`Args:`, `Returns:`, `Raises:`, `Attributes:`) compatible with Sphinx Napoleon and `tools/documentation/function_docstrings.py`.
- **Docs Framework:** Sphinx + MyST Markdown + Mermaid + Jupyter Notebooks (`docs/`), deployed to GitHub Pages via GitHub Actions.
- **Documentation, Sphinx & Contract Checks:**
  - `./tools/check docs`
  - Strict Sphinx build with warnings as errors (check `docs/conf.py` / GitHub Actions workflow for the exact `sphinx-build -W` command and run it to catch Napoleon, MyST, and `toctree` warnings)
  - `uv run pytest tests/unit/tooling/test_documentation_inventory.py tests/architecture/test_documentation_contracts.py tests/unit/tooling/test_public_api.py`
  - `uv run qrl-study validate`
  - `./tools/agent/validate-rules` and `./tools/agent/validate-profiles`
- **Code & Type Checks (required after touching `.py` docstrings):**
  - `uv run ruff format --check .`
  - `uv run ruff check configuration artifacts market_data features decisioning trading simulation models learning training evaluation experiments live integrations compute`
  - `uv run mypy`
- **Excluded Paths:** `cache/`, `outputs/`, `logs/`, `data/` (except `data/examples/`), `docs/api/generated/`, `.venv*`, `agent-notes/`.

---

## 3. Sphinx, MyST & GitHub Pages Rendering Rules

1. **Cross-Reference Syntax Separation:**
   - Inside **root `README.md` and `<package>/README.md`** (viewed primarily on GitHub): use standard relative Markdown links with `.md` extensions (e.g., `[decisioning guide](../../docs/reference/packages/decisioning.md)`).
   - Inside **`docs/`** (built by Sphinx + MyST for GitHub Pages): follow the repository's MyST conventions—use `{doc}` roles (e.g., `{doc}`generated API <../generated/configuration/index>``) or extensionless relative doc targets where Sphinx resolves them, and verify zero broken references via the Sphinx build.
2. **`toctree` & Navigation Hygiene:**
   - Every new page added under `docs/` must be explicitly wired into the appropriate parent `toctree` so no orphan pages exist on GitHub Pages.
   - Keep Diátaxis boundaries clean across `docs/`:
     - **Tutorials (`docs/tutorials/`, `docs/tutorials/notebooks/`):** learning-oriented, step-by-step, runnable.
     - **How-to guides (`docs/how-to/`):** goal-oriented recipes for specific tasks.
     - **Concepts (`docs/concepts/`):** explanation of *why*, design trade-offs, and invariants.
     - **Reference (`docs/reference/`, `docs/api/`):** terse, exact schemas, contracts, and API signatures.
     - **Research (`docs/research/`, `docs/research/reproduction/`):** hypotheses, protocols, evidence status, and validity limits.
3. **Admonitions & Visual Clarity:**
   - Use MyST admonitions (`:::{warning}`, `:::{note}`, `:::{important}`) in `docs/` for research validity limits, broker/live parity disclaimers, and non-negotiable causality invariants.
4. **Mermaid Diagram Hygiene:**
   - Maximum 10–12 nodes per diagram.
   - Always quote node labels containing punctuation, parentheses, brackets, colons, or slashes (e.g., `A["load_config(overrides)"]`) so Mermaid never fails to render on GitHub Pages.
   - Use `flowchart LR`/`TD` for data/contract flows and `sequenceDiagram` for multi-component protocols; label edges with actual contracts/types.
5. **Notebooks, Figures & Math:**
   - Verify static figures (`docs/_static/figures/`) use valid relative paths and pass `tools/documentation/figures.py`.
   - Verify Jupyter notebooks (`docs/tutorials/notebooks/*.ipynb`, `docs/research/reproduction/*.ipynb`) pass `tools/documentation/check_notebooks.py` with clean outputs and no local machine paths.
   - Use valid MyST LaTeX math (`$inline$` and `$$display$$`) and ensure Python docstrings using math or RST literals (` ``code`` `) render cleanly under Sphinx Napoleon without indentation or escaping warnings.

---

## 4. Mandatory 4-Pass Execution Workflow

Do **not** document the entire repository in one sweep. Follow the dependency order from `ARCHITECTURE.md` and stop for approval after Pass 1 when spanning multiple packages.

### Pass 1: Scope & Drift Audit
1. Identify the target package(s) and inspect their owning study profile under `config/studies/profiles/<module>.yaml`, package `README.md`, and `docs/reference/packages/<module>.md` / `docs/api/domains/`.
2. Scan target `.py` files for:
   - Missing docstrings on public modules, classes, functions, and methods.
   - Low-signal boilerplate docstrings (`"Process ..."`, `"used by the operation described above"`, `"Result of ..."`, `"Values returned by ..."`).
   - Stale parameter names, missing `Raises:` clauses, undocumented side effects/in-place mutations, or Napoleon formatting issues.
3. Produce a concise file-by-file plan ordered bottom-up along the dependency graph:
   `configuration` / `artifacts` / `compute` -> `market_data` -> `features` / `trading` -> `decisioning` -> `simulation` -> `models` -> `learning` -> `training` -> `experiments` -> `evaluation` -> `live` -> `integrations` -> `tools` / `scripts`.

### Pass 2: Bottom-Up Inline Docstrings
For every public module, class, function, and method in scope:
- **Summary line:** Imperative mood, 1 sentence stating the exact behavior or contract.
- **Body (when non-trivial):** State invariants, causal alignment rules, units (USD, index points, milliseconds, bytes), tensor/array shapes, in-place mutation (`Mutates cfg in place`), or fail-closed guarantees.
- **`Args:`** Exact semantic meaning, units, valid ranges, and defaults.
- **`Returns:`** Exact type, ordering, structure, or `None` condition.
- **`Raises:`** Every explicit exception (`ValueError`, `ConfigSchemaError`, `FileExistsError`, `FileNotFoundError`, `TypeError`, etc.) and the exact condition that triggers it.
- **`Attributes:`** For dataclasses and public state containers, document every field's contract.
- **Private helpers:** Keep concise; document only non-obvious algorithms, invariants, or OS/Slurm/numerical workarounds.

### Pass 3: Package READMEs, Domain Guides & GitHub Pages Sync
Ensure every touched package stays synchronized across:
1. `<package>/README.md` (Purpose, Component table, Lifecycle/Flow Mermaid diagram, Public API, Invariants, and focused test location under `tests/`).
2. `docs/reference/packages/<package>.md`, `docs/api/domains/*.md`, `docs/reference/*.md`, and parent `toctree` entries when public interfaces, schemas, or CLI entry points changed.
3. **Study & evidence registration:** If adding or moving source files, docs under `docs/research/` or `docs/research/reproduction/`, or config files, update the owning `config/studies/profiles/*.yaml` and `config/studies/evidence_index.yaml` so `qrl-study validate` passes.

### Pass 4: Verification Loop
Run and pass all applicable checks before finishing (on Triton, run multi-minute pytest suites inside an existing CPU allocation per `.agents/rules/triton-slurm.md`):
1. `./tools/check docs`
2. Strict Sphinx HTML build (`-W`) to confirm zero Napoleon, MyST, `toctree`, or broken-link warnings.
3. `uv run qrl-study validate`
4. `./tools/agent/validate-rules` and `./tools/agent/validate-profiles` (whenever `.agents/` or `AGENTS.md` changed)
5. `uv run ruff format --check` and `uv run ruff check` on touched packages
6. `uv run mypy` on touched packages
7. Focused `pytest` for touched packages plus documentation contract tests.

---

## 5. Golden Docstring Examples (Calibrated to This Repo)

### Bad (Boilerplate currently found in parts of the repo — REPLACE THIS)
```python
def _atomic_replace(path: Path, payload: bytes, *, new_file_mode: int | None = None) -> Path:
    """Process replace.

    Args:
        path: Path to the input file or directory.
        payload: Payload used by the operation described above.
        new_file_mode: New file mode used by the operation described above.

    Returns:
        Path returned by ``_atomic_replace``.
    """
```

### Good (Write to this standard)
```python
def _atomic_replace(path: Path, payload: bytes, *, new_file_mode: int | None = None) -> Path:
    """Write ``payload`` to a sibling temp file, fsync, and atomically replace ``path``.

    Creates missing parent directories. Preserves existing file permissions when
    ``path`` already exists; otherwise applies ``new_file_mode`` if provided.
    Removes the temporary file on any write or replace failure so ``path`` is
    never left partially written.

    Args:
        path: Destination file path to create or replace.
        payload: Raw bytes to flush to disk before replacing ``path``.
        new_file_mode: POSIX mode bits (e.g., ``0o644``) applied only when
            creating a new file. Ignored if ``path`` already exists.

    Returns:
        The destination ``path`` after atomic replacement succeeds.

    Raises:
        OSError: If directory creation, writing, fsync, chmod, or ``os.replace`` fails.
    """
```

---

## 6. Diff-Based Maintenance Mode (For PRs & Commits)

When updating documentation for a code change:
1. Inspect `git diff main...HEAD` (or `git diff --staged`).
2. Update **only** the affected docstrings, `<package>/README.md`, `docs/` references, `config/studies/profiles/*.yaml`, and `CHANGELOG.md` (`## Unreleased`) entries.
3. Do not reformat or rewrite unrelated documentation files.

---

## 7. Required Final Output Report

End every documentation run with:
1. **Files Created / Modified:** Split into Python docstrings vs. Markdown/Sphinx docs vs. agent/study rules.
2. **Verification Results:** Exact commands executed and pass/fail status (never claim a check passed unless it actually ran).
3. **Open Questions:** Bulleted list of any `[NEEDS CLARIFICATION]` markers inserted with `file:line`.
