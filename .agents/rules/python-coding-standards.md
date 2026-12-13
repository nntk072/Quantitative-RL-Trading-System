---
trigger: model_decision
description: "Python implementation and test conventions."
---

# Python coding standards

- PEP 8 + Google-style docstrings + PEP 484 type hints.
- Max line length: 120 characters.
- Tools: Ruff (format/lint), mypy (strict), pytest.

## Code quality
- No mutable default args (`def f(x=None): x = x or []`).
- No bare `except:` — catch specific exceptions.
- Use `pathlib.Path` over `os.path`.
- Public API re-exported via `__init__.py`.
- Prefer immutable data structures for configs and data records:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class SymbolConfig:
    symbol: str
    lot_size: float
```


## Module structure
- Module: 1000 lines max unless its package README gives a documented reason (enforced by `tools.quality.module_size`); Function: 60 lines max; Commit: 500 changed lines max.
- Split by concern, each with its own tests.

## Relations

- Activates: whenever writing or editing `.py` files, tests, or configs for tooling.
- Enforced at commit time by [git-commit-rules.md](git-commit-rules.md) pre-commit checks.
- Read slices follow [context-management.md](context-management.md); test runs follow [token-efficient-shell.md](token-efficient-shell.md).

## Inline Comment Policy (Default: No Comment)

Default to **zero inline comments**. Clear variable names, type annotations, helper functions, and docstrings should carry the "what" and "how." An inline `#` comment is permitted **only** if it falls into the Allowlist below.

### Allowlist (The ONLY Valid Reasons for an Inline Comment)
1. **Non-obvious *why* / business or research invariant:** Explains a constraint that cannot be inferred from the code alone (e.g., why a bar is shifted by 1 for causality, why `cudnn_benchmark` is `False` on GH200, or why a hard risk floor uses `<` instead of `<=`).
2. **Workaround / external quirk:** Explains a bug, OS/Slurm/PyTorch/MT5 quirk, or numerical stability guard (e.g., `eps` threshold, cgroup v2 vs `/proc/meminfo`, forkserver RAM peak).
3. **Warning / footgun:** Flags an ordering dependency, in-place mutation, or subtle failure mode that a future refactor could silently break.
4. **Linter / type-checker directive:** `# type: ignore[...]` or `# noqa: ...`, always with a specific error code. `# pragma: no cover` is allowed only as `# pragma: no cover -- <reason>`, where the reason names why the branch cannot run in tests.

Two documentation-syntax forms are also permitted, and nothing else:
- `#:` on the line directly above a class attribute or dataclass field, one line of text, which Sphinx autodoc reads as attribute documentation.
- `# shortcut: <limit>, <when to upgrade>`, the only debt marker form. Write it as a warning under category 3, not as a TODO.

### Denylist (NEVER Write These)
- **Code narration:** `# Increment counter`, `# Check if path exists`, `# Return the result`, `# Convert to float`.
- **Section-banner / step narration:** `# Step 1: Load data`, `# --- Validation ---`, `# Initialize variables`. (If a function needs step headers, extract a well-named helper function instead.)
- **Change-log / diff narration:** `# Added to fix bug X`, `# Updated for v2`, `# Previously this did Y`. (Belongs in Git commit messages.)
- **Commented-out code:** Delete dead code instead of commenting it out.
- **Restating types or signatures:** `# returns a dict of str to int`.
- **Value legends:** `# 0=hold, 1-9=enter_long`, `# (bid, ask)`, `# +1, -1, 0, 2`. Use an `Enum`, a `NamedTuple`, a `Literal`, or named constants so the meaning lives in the type.
- **Shape annotations:** `# [B, T, F]`. Shapes belong in the function docstring.
- **Module headers:** `# Experiment provenance.` at the top of `__init__.py`. Put the description in the module docstring.

### Examples
**Bad (Delete on sight):**
```python
# Check if the list is empty
if not scores:
    # Raise a ValueError
    raise ValueError("scores cannot be empty")
```

**Good (Keep):**
```python
# Slurm jobs are constrained by cgroup v2 while /proc/meminfo exposes the full node;
# prefer cgroup limits so worker scaling cannot OOM the allocation.
cgroup_memory = _read_cgroup_memory_limit()
```

### Mandatory Pre-Finish Comment Audit
Before finishing any Python edit, inspect `git diff` and delete every `#` comment you added that does not strictly match one of the four Allowlist categories.
