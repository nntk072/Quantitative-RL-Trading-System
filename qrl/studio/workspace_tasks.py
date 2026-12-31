"""Run a small set of trusted, read-only Studio contract tests."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from .assistant import _clean

_TASKS = {
    "studio_security": "tests.unit.qrl.test_studio_security.StudioSecurityTests.test_browser_rejects_sensitive_ancestors_and_escape",
    "studio_replay": "tests.unit.qrl.test_studio_replay_events.ReplayEventTests.test_repeat_is_noop_and_backward_seek_forks_then_replays",
}


def run_workspace_task(root: Path, task: str) -> dict[str, Any]:
    """Run only a registered unittest selector without a shell or user arguments.

    Args:
        root: Repository root containing the registered artifacts.
        task: Identifier of the registered workspace task.

    Returns:
        Exit status and bounded output of the registered test task.
    """
    selector = _TASKS.get(task)
    if selector is None:
        raise ValueError("unknown workspace task")
    root = root.resolve()
    if not (root / "tests/unit/qrl/test_studio_security.py").is_file():
        return {"task": task, "status": "unavailable", "output": "Studio tests are unavailable."}
    env = {
        k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "HOME", "TEMP", "TMP") if k in os.environ
    }
    env.update({"PYTHONPATH": str(root), "NUMBA_DISABLE_JIT": "1", "CUDA_VISIBLE_DEVICES": ""})
    with tempfile.TemporaryFile() as output:
        try:
            result = subprocess.run(
                [sys.executable, "-m", "unittest", selector, "-v"],
                cwd=root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=30,
                check=False,
            )
            status = "passed" if result.returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            status = "timeout"
        output.seek(0)
        text = output.read(16384).decode("utf-8", errors="replace")
    return {
        "task": task,
        "status": status,
        "output": _clean(text.replace(str(root), "<workspace>")),
    }
