"""The controller's file lock and atomic state replacement hold across real processes.

The checks run on ``tmp_path`` by default. Set ``QRL_TASK_CONTROLLER_PROBE_DIR`` to an
existing directory on another filesystem, such as the Lustre scratch mount, to run the
same checks there; the test creates and removes a private directory under it.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PROBE_ENV = "QRL_TASK_CONTROLLER_PROBE_DIR"
_TIMEOUT_SECONDS = 180

_PRELUDE = """
import sys
import time
from pathlib import Path
from compute.slurm.admission import ResourceRequest
from experiments.runs.task_controller import TaskController
from experiments.runs.task_graph import GIB, DagError, RetryPolicy, TaskGraph, TaskKind, TaskSpec
from experiments.runs.task_state import RunDagState, load_run_state, save_run_state

GRAPH = TaskGraph([TaskSpec(
    task_id="ingest",
    kind=TaskKind.INGEST,
    resources=ResourceRequest(cpus=1, memory_bytes=GIB),
    expected_wall_seconds=60,
    retry=RetryPolicy(max_attempts=1),
    params={"name": "ingest"},
)])
CAPACITY = ResourceRequest(cpus=1, memory_bytes=GIB)
ROOT = Path(sys.argv[1])


class Idle:
    def launch(self, attempt, node):
        raise AssertionError("the lock probe never launches work")

    def probe(self, attempt):
        raise AssertionError("the lock probe never probes work")
"""

_HOLDER = (
    _PRELUDE
    + """
with TaskController(GRAPH, ROOT, Idle(), capacity=CAPACITY):
    print("ready", flush=True)
    sys.stdin.readline()
print("released", flush=True)
"""
)

_CONTENDER = (
    _PRELUDE
    + """
try:
    with TaskController(GRAPH, ROOT, Idle(), capacity=CAPACITY):
        print("acquired", flush=True)
except DagError as exc:
    print("busy" if "another controller holds the run" in str(exc) else f"error {exc}", flush=True)
"""
)

_WRITER = (
    _PRELUDE
    + """
rounds = int(sys.argv[2])
ROOT.mkdir(parents=True, exist_ok=True)
state_path = ROOT / "run_state.json"
for _ in range(rounds):
    save_run_state(state_path, RunDagState.initial(GRAPH))
(ROOT / "writer_done").write_text("done", encoding="utf-8")
print("writer finished", flush=True)
"""
)

_READER = (
    _PRELUDE
    + """
state_path = ROOT / "run_state.json"
done = ROOT / "writer_done"
reads = 0
torn = 0
deadline = time.monotonic() + 150
while not state_path.exists() and time.monotonic() < deadline:
    time.sleep(0.001)
while True:
    finished = done.exists()
    try:
        if load_run_state(state_path, GRAPH) is None:
            torn += 1
        else:
            reads += 1
    except DagError:
        torn += 1
    if finished or time.monotonic() > deadline:
        break
print(f"reads={reads} torn={torn}", flush=True)
"""
)


@pytest.fixture
def probe_root(tmp_path: Path) -> Iterator[Path]:
    """Provide an empty run directory on the configured filesystem.

    Args:
        tmp_path: Pytest temporary directory, used when no probe directory is set.

    Yields:
        Empty directory for one probe run.
    """
    configured = os.environ.get(PROBE_ENV)
    if not configured:
        yield tmp_path / "run"
        return
    base = Path(configured)
    if not base.is_dir():
        pytest.fail(f"{PROBE_ENV} must name an existing directory: {base}")
    root = Path(tempfile.mkdtemp(prefix="task-controller-probe-", dir=base))
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _python(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    """Run one probe script in a separate interpreter and capture its output.

    Args:
        script: Python source to execute with ``-c``.
        *args: Arguments passed after the script.

    Returns:
        Completed process with text output.
    """
    return subprocess.run(
        [sys.executable, "-c", script, *args],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=_TIMEOUT_SECONDS,
        check=True,
    )


def test_controller_lock_excludes_a_second_process_until_the_holder_exits(
    probe_root: Path,
) -> None:
    """A second process is refused while the holder runs and admitted after it exits.

    Args:
        probe_root: Run directory on the configured filesystem.
    """
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(probe_root)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        cwd=REPO_ROOT,
    )
    assert holder.stdout is not None and holder.stdin is not None
    try:
        assert holder.stdout.readline().strip() == "ready"
        assert _python(_CONTENDER, str(probe_root)).stdout.strip() == "busy"
        holder.stdin.write("release\n")
        holder.stdin.close()
        assert holder.stdout.readline().strip() == "released"
        assert holder.wait(timeout=_TIMEOUT_SECONDS) == 0
        assert _python(_CONTENDER, str(probe_root)).stdout.strip() == "acquired"
    finally:
        if holder.poll() is None:
            holder.stdin.close()
            holder.wait(timeout=_TIMEOUT_SECONDS)


def test_state_replacement_is_never_read_torn_by_a_second_process(probe_root: Path) -> None:
    """A reader process concurrent with repeated atomic state writes never sees a partial file.

    Args:
        probe_root: Run directory on the configured filesystem.
    """
    probe_root.mkdir(parents=True, exist_ok=True)
    reader = subprocess.Popen(
        [sys.executable, "-c", _READER, str(probe_root)],
        stdout=subprocess.PIPE,
        text=True,
        cwd=REPO_ROOT,
    )
    try:
        writer = _python(_WRITER, str(probe_root), "300")
        assert "writer finished" in writer.stdout
        output, _ = reader.communicate(timeout=_TIMEOUT_SECONDS)
    finally:
        if reader.poll() is None:
            reader.kill()
            reader.wait(timeout=_TIMEOUT_SECONDS)
    assert reader.returncode == 0
    assert output.strip().endswith("torn=0"), output
    reads = int(output.split("reads=")[1].split()[0])
    assert reads > 0, output
