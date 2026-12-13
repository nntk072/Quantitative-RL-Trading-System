"""Pytest inventory and per-phase evidence hooks for bounded local campaigns."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest


def _write_json(path: Path, value: object) -> None:
    """Write the per-process collection inventory in an isolated file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Apply an exact explicit node-ID selection without command-line length limits.

    Args:
        items: Collected test items. When ``QRL_LOCAL_SELECTION`` names a JSON file of node
            IDs, this list is filtered in place to those IDs.

    Raises:
        pytest.UsageError: If any selected node ID was not collected.
    """
    selection = os.environ.get("QRL_LOCAL_SELECTION")
    if selection:
        expected = set(json.loads(Path(selection).read_text()))
        items[:] = [item for item in items if item.nodeid in expected]
        if {item.nodeid for item in items} != expected:
            raise pytest.UsageError("Selected test inventory could not be collected")


def pytest_collection_finish(session: pytest.Session) -> None:
    """Capture exact node IDs after marker and impact selection.

    Args:
        session: Pytest session whose collected items are recorded. When
            ``QRL_LOCAL_INVENTORY`` is set, each item's node ID and sorted marker names are
            written as JSON to that path. Under an xdist worker the worker ID is appended to
            the file name.
    """
    target = os.environ.get("QRL_LOCAL_INVENTORY")
    if target:
        worker = os.environ.get("PYTEST_XDIST_WORKER")
        path = Path(target + f".{worker}.json" if worker else target)
        _write_json(
            path,
            [
                {"nodeid": item.nodeid, "markers": sorted(m.name for m in item.iter_markers())}
                for item in session.items
            ],
        )


class _ReceiptWriter:
    """Bind the receipt destination before tests can alter the process environment."""

    def __init__(self, target: Path) -> None:
        """Initialize the destination and independent subtest sequence counters."""
        self.target = target
        self.subtest_counts: dict[str, int] = {}

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        """Record phase outcomes on the controller for the whole pytest session.

        Args:
            report: Phase report from pytest. Subtest reports also get a per-node sequence
                index. Each report is appended to the receipt file as one JSON line with its
                node ID, phase, outcome, duration, and expected-failure flag.
        """
        subtest_index: int | None = None
        if isinstance(report, pytest.SubtestReport):
            subtest_index = self.subtest_counts.get(report.nodeid, 0)
            self.subtest_counts[report.nodeid] = subtest_index + 1
        # Tests may patch pathlib and builtins file-open helpers to simulate
        # unreadable inputs. Receipt persistence is harness I/O and must remain
        # independent of those application-level patches.
        payload = (
            json.dumps(
                {
                    "nodeid": report.nodeid,
                    "phase": report.when,
                    "subtest_index": subtest_index,
                    "outcome": report.outcome,
                    "seconds": report.duration,
                    "xfail": bool(getattr(report, "wasxfail", False)),
                }
            )
            + "\n"
        ).encode("utf-8")
        descriptor = os.open(self.target, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o666)
        try:
            remaining = memoryview(payload)
            while remaining:
                remaining = remaining[os.write(descriptor, remaining) :]
        finally:
            os.close(descriptor)


def pytest_configure(config: pytest.Config) -> None:
    """Register a session-scoped controller writer with a stable destination.

    Args:
        config: Pytest configuration. When ``QRL_LOCAL_RECEIPTS`` is set and this process is
            not an xdist worker, a receipt writer for the resolved path is registered with
            the plugin manager.
    """
    target = os.environ.get("QRL_LOCAL_RECEIPTS")
    if target and not os.environ.get("PYTEST_XDIST_WORKER"):
        config.pluginmanager.register(_ReceiptWriter(Path(target).resolve()), "qrl-receipt-writer")
