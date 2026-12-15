"""Collect exact test inventories and execute duration-balanced local test shards."""

from __future__ import annotations

import json
import math
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from tools.quality.local_checks.receipts import read_collected_inventory, validate_test_receipts
from tools.quality.local_checks.resources import discover_worker_capacity
from tools.quality.local_checks.run_evidence import run_quality_process, write_quality_json

PLUGIN = "tools.quality.local_checks.pytest_receipts"


def collect_test_inventory(
    out: Path, timeout: int, paths: list[str], marker: str, env: dict[str, str] | None = None
) -> dict[str, Any]:
    """Collect exact node IDs with the project-owned pytest marker rules.

    Args:
        out: Output directory that receives the collection log and ``test-inventory.json``.
        timeout: Wall-clock limit in seconds for the pytest collection process.
        paths: Explicit test paths passed to pytest. Must be non-empty, and no entry may start with ``-``.
        marker: pytest marker expression passed with ``-m`` to select the project-owned test set.
        env: Extra environment variables for the collection process. ``QRL_LOCAL_INVENTORY`` is always set to the inventory path and overrides any entry with the same name.

    Returns:
        Dict with ``status`` ``"ok"``, plus ``inventory`` (the collected rows) and ``count``. When collection does not succeed, ``status`` is ``"incomplete"`` and ``collection`` holds the failed run record.

    Raises:
        ValueError: If explicit test paths are not given.
    """
    if not paths or any(p.startswith("-") for p in paths):
        raise ValueError("Expected explicit test paths")
    target = out / "test-inventory.json"
    run = run_quality_process(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            PLUGIN,
            "--collect-only",
            "-q",
            "-m",
            marker,
            *paths,
        ],
        out / "collection.log",
        timeout,
        env={**(env or {}), "QRL_LOCAL_INVENTORY": str(target)},
    )
    if run["status"] != "ok":
        return {"status": "incomplete", "collection": run}
    rows = read_collected_inventory([target])
    return {"status": "ok", "inventory": rows, "count": len(rows)}


def read_test_duration_history(receipts: list[Path]) -> dict[str, float]:
    """Compute median total per-test durations across distinct supplied executions.

    Args:
        receipts: JSON-lines execution receipt files. Each file is one execution, and each row carries ``nodeid``, ``seconds``, and an optional ``subtest_index``.

    Returns:
        Mapping from node ID to the median of that test's total duration across the receipt files. Subtest rows are excluded because the parent call duration already includes them.

    Raises:
        ValueError: If a test duration is invalid.
    """
    history: dict[str, list[float]] = {}
    for path in receipts:
        durations: dict[str, float] = {}
        for line in path.read_text().splitlines():
            row = json.loads(line)
            seconds = float(row["seconds"])
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError("Invalid test duration")
            # Subtest durations are already included in the parent call duration.
            if row.get("subtest_index") is not None:
                continue
            node = row["nodeid"]
            durations[node] = durations.get(node, 0.0) + seconds
        for node, duration in durations.items():
            history.setdefault(node, []).append(duration)
    return {node: statistics.median(values) for node, values in history.items()}


def balance_test_shards(
    rows: list[dict[str, Any]], durations: dict[str, float], count: int, affinity: bool
) -> list[dict[str, Any]]:
    """Use longest-first balancing; keep file-level fixtures together on request.

    Args:
        rows: Collected inventory rows, each with a unique ``nodeid``.
        durations: Historical seconds per node ID. Nodes without history use the median of the known durations, or ``1.0`` when there is no history.
        count: Requested shard count, at least 1. Fewer shards are returned when there are fewer groups than requested.
        affinity: When ``True``, all tests in one file share a shard so file-level fixtures stay together. When ``False``, each node is its own group.

    Returns:
        List of shard dicts, each with ``nodes`` (node IDs) and ``seconds`` (estimated total). Groups are assigned longest-first to the least-loaded shard.

    Raises:
        ValueError: If the inventory or shard count is invalid, historical durations are invalid, or the shard inventory does not match.
    """
    nodes = [row["nodeid"] for row in rows]
    if not nodes or len(nodes) != len(set(nodes)) or count < 1:
        raise ValueError("Invalid inventory or shard count")
    if any(not math.isfinite(v) or v < 0 for v in durations.values()):
        raise ValueError("Invalid historical durations")
    groups: dict[str, list[str]] = {}
    for node in nodes:
        key = node.split("::", 1)[0] if affinity else node
        groups.setdefault(key, []).append(node)
    fallback = statistics.median(durations.values()) if durations else 1.0
    weights = {
        name: sum(durations.get(n, fallback) for n in group) for name, group in groups.items()
    }
    shards: list[dict[str, Any]] = [
        {"nodes": [], "seconds": 0.0} for _ in range(min(count, len(groups)))
    ]
    for name in sorted(groups, key=lambda key: (-weights[key], key)):
        target = min(shards, key=lambda row: (row["seconds"], len(row["nodes"])))
        target["nodes"].extend(groups[name])
        target["seconds"] += weights[name]
    if sorted(nodes) != sorted(n for row in shards for n in row["nodes"]):
        raise ValueError("Shard inventory mismatch")
    return shards


def _execute_test_shard(
    index: int,
    shard: dict[str, Any],
    out: Path,
    timeout: int,
    paths: list[str],
    marker: str,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute one selected shard using a selection file, then reconcile all receipts.

    Raises:
        ValueError: If the shard did not collect its assigned test inventory.
    """
    directory = out / f"shard-{index}"
    directory.mkdir()
    selection = directory / "selected-nodes.json"
    write_quality_json(selection, shard["nodes"])
    inventory = directory / "inventory.json"
    receipts = directory / "receipts.jsonl"
    run = run_quality_process(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            PLUGIN,
            "-q",
            "-m",
            marker,
            *paths,
            f"--junitxml={directory / 'junit.xml'}",
        ],
        directory / "pytest.log",
        timeout,
        findings_codes=(1,),
        env={
            **(env or {}),
            "QRL_LOCAL_SELECTION": str(selection),
            "QRL_LOCAL_INVENTORY": str(inventory),
            "QRL_LOCAL_RECEIPTS": str(receipts),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        },
    )
    if run["status"] not in {"ok", "findings"}:
        return run
    rows = read_collected_inventory([inventory])
    expected = set(shard["nodes"])
    if {row["nodeid"] for row in rows} != expected:
        raise ValueError("Shard did not collect its assigned test inventory")
    outcomes = validate_test_receipts(receipts, expected)
    write_quality_json(directory / "outcomes.json", outcomes)
    return {
        **run,
        "status": "incomplete"
        if any(r["status"] == "incomplete" for r in outcomes.values())
        else "findings"
        if any(r["status"] == "failed" for r in outcomes.values())
        else "ok",
        "count": len(rows),
    }


def run_balanced_test_shards(
    out: Path,
    timeout: int,
    paths: list[str],
    marker: str,
    count: int,
    workers: int,
    memory_mib: int,
    history: list[Path],
    affinity: bool,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Collect, plan and run with affinity/cgroup/memory limits and isolated receipts.

    Args:
        out: Output directory for the collection log, the shard plan, the resource budget, and each shard's directory.
        timeout: Wall-clock limit in seconds for the collection and for each shard process.
        paths: Explicit test paths passed to pytest.
        marker: pytest marker expression selecting the project-owned test set.
        count: Requested shard count.
        workers: Requested number of concurrent shard workers. The effective number is limited by the discovered worker capacity.
        memory_mib: Memory budget in MiB per worker, used by the capacity check.
        history: Execution receipt files used to estimate per-test durations.
        affinity: Keep file-level groups together when planning shards.
        env: Extra environment variables for the collection and shard processes.

    Returns:
        Dict with ``status`` (``"insufficient_resources"`` when no worker fits, ``"incomplete"`` when collection fails or a shard is neither ok nor findings, ``"findings"`` when a shard reports findings, otherwise ``"ok"``), ``shards``, ``capacity``, and ``runs`` (one record per shard). A failed collection returns its own collection record instead.
    """
    collected = collect_test_inventory(out, timeout, paths, marker, env)
    if collected["status"] != "ok":
        return collected
    shards = balance_test_shards(
        collected["inventory"], read_test_duration_history(history), count, affinity
    )
    capacity = discover_worker_capacity(workers, memory_mib)
    write_quality_json(out / "shards.json", shards)
    write_quality_json(out / "resource-budget.json", capacity)
    if capacity["workers"] == 0:
        return {"status": "insufficient_resources", "capacity": capacity}
    with ThreadPoolExecutor(max_workers=min(capacity["workers"], len(shards))) as pool:
        futures = [
            pool.submit(_execute_test_shard, i, shard, out, timeout, paths, marker, env)
            for i, shard in enumerate(shards)
        ]
        runs = [future.result() for future in futures]
    return {
        "status": "incomplete"
        if any(run["status"] not in {"ok", "findings"} for run in runs)
        else "findings"
        if any(run["status"] == "findings" for run in runs)
        else "ok",
        "shards": shards,
        "capacity": capacity,
        "runs": runs,
    }
