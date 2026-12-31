"""Read-only result views over verified episode ledgers."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from artifacts.identity import file_sha256
from artifacts.invariants import require
from evaluation.ledger.reader import open_episode_ledger


def _json_metrics(value: Any, path: str, nonfinite: dict[str, str]) -> Any:
    """Represent non-finite metrics in strict JSON without losing their meaning.

    Args:
        value: Input value to parse, hash, or redact.
        path: Path to the input or output artifact.
        nonfinite: Accumulator recording paths of non-finite metric values.

    Returns:
        JSON-safe metrics with non-finite values represented explicitly.
    """
    if isinstance(value, float) and not math.isfinite(value):
        nonfinite[path] = (
            "nan"
            if math.isnan(value)
            else "positive_infinity"
            if value > 0
            else "negative_infinity"
        )
        return None
    if isinstance(value, dict):
        return {
            key: _json_metrics(item, f"{path}.{key}" if path else str(key), nonfinite)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _json_metrics(item, f"{path}[{index}]", nonfinite) for index, item in enumerate(value)
        ]
    return value


def output_directory(root: Path, relative: str) -> Path:
    """Resolve an existing run inside the outputs tree.

    Args:
        root: Repository root containing the registered artifacts.
        relative: Path relative to the permitted workspace root.

    Returns:
        Resolved existing run directory under outputs.
    """
    root = root.resolve()
    target = (root / relative).resolve()
    require(
        target.is_relative_to(root / "outputs") and target.is_dir(),
        "select an output run directory",
    )
    return target


def ledger_results(root: Path, relative: str) -> dict[str, Any]:
    """Summarize verified ledger rows without filling missing values with zero.

    Args:
        root: Repository root containing the registered artifacts.
        relative: Path relative to the permitted workspace root.

    Returns:
        Verified ledger summary with missing metrics preserved.
    """
    run = output_directory(root, relative)
    ledger = open_episode_ledger(run)
    require(sum(ledger.table_rows.values()) <= 1_000_000, "ledger exceeds interactive row limit")
    peak = ledger.spec.initial_balance
    drawdown = 0.0
    last = None
    curve = []
    full_curve = []
    missing_equity = 0
    for batch in ledger.iter_batches("equity"):
        for row in batch.to_pylist():
            value = row["equity"]
            if value is None or not math.isfinite(value):
                missing_equity += 1
                continue
            full_curve.append(value)
            last = value
            peak = max(peak, value)
            drawdown = max(drawdown, (peak - value) / peak if peak > 0 else 0)
            if row["bar_index"] % max(1, ledger.table_rows["equity"] // 1000) == 0:
                curve.append({"bar_index": row["bar_index"], "equity": value})
    trades = []
    for batch in ledger.iter_batches("trades"):
        trades.extend(batch.to_pylist())
    complete = [t for t in trades if t["position_complete"] is True]
    pnls = [
        t["position_net_pnl"]
        for t in complete
        if t["position_net_pnl"] is not None and math.isfinite(t["position_net_pnl"])
    ]
    # Reading every table also verifies the hashes of all referenced chunks.
    sessions = []
    for batch in ledger.iter_batches("account_state"):
        sessions.extend(batch.to_pylist())
    breaches = sum(batch.num_rows for batch in ledger.iter_batches("breach_events"))
    cost_rows = [(t["pnl"], t["net_pnl"]) for t in trades]
    costs = (
        sum(float(gross) - float(net) for gross, net in cost_rows)
        if cost_rows
        and all(
            g is not None and n is not None and math.isfinite(g) and math.isfinite(n)
            for g, n in cost_rows
        )
        else None
    )
    session_equity = {}
    for row in sessions:
        if (
            row["session_id"] is not None
            and row["equity"] is not None
            and math.isfinite(row["equity"])
        ):
            session_equity[str(row["session_id"])] = row["equity"]
    manifest = (run / "run_manifest.json").resolve()
    require(manifest.is_relative_to(run), "run manifest escapes run directory")
    run_identity: dict[str, Any] | None = None
    if manifest.is_file() and manifest.stat().st_size <= 2 * 1024 * 1024:
        document = json.loads(manifest.read_text())
        from .admission import _registry

        records = [
            r
            for r in _registry(root.resolve()).get("result_runs", [])
            if r.get("run") == run.relative_to(root.resolve()).as_posix()
        ]
        required = ("source", "datasets", "split", "execution_protocol", "metrics_protocol")
        # A ledger and a freely editable manifest do not establish common run ownership.
        # Require an independently registered binding before exposing comparison identity.
        if (
            len(records) == 1
            and records[0].get("ledger_sha256") == ledger.identity
            and records[0].get("run_manifest_sha256") == file_sha256(manifest)
            and document.get("manifest_version") == 7
            and all(isinstance(document.get(k), dict) and document[k] for k in required)
            and document["source"].get("available") is True
            and not document["source"].get("dirty_files")
            and bool(re.fullmatch(r"[a-f0-9]{40,64}", str(document["source"].get("head", ""))))
            and isinstance(records[0].get("comparison_contract"), dict)
            and all(
                records[0]["comparison_contract"].get(k)
                for k in ("study_revision", "risk", "cost", "seed_protocol", "allowed_differences")
            )
            and all(
                isinstance(document["datasets"].get(k), dict)
                and bool(
                    re.fullmatch(r"[a-f0-9]{64}", str(document["datasets"][k].get("sha256", "")))
                )
                for k in ("train_bars", "train_features", "test_bars", "test_features")
            )
            and type(document.get("seed")) is int
            and records[0].get("seed") == document["seed"]
        ):
            comparison = {k: document[k] for k in required}
            comparison["contract"] = records[0]["comparison_contract"]
            run_identity = {
                "seed": document["seed"],
                "comparison_sha256": hashlib.sha256(
                    json.dumps(comparison, sort_keys=True).encode()
                ).hexdigest(),
                "config_sha256": (document.get("config") or {}).get("sha256"),
            }
    standard = None
    if full_curve and not missing_equity:
        from evaluation.metrics.performance import compute_metrics

        standard = asdict(
            compute_metrics(
                full_curve,
                ledger.spec.initial_balance,
                trade_pnls=pnls if ledger.trades_completion_marker_recorded else None,
                periods_per_year=ledger.spec.periods_per_year,
                breach_count=breaches,
                n_sessions=ledger.spec.n_sessions,
                n_breach_sessions=ledger.spec.n_breach_sessions,
                account_state_trace=sessions if ledger.spec.account_state_trace_complete else None,
                breach_events=[
                    {"session_id": row["session_id"]}
                    for batch in ledger.iter_batches("breach_events")
                    for row in batch.to_pylist()
                ]
                if ledger.breach_events_recorded
                else None,
                completed_data_split=ledger.spec.completed_data_split,
            )
        )
    if standard is not None and not ledger.trades_completion_marker_recorded:
        for key in (
            "n_trades",
            "win_rate",
            "expectancy",
            "profit_factor",
            "avg_trade",
            "max_consec_loss",
        ):
            standard[key] = None
    turnover = (
        standard["turnover"]
        if standard is not None
        and ledger.trades_completion_marker_recorded
        and len(pnls) == len(complete)
        else None
    )
    uncertainty = None
    if (
        run_identity is not None
        and full_curve
        and not missing_equity
        and len(pnls) == len(complete)
    ):
        protocol = records[0]["comparison_contract"].get("uncertainty")
        if isinstance(protocol, dict) and protocol.get("method") == "within_path_block_bootstrap":
            n, seed, level = protocol.get("n_boot"), protocol.get("seed"), protocol.get("level")
            require(
                type(n) is int
                and 1 <= n <= 1000
                and type(seed) is int
                and isinstance(level, (int, float))
                and 0 < level < 1
                and n * len(full_curve) <= 2_000_000,
                "unsupported uncertainty budget",
            )
            if (
                not isinstance(n, int)
                or not isinstance(seed, int)
                or not isinstance(level, (int, float))
            ):
                raise ValueError("unsupported uncertainty budget")
            import numpy as np

            from evaluation.metrics.bootstrap import metrics_with_ci

            if all(value > 0 for value in full_curve):
                intervals = metrics_with_ci(
                    np.asarray(full_curve, dtype=np.float64),
                    np.asarray(pnls, dtype=np.float64),
                    periods_per_year=ledger.spec.periods_per_year,
                    n_boot=n,
                    level=float(level),
                    rng_seed=seed,
                    initial_balance=ledger.spec.initial_balance,
                )
                uncertainty = {
                    "scope": "within_path",
                    "method": protocol["method"],
                    "seed": seed,
                    "n_boot": n,
                    "level": level,
                    "intervals": {
                        key: {k: v if math.isfinite(v) else None for k, v in asdict(ci).items()}
                        for key, ci in intervals.items()
                    },
                }
    result = {
        "run_identity": run_identity,
        "standard_metrics": standard,
        "session_equity": session_equity,
        "position_pnl_distribution": pnls[:1000],
        "missing_equity_rows": missing_equity,
        "ledger_sha256": ledger.identity,
        "run_manifest_sha256": file_sha256(manifest) if manifest.is_file() else None,
        "run": relative,
        "status": "verified_ledger",
        "completed_data_split": ledger.spec.completed_data_split,
        "account_trace_complete": ledger.spec.account_state_trace_complete,
        "metrics": {
            "initial_balance": ledger.spec.initial_balance,
            "final_equity": last,
            "net_equity_change": None if last is None else last - ledger.spec.initial_balance,
            "max_drawdown_pct": drawdown * 100 if last is not None else None,
            "trade_rows": len(trades),
            "completed_positions": len(complete)
            if ledger.trades_completion_marker_recorded
            else None,
            "position_pnl_mean": sum(pnls) / len(pnls) if pnls else None,
            "breach_events": breaches if ledger.breach_events_recorded else None,
            "activity": "no_trade" if not trades else "trades_recorded",
            "costs": costs,
            "turnover": turnover,
            "turnover_definition": "completed_positions_per_equity_bar",
            "uncertainty": uncertainty,
        },
        "equity": curve,
        "trades": trades[:1000],
        "trades_truncated": len(trades) > 1000,
        "session_rows": len(sessions),
    }
    nonfinite: dict[str, str] = {}
    safe = cast(dict[str, Any], _json_metrics(result, "", nonfinite))
    safe["nonfinite_values"] = nonfinite
    return safe


def compare_seed_pairs(root: Path, left: list[str], right: list[str]) -> dict[str, Any]:
    """Pair all recorded seeds under matching data and evaluation protocols.

    Args:
        root: Repository root containing the registered artifacts.
        left: First registered run to compare.
        right: Second registered run to compare.

    Returns:
        Paired results for matching registered seeds.
    """
    require(0 < len(left) <= 100 and 0 < len(right) <= 100, "select bounded run lists")
    sides = []
    for paths in (left, right):
        indexed = {}
        for path in paths:
            result = ledger_results(root, path)
            identity = result["run_identity"]
            require(identity is not None, "run comparison identity is unavailable")
            seed = identity["seed"]
            require(seed not in indexed, "duplicate seed")
            indexed[seed] = result
        sides.append(indexed)
    a, b = sides
    protocols = {r["run_identity"]["comparison_sha256"] for side in sides for r in side.values()}
    require(len(protocols) == 1, "run evaluation protocols differ")
    pairs = []
    for seed in sorted(set(a) | set(b)):
        left_run, right_run = a.get(seed), b.get(seed)
        lv = left_run["metrics"]["net_equity_change"] if left_run else None
        rv = right_run["metrics"]["net_equity_change"] if right_run else None
        pairs.append(
            {
                "seed": seed,
                "left": lv,
                "right": rv,
                "difference": None if lv is None or rv is None else rv - lv,
                "left_ledger": left_run["ledger_sha256"] if left_run else None,
                "right_ledger": right_run["ledger_sha256"] if right_run else None,
            }
        )
    differences = [p["difference"] for p in pairs if p["difference"] is not None]
    import statistics

    return {
        "pairs": pairs,
        "paired_count": len(differences),
        "mean_difference": statistics.mean(differences) if differences else None,
        "standard_error": statistics.stdev(differences) / math.sqrt(len(differences))
        if len(differences) >= 2
        else None,
        "inference": "descriptive_only",
        "protocol_sha256": next(iter(protocols)),
    }
