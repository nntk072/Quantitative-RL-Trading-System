"""Consolidate verified local run evidence into JSON, HTML and optional analytical data."""

from __future__ import annotations

import html
import importlib
import json
from pathlib import Path
from typing import Any

from tools.quality.local_checks.run_evidence import (
    OUTPUT,
    read_quality_json,
    verify_quality_manifest,
    write_quality_json,
)


def collect_quality_history(
    branch: str | None, commit: str | None, action: str | None
) -> list[dict[str, Any]]:
    """Read existing immutable run manifests; mark invalid evidence instead of treating it as clean.

    Args:
        branch: Keep only manifests whose ``source_branch`` equals this value. ``None`` or an empty
            string applies no branch filter.
        commit: Keep only manifests whose ``source_commit`` equals this value. ``None`` or an empty
            string applies no commit filter.
        action: Keep only manifests whose ``action`` equals this value. ``None`` or an empty string
            applies no action filter.

    Returns:
        One dictionary per ``OUTPUT/*/manifest.json`` file that passes the filters, in sorted path
        order. A manifest that passes ``verify_quality_manifest`` contributes its fields with
        ``integrity`` set to ``"verified"``. A manifest that cannot be read, verified, or parsed
        contributes ``manifest``, ``integrity`` set to ``"invalid"``, ``execution_status`` set to
        ``"unavailable"``, and ``error``.
    """
    result = []
    for path in sorted(OUTPUT.glob("*/manifest.json")):
        try:
            row = read_quality_json(path)
            if branch and row.get("source_branch") != branch:
                continue
            if commit and row.get("source_commit") != commit:
                continue
            if action and row.get("action") != action:
                continue
            verify_quality_manifest(path)
            result.append({"manifest": str(path), "integrity": "verified", **row})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            result.append(
                {
                    "manifest": str(path),
                    "integrity": "invalid",
                    "execution_status": "unavailable",
                    "error": str(exc),
                }
            )
    return result


def _history_metric_rows(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten coverage metrics with package and commit identities, preserving null ratios."""
    rows = []
    for run in history:
        if run["integrity"] != "verified":
            continue
        result = run.get("result", {})
        summary = result.get("summary") or result.get("analysis", {}).get("summary")
        if not isinstance(summary, dict) or not {"overall", "packages"}.issubset(summary):
            continue
        for name, values in {"overall": summary["overall"], **summary["packages"]}.items():
            rows.append(
                {
                    "run_id": run["run_id"],
                    "commit": run["source_commit"],
                    "branch": run["source_branch"],
                    "scope": result.get("scope"),
                    "package": name,
                    "statement_ratio": values.get("line_ratio"),
                    "branch_ratio": values.get("branch_ratio"),
                }
            )
    return rows


def _consolidate_domain_summaries(history: list[dict[str, Any]]) -> dict[str, Any]:
    """Consolidate latest verified domain evidence without substituting zeros for missing data."""
    latest: dict[str, dict[str, Any]] = {}
    for run in history:
        if run.get("integrity") != "verified":
            continue
        action = run.get("action")
        if action:
            latest[str(action)] = run

    def _entry(action: str) -> dict[str, Any] | None:
        """Return normalized latest run metadata for a given action."""
        run = latest.get(action)
        if not run:
            return None
        return {
            "run_id": run.get("run_id"),
            "source_commit": run.get("source_commit"),
            "execution_status": run.get("execution_status"),
            "result": run.get("result", {}),
        }

    sem = _entry("semantic")
    mut = _entry("mutation") or _entry("mutation-import")
    sta = _entry("static")
    cov = _entry("coverage") or _entry("coverage-diff")
    sbo = _entry("sbom")
    dbt = _entry("debt")
    prp = _entry("properties")
    fuz = _entry("fuzz")

    return {
        "coverage": {
            "run_id": cov["run_id"],
            "status": cov["execution_status"],
            "scope": cov["result"].get("scope"),
            "summary": cov["result"].get("summary")
            or cov["result"].get("analysis", {}).get("summary"),
        }
        if cov
        else None,
        "scientific_scenarios": {
            "run_id": sem["run_id"],
            "status": sem["execution_status"],
            "platform": sem["result"].get("validation_platform"),
            "counts": sem["result"].get("counts"),
        }
        if sem
        else None,
        "static_security": {
            "run_id": sta["run_id"],
            "status": sta["execution_status"],
            "tools": {
                k: {
                    "status": v.get("status"),
                    "findings_count": v.get("findings_count"),
                    "skipped_count": v.get("skipped_count"),
                    "database_provenance": v.get("database_provenance"),
                }
                for k, v in sta["result"].get("tools", {}).items()
            },
        }
        if sta
        else None,
        "mutation": {
            "run_id": mut["run_id"],
            "status": mut["execution_status"],
            "summary": mut["result"].get("summary"),
        }
        if mut
        else None,
        "sbom": {
            "run_id": sbo["run_id"],
            "status": sbo["execution_status"],
            "format": sbo["result"].get("format"),
            "locked_count": sbo["result"].get("locked_count"),
            "installed_count": sbo["result"].get("installed_count"),
            "unrepresented_installed": sbo["result"].get("unrepresented_installed"),
            "non_pypi_packages": sbo["result"].get("non_pypi_packages"),
        }
        if sbo
        else None,
        "debt": {
            "run_id": dbt["run_id"],
            "status": dbt["execution_status"],
            "findings_count": dbt["result"].get("findings_count"),
        }
        if dbt
        else None,
        "properties": {"run_id": prp["run_id"], "status": prp["execution_status"]} if prp else None,
        "fuzz": {"run_id": fuz["run_id"], "status": fuz["execution_status"]} if fuz else None,
    }


def generate_quality_dashboard(
    out: Path, branch: str | None, commit: str | None, action: str | None, parquet: bool
) -> dict[str, Any]:
    """Generate static evidence reports and optional DuckDB/Parquet tables from actual results.

    Args:
        out: Directory for ``history.json``, ``metrics.json``, ``summaries.json``, and
            ``index.html``. When ``parquet`` is true it also receives ``quality.duckdb``,
            ``coverage.parquet``, and ``runs.parquet``.
        branch: Branch filter passed to ``collect_quality_history``.
        commit: Commit filter passed to ``collect_quality_history``.
        action: Action filter passed to ``collect_quality_history``.
        parquet: When ``True``, write the DuckDB database and Parquet copies of the coverage and run
            tables. This requires the ``duckdb`` package.

    Returns:
        Dictionary with ``status`` ``"ok"`` and the counts ``runs``, ``metric_rows``, and
        ``invalid_runs`` (runs whose integrity is not ``"verified"``), plus ``html`` (path of the
        report) and ``parquet`` (the flag). When ``parquet`` is true but ``duckdb`` cannot be
        imported, the status is ``"missing_tool"`` with ``html`` and ``reason``. The HTML and JSON
        files are written before that check.
    """
    history = collect_quality_history(branch, commit, action)
    metrics = _history_metric_rows(history)
    summaries = _consolidate_domain_summaries(history)
    write_quality_json(out / "history.json", history)
    write_quality_json(out / "metrics.json", metrics)
    write_quality_json(out / "summaries.json", summaries)
    columns = (
        "run_id",
        "source_branch",
        "source_commit",
        "action",
        "started_at",
        "execution_status",
        "integrity",
    )
    header = "".join(f"<th>{html.escape(key)}</th>" for key in columns)
    body = "".join(
        "<tr>"
        + "".join(
            "<td>" + html.escape(str(row.get(key, "unavailable"))) + "</td>" for key in columns
        )
        + "</tr>"
        for row in reversed(history)
    )
    metric_rows = "".join(
        "<tr>"
        + "".join(
            "<td>" + html.escape(str(row.get(key, "unavailable"))) + "</td>"
            for key in ("run_id", "package", "scope", "statement_ratio", "branch_ratio")
        )
        + "</tr>"
        for row in metrics
    )
    details = html.escape(json.dumps(history, indent=2, ensure_ascii=True))
    (out / "index.html").write_text(
        "<!doctype html><html lang='en'><meta charset='utf-8'>"
        "<title>Quant quality evidence</title><style>body{font:15px system-ui;margin:2rem;max-width:120rem}"
        "table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:.5rem;border-bottom:1px solid #aaa;"
        "text-align:left;overflow-wrap:anywhere}pre{white-space:pre-wrap}</style><h1>Local quality evidence</h1>"
        "<p>Measured evidence only. Missing or invalid evidence is not a pass. Statement and branch ratios are fractions.</p>"
        "<h2>Runs</h2><table><thead><tr>"
        + header
        + "</tr></thead><tbody>"
        + body
        + "</tbody></table>"
        "<h2>Coverage by package</h2><table><thead><tr><th>Run</th><th>Package</th><th>Scope</th>"
        "<th>Statement</th><th>Branch</th></tr></thead><tbody>" + metric_rows + "</tbody></table>"
        "<details><summary>All normalized run results</summary><pre>"
        + details
        + "</pre></details></html>",
        encoding="utf-8",
    )
    if parquet:
        try:
            duckdb = importlib.import_module("duckdb")
        except ImportError:
            return {
                "status": "missing_tool",
                "html": str(out / "index.html"),
                "reason": "Install DuckDB in the selected environment",
            }
        db = duckdb.connect(str(out / "quality.duckdb"))
        try:
            db.execute(
                "create table coverage(run_id varchar, commit_sha varchar, branch varchar, scope varchar, package varchar, statement_ratio double, branch_ratio double)"
            )
            if metrics:
                db.executemany(
                    "insert into coverage values (?, ?, ?, ?, ?, ?, ?)",
                    [
                        [
                            row[k]
                            for k in (
                                "run_id",
                                "commit",
                                "branch",
                                "scope",
                                "package",
                                "statement_ratio",
                                "branch_ratio",
                            )
                        ]
                        for row in metrics
                    ],
                )
            db.execute(
                "create table runs(run_id varchar, branch varchar, commit_sha varchar, action varchar, status varchar, integrity varchar, manifest_json varchar)"
            )
            if history:
                db.executemany(
                    "insert into runs values (?, ?, ?, ?, ?, ?, ?)",
                    [
                        [
                            row.get("run_id"),
                            row.get("source_branch"),
                            row.get("source_commit"),
                            row.get("action"),
                            row.get("execution_status"),
                            row["integrity"],
                            json.dumps(row),
                        ]
                        for row in history
                    ],
                )
            for table in ("coverage", "runs"):
                destination = str(out / f"{table}.parquet").replace("'", "''")
                db.execute(f"copy {table} to '{destination}' (format parquet)")
        finally:
            db.close()
    return {
        "status": "ok",
        "runs": len(history),
        "metric_rows": len(metrics),
        "invalid_runs": sum(r["integrity"] != "verified" for r in history),
        "html": str(out / "index.html"),
        "parquet": parquet,
    }


PERFORMANCE_METRIC_REGISTRY: dict[str, dict[str, str]] = {
    "data_rows_per_s": {"unit": "rows/s", "direction": "higher"},
    "io_latency_ms": {"unit": "ms", "direction": "lower"},
    "feature_throughput_rows_s": {"unit": "rows/s", "direction": "higher"},
    "env_steps_per_s": {"unit": "steps/s", "direction": "higher"},
    "ppo_collect_fps": {"unit": "fps", "direction": "higher"},
    "ppo_update_throughput": {"unit": "updates/s", "direction": "higher"},
    "e2e_fps": {"unit": "fps", "direction": "higher"},
    "inference_latency_ms": {"unit": "ms", "direction": "lower"},
    "peak_rss_mib": {"unit": "MiB", "direction": "lower"},
    "gpu_vram_mib": {"unit": "MiB", "direction": "lower"},
    "ci_duration_s": {"unit": "s", "direction": "lower"},
}


def _extract_metric_samples(raw: Any, key: str) -> tuple[list[float], str | None]:
    """Validate scalar or repeated positive finite measurements and optional unit.

    Raises:
        ValueError: If performance samples are empty, or a comparable metric is invalid or
            nonfinite.
    """
    import math

    unit: str | None = None
    if isinstance(raw, dict):
        unit = raw.get("unit")
        raw = raw.get("samples")
    values = list(raw) if isinstance(raw, list) else [raw]
    if not values:
        raise ValueError(f"Empty performance samples for {key}")
    samples: list[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"Invalid comparable metric: {key}")
        fv = float(v)
        if not math.isfinite(fv) or fv <= 0:
            raise ValueError(f"Invalid or nonfinite comparable metric: {key}")
        samples.append(fv)
    return samples, unit


def compare_performance_evidence(
    before: Path, after: Path, metrics: dict[str, str], maximum_regression: float
) -> dict[str, Any]:
    """Compare explicitly named comparable benchmark metrics without launching benchmarks.

    Args:
        before: Imported JSON measurement file for the baseline.
        after: Imported JSON measurement file for the candidate.
        metrics: Mapping of metric key to direction, ``"higher"`` (larger is better) or ``"lower"``
            (smaller is better). Any other direction is rejected.
        maximum_regression: Largest tolerated fractional regression, in the range ``[0, 1)``.

    Returns:
        Dictionary with ``status`` (``"findings"`` when any metric's ``regressed`` flag is set,
        otherwise ``"ok"``), ``comparisons`` (one record per metric with its unit, mean before and
        after, sample counts, sample standard deviations, ``regression_fraction``, and
        ``regressed``), and a ``qualification`` note that no benchmark was executed. The regression
        fraction is ``(before - after) / before`` for higher-is-better metrics and ``(after -
        before) / before`` for lower-is-better metrics.

    Raises:
        ValueError: If the performance policy is invalid, benchmark configuration, workload,
            hardware, or a field differs, or a metric is invalid or has mismatched units.
    """
    import statistics

    if not 0 <= maximum_regression < 1 or not metrics:
        raise ValueError("Invalid performance policy")
    a, b = read_quality_json(before), read_quality_json(after)
    if a.get("benchmark_identity") != b.get("benchmark_identity") or not a.get(
        "benchmark_identity"
    ):
        raise ValueError("Benchmark configurations, workload and hardware identity must match")
    for field in ("schema_version", "protocol", "hardware", "software", "dataset", "backend"):
        if (field in a or field in b) and a.get(field) != b.get(field):
            raise ValueError(f"Benchmark {field} must match")
    comparisons = []
    for key, direction in metrics.items():
        if direction not in {"higher", "lower"}:
            raise ValueError(f"Invalid comparable metric: {key}")
        samples_a, unit_a = _extract_metric_samples(a["metrics"][key], key)
        samples_b, unit_b = _extract_metric_samples(b["metrics"][key], key)
        if unit_a != unit_b:
            raise ValueError(f"Mismatched units for metric: {key}")
        old = statistics.fmean(samples_a)
        new = statistics.fmean(samples_b)
        regression = (old - new) / old if direction == "higher" else (new - old) / old
        comparisons.append(
            {
                "metric": key,
                "unit": unit_a or PERFORMANCE_METRIC_REGISTRY.get(key, {}).get("unit"),
                "before": old,
                "after": new,
                "sample_count_before": len(samples_a),
                "sample_count_after": len(samples_b),
                "stdev_before": statistics.stdev(samples_a) if len(samples_a) >= 2 else None,
                "stdev_after": statistics.stdev(samples_b) if len(samples_b) >= 2 else None,
                "regression_fraction": regression,
                "regressed": regression > maximum_regression,
            }
        )
    return {
        "status": "findings" if any(r["regressed"] for r in comparisons) else "ok",
        "comparisons": comparisons,
        "qualification": "Imported measurements; no benchmark execution.",
    }
