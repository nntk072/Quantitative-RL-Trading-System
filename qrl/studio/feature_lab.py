"""Unified causal model-indicator registry, safe AST evaluator, IC audit, and DuckDB store."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from artifacts.invariants import InvariantViolationError, require
from features.expressions import (
    FloatArray,
)
from features.expressions import (
    _expression_sha256 as _expression_sha256,
)
from features.expressions import (
    compute_expression_series as compute_expression_series,
)

from .database import studio_connection
from .indicators import compute_indicator_bundle

_CREATE_FEATURES_SQL = (
    "CREATE TABLE IF NOT EXISTS feature_definitions ("
    "name VARCHAR PRIMARY KEY, expression VARCHAR NOT NULL, pane VARCHAR NOT NULL, "
    "sha256 VARCHAR NOT NULL, promoted_to_rl BOOLEAN NOT NULL, "
    "description VARCHAR NOT NULL, updated_at_utc VARCHAR NOT NULL)"
)
_CREATE_RUNS_SQL = (
    "CREATE TABLE IF NOT EXISTS feature_research_runs ("
    "run_id VARCHAR PRIMARY KEY, feature_name VARCHAR NOT NULL, symbol VARCHAR NOT NULL, "
    "timeframe VARCHAR NOT NULL, causal_passed BOOLEAN NOT NULL, "
    "ic_1 DOUBLE, ic_5 DOUBLE, ic_15 DOUBLE, rank_ic_5 DOUBLE, "
    "quintile_spread_bps DOUBLE, sha256 VARCHAR NOT NULL, created_at_utc VARCHAR NOT NULL)"
)
_UPSERT_FEATURE_SQL = (
    "INSERT OR REPLACE INTO feature_definitions "
    "(name, expression, pane, sha256, promoted_to_rl, description, updated_at_utc) "
    "VALUES (?, ?, ?, ?, ?, ?, ?)"
)
_LIST_FEATURES_SQL = (
    "SELECT name, expression, pane, sha256, promoted_to_rl, description, updated_at_utc "
    "FROM feature_definitions ORDER BY name"
)
_GET_FEATURE_SQL = (
    "SELECT name, expression, pane, sha256, promoted_to_rl, description, updated_at_utc "
    "FROM feature_definitions WHERE name = ?"
)
_SET_PROMOTED_SQL = (
    "UPDATE feature_definitions SET promoted_to_rl = ?, updated_at_utc = ? WHERE name = ?"
)
_INSERT_RUN_SQL = (
    "INSERT INTO feature_research_runs "
    "(run_id, feature_name, symbol, timeframe, causal_passed, ic_1, ic_5, ic_15, "
    "rank_ic_5, quintile_spread_bps, sha256, created_at_utc, provenance_json) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
_LIST_RUNS_SQL = (
    "SELECT run_id, feature_name, symbol, timeframe, causal_passed, ic_1, ic_5, ic_15, "
    "rank_ic_5, quintile_spread_bps, sha256, created_at_utc, provenance_json "
    "FROM feature_research_runs ORDER BY created_at_utc DESC LIMIT ?"
)
_CREATE_JOURNAL_SQL = (
    "CREATE TABLE IF NOT EXISTS trade_journal ("
    "entry_id VARCHAR PRIMARY KEY, trade_id INTEGER NOT NULL, symbol VARCHAR NOT NULL, "
    "side VARCHAR NOT NULL, pnl_usd DOUBLE NOT NULL, tags VARCHAR NOT NULL, "
    "note VARCHAR NOT NULL, updated_at_utc VARCHAR NOT NULL)"
)
_UPSERT_JOURNAL_SQL = (
    "INSERT OR REPLACE INTO trade_journal "
    "(entry_id, trade_id, symbol, side, pnl_usd, tags, note, updated_at_utc) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
)
_LIST_JOURNAL_SQL = (
    "SELECT entry_id, trade_id, symbol, side, pnl_usd, tags, note, updated_at_utc, context_json "
    "FROM trade_journal ORDER BY updated_at_utc DESC LIMIT ?"
)
_CREATE_TEMPLATES_SQL = (
    "CREATE TABLE IF NOT EXISTS workspace_templates ("
    "name VARCHAR PRIMARY KEY, payload_json VARCHAR NOT NULL, updated_at_utc VARCHAR NOT NULL)"
)
_UPSERT_TEMPLATE_SQL = (
    "INSERT OR REPLACE INTO workspace_templates (name, payload_json, updated_at_utc) "
    "VALUES (?, ?, ?)"
)
_LIST_TEMPLATES_SQL = (
    "SELECT name, payload_json, updated_at_utc FROM workspace_templates ORDER BY name"
)
_CREATE_DRAWINGS_SQL = (
    "CREATE TABLE IF NOT EXISTS chart_drawings ("
    "symbol VARCHAR PRIMARY KEY, payload_json VARCHAR NOT NULL, updated_at_utc VARCHAR NOT NULL)"
)
_UPSERT_DRAWINGS_SQL = (
    "INSERT OR REPLACE INTO chart_drawings (symbol, payload_json, updated_at_utc) VALUES (?, ?, ?)"
)
_GET_DRAWINGS_SQL = "SELECT payload_json, updated_at_utc FROM chart_drawings WHERE symbol = ?"
_CREATE_SCRIPTS_SQL = (
    "CREATE TABLE IF NOT EXISTS user_scripts ("
    "name VARCHAR PRIMARY KEY, code VARCHAR NOT NULL, updated_at_utc VARCHAR NOT NULL)"
)
_UPSERT_SCRIPT_SQL = (
    "INSERT OR REPLACE INTO user_scripts (name, code, updated_at_utc) VALUES (?, ?, ?)"
)
_LIST_SCRIPTS_SQL = "SELECT name, code, updated_at_utc FROM user_scripts ORDER BY name"
_CREATE_COPY_ACCOUNTS_SQL = (
    "CREATE TABLE IF NOT EXISTS copy_accounts ("
    "account_id VARCHAR PRIMARY KEY, payload_json VARCHAR NOT NULL, updated_at_utc VARCHAR NOT NULL)"
)
_LIST_COPY_ACCOUNTS_SQL = "SELECT payload_json FROM copy_accounts ORDER BY account_id"
_CREATE_COPY_STATE_SQL = (
    "CREATE TABLE IF NOT EXISTS copy_state (id INTEGER PRIMARY KEY, payload_json VARCHAR NOT NULL)"
)
_FORBIDDEN_SQL_TOKENS = (
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "create",
    "attach",
    "copy",
    "pragma",
    "call",
    "truncate",
    "replace",
)

_BUILTIN_CAUSAL_FEATURES: tuple[dict[str, str], ...] = (
    {
        "name": "ema_fast",
        "expression": "ema(close, 20)",
        "pane": "main",
        "family": "trend",
        "description": "Causal EMA 20 (repo technical family)",
    },
    {
        "name": "ema_slow",
        "expression": "ema(close, 50)",
        "pane": "main",
        "family": "trend",
        "description": "Causal EMA 50 (repo technical family)",
    },
    {
        "name": "sma20",
        "expression": "sma(close, 20)",
        "pane": "main",
        "family": "trend",
        "description": "Causal SMA 20",
    },
    {
        "name": "vwap",
        "expression": "vwap()",
        "pane": "main",
        "family": "microstructure",
        "description": "Cumulative causal VWAP",
    },
    {
        "name": "supertrend",
        "expression": "supertrend(10, 3.0)",
        "pane": "main",
        "family": "trend",
        "description": "Causal SuperTrend (ATR 10, mult 3.0)",
    },
    {
        "name": "rsi14",
        "expression": "rsi(close, 14)",
        "pane": "sub",
        "family": "momentum",
        "description": "Wilder causal RSI 14",
    },
    {
        "name": "macd",
        "expression": "macd(close)",
        "pane": "sub",
        "family": "momentum",
        "description": "Causal MACD line (12/26)",
    },
    {
        "name": "atr14",
        "expression": "atr(14)",
        "pane": "sub",
        "family": "volatility",
        "description": "Wilder causal ATR 14",
    },
    {
        "name": "wick_ratio",
        "expression": "wick_ratio()",
        "pane": "sub",
        "family": "structure",
        "description": "Total wick fraction of bar range",
    },
    {
        "name": "vol_zscore",
        "expression": "zscore(volume, 20)",
        "pane": "sub",
        "family": "microstructure",
        "description": "Rolling 20-bar causal volume z-score",
    },
    {
        "name": "return_1",
        "expression": "roc(close, 1)",
        "pane": "sub",
        "family": "returns",
        "description": "1-bar causal percentage return",
    },
    {
        "name": "realized_vol20",
        "expression": "rolling_std(roc(close, 1), 20)",
        "pane": "sub",
        "family": "volatility",
        "description": "20-bar causal realized volatility",
    },
    {
        "name": "causal_fvg_signal",
        "expression": "causal_fvg()",
        "pane": "sub",
        "family": "ict_structure",
        "description": "Signed causal 3-bar Fair Value Gap signal (+1 bull, -1 bear, 0 none)",
    },
)


def _pearson_corr(x: FloatArray, y: FloatArray) -> float | None:
    """Compute Pearson correlation on finite overlapping observations.

    Args:
        x: First numeric series.
        y: Second numeric series.

    Returns:
        Finite correlation or ``None`` if insufficient variance/sample size.
    """
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 5:
        return None
    xv, yv = x[mask], y[mask]
    if float(np.std(xv)) <= 1e-12 or float(np.std(yv)) <= 1e-12:
        return None
    corr = float(np.corrcoef(xv, yv)[0, 1])
    return round(corr, 4) if math.isfinite(corr) else None


def _spearman_corr(x: FloatArray, y: FloatArray) -> float | None:
    """Compute Spearman rank correlation on finite overlapping observations.

    Args:
        x: First numeric series.
        y: Second numeric series.

    Returns:
        Finite rank correlation or ``None`` if insufficient variance/sample size.
    """
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 5:
        return None
    xr = np.argsort(np.argsort(x[mask])).astype(np.float64)
    yr = np.argsort(np.argsort(y[mask])).astype(np.float64)
    return _pearson_corr(xr, yr)


def evaluate_feature_research(
    candles: Sequence[Mapping[str, Any]],
    *,
    name: str,
    expression: str,
    pane: str = "sub",
) -> dict[str, Any]:
    """Run causal-leakage proof, IC/Rank-IC, quintile spread, and baseline redundancy checks.

    Args:
        candles: Chronologically ordered OHLCV bar dictionaries (minimum 20 bars).
        name: Feature identifier name.
        expression: Whitelisted causal formula expression.
        pane: Target chart pane (``main`` or ``sub``).

    Returns:
        Full research diagnostics dictionary including chart-plottable ``values``.
    """
    require(len(candles) >= 20, "at least 20 candles are required for feature research audit")
    clean_pane = "main" if pane == "main" else "sub"
    orig = np.asarray(compute_expression_series(candles, expression), dtype=np.float64)

    require(
        bool(
            np.all(
                np.isfinite(
                    [float(c[k]) for c in candles for k in ("open", "high", "low", "close")]
                )
            )
        ),
        "research candles must have finite OHLC values",
    )
    times = [int(c["time"]) for c in candles]
    require(
        all(a < b for a, b in zip(times, times[1:], strict=False)),
        "research candles must be strictly chronological",
    )
    checks: list[dict[str, Any]] = []
    max_diff = 0.0
    for cutoff in sorted({len(candles) // 4, len(candles) // 2, 3 * len(candles) // 4}):
        prefix = np.asarray(
            compute_expression_series(candles[:cutoff], expression), dtype=np.float64
        )
        altered = [dict(bar) for bar in candles]
        for idx in range(cutoff, len(altered)):
            for col in ("open", "high", "low", "close"):
                altered[idx][col] = float(altered[idx][col]) * (1.5 + idx / len(candles))
            altered[idx]["volume"] = float(altered[idx].get("volume", 0.0)) * 2.5
        perturbed = np.asarray(compute_expression_series(altered, expression), dtype=np.float64)
        local_diff = 0.0
        for candidate in (prefix, perturbed[:cutoff]):
            original = orig[:cutoff]
            if not np.array_equal(np.isfinite(original), np.isfinite(candidate)):
                local_diff = float("inf")
                break
            mask = np.isfinite(original)
            if np.any(mask):
                local_diff = max(
                    local_diff, float(np.max(np.abs(original[mask] - candidate[mask])))
                )
        max_diff = max(max_diff, local_diff)
        checks.append(
            {
                "cutoff": cutoff,
                "passed": math.isfinite(local_diff) and local_diff <= 1e-12,
                "max_diff": round(local_diff, 12) if math.isfinite(local_diff) else None,
            }
        )
    causal_passed = all(check["passed"] for check in checks)
    dataset_bytes = json.dumps(
        [
            [times[i], *[float(c.get(k, 0.0)) for k in ("open", "high", "low", "close", "volume")]]
            for i, c in enumerate(candles)
        ],
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    provenance = {
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "expression_sha256": _expression_sha256(expression),
        "protocol": "studio-exploratory-prefix-perturbation-v1",
        "cutoffs": [check["cutoff"] for check in checks],
        "evidence_status": "exploratory_unverified",
        "selection_allowed": False,
        "ic_split": "unpurged midpoint diagnostic; not a registered validation protocol",
    }

    closes = np.asarray([float(c["close"]) for c in candles], dtype=np.float64)
    ics: dict[str, float | None] = {}
    rank_ic_5: float | None = None
    quintile_spread_bps: float | None = None
    for horizon in (1, 5, 15):
        if len(closes) <= horizon + 5:
            ics[f"ic_{horizon}"] = None
            continue
        fwd = (closes[horizon:] - closes[:-horizon]) / np.where(
            np.abs(closes[:-horizon]) > 1e-12, closes[:-horizon], np.nan
        )
        feat_slice = orig[:-horizon]
        ics[f"ic_{horizon}"] = _pearson_corr(feat_slice, fwd)
        if horizon == 5:
            rank_ic_5 = _spearman_corr(feat_slice, fwd)
            mask = np.isfinite(feat_slice) & np.isfinite(fwd)
            if int(np.sum(mask)) >= 10:
                fv, rv = feat_slice[mask], fwd[mask]
                q20 = float(np.quantile(fv, 0.2))
                q80 = float(np.quantile(fv, 0.8))
                low_ret = rv[fv <= q20]
                high_ret = rv[fv >= q80]
                if low_ret.size > 0 and high_ret.size > 0:
                    quintile_spread_bps = round(
                        (float(np.mean(high_ret)) - float(np.mean(low_ret))) * 10_000.0, 2
                    )

    baseline = compute_indicator_bundle(candles)
    max_baseline_corr = 0.0
    max_baseline_name = ""
    for b_name in ("close", "ema_fast", "rsi14", "atr14", "vwap"):
        b_arr = np.asarray(baseline[b_name], dtype=np.float64)
        corr = _pearson_corr(orig, b_arr)
        if corr is not None and abs(corr) > abs(max_baseline_corr):
            max_baseline_corr = corr
            max_baseline_name = b_name

    ic_train_5: float | None = None
    ic_val_5: float | None = None
    if len(closes) > 20:
        fwd5 = (closes[5:] - closes[:-5]) / np.where(
            np.abs(closes[:-5]) > 1e-12, closes[:-5], np.nan
        )
        split = len(fwd5) // 2
        ic_train_5 = _pearson_corr(orig[:-5][:split], fwd5[:split])
        ic_val_5 = _pearson_corr(orig[:-5][split:], fwd5[split:])

    finite = orig[np.isfinite(orig)]
    nan_count = int(orig.size - finite.size)
    return {
        "name": name.strip(),
        "expression": expression.strip(),
        "pane": clean_pane,
        "sha256": _expression_sha256(expression),
        "bar_count": len(candles),
        "causal_passed": causal_passed,
        "causal_checks": checks,
        "provenance": provenance,
        "causal_max_diff": None if not math.isfinite(max_diff) else round(max_diff, 12),
        "ic_1": ics["ic_1"],
        "ic_5": ics["ic_5"],
        "ic_15": ics["ic_15"],
        "ic_train_5": ic_train_5,
        "ic_val_5": ic_val_5,
        "rank_ic_5": rank_ic_5,
        "quintile_spread_bps": quintile_spread_bps,
        "max_baseline_corr": round(max_baseline_corr, 4),
        "max_baseline_name": max_baseline_name,
        "nan_count": nan_count,
        "finite_count": int(finite.size),
        "mean": round(float(np.mean(finite)), 6) if finite.size else 0.0,
        "std": round(float(np.std(finite)), 6) if finite.size else 0.0,
        "min": round(float(np.min(finite)), 6) if finite.size else 0.0,
        "max": round(float(np.max(finite)), 6) if finite.size else 0.0,
        "latest": round(float(finite[-1]), 6) if finite.size else 0.0,
        "timestamps": [int(c["time"]) for c in candles],
        "values": [None if not math.isfinite(float(x)) else round(float(x), 6) for x in orig],
    }


class ResearchFeatureStore:
    """DuckDB-backed store for custom model indicators, research audits, and RL promotions."""

    def __init__(self, repo_root: Path) -> None:
        """Initialize the DuckDB research database under ``logs/studio/research.duckdb``.

        Args:
            repo_root: Resolved repository root directory.
        """
        self.repo_root = repo_root.resolve()
        self.db_path = (self.repo_root / "logs" / "studio" / "research.duckdb").resolve()
        require(self.db_path.is_relative_to(self.repo_root), "research db path escapes repo root")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with studio_connection(self.db_path) as conn:
            conn.execute("BEGIN TRANSACTION")
            try:
                for statement in (
                    _CREATE_FEATURES_SQL,
                    "ALTER TABLE feature_definitions ADD COLUMN IF NOT EXISTS promotion_study_id VARCHAR",
                    _CREATE_RUNS_SQL,
                    "ALTER TABLE feature_research_runs ADD COLUMN IF NOT EXISTS provenance_json VARCHAR",
                    _CREATE_JOURNAL_SQL,
                    "ALTER TABLE trade_journal ADD COLUMN IF NOT EXISTS context_json VARCHAR",
                    _CREATE_TEMPLATES_SQL,
                    _CREATE_DRAWINGS_SQL,
                    _CREATE_SCRIPTS_SQL,
                    _CREATE_COPY_ACCOUNTS_SQL,
                    _CREATE_COPY_STATE_SQL,
                ):
                    conn.execute(statement)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def register_feature(
        self,
        *,
        name: str,
        expression: str,
        pane: str = "sub",
        description: str = "",
        promoted_to_rl: bool = False,
    ) -> dict[str, Any]:
        """Validate and persist a custom causal model indicator definition.

        Args:
            name: Alphanumeric identifier name.
            expression: Whitelisted causal formula expression.
            pane: Target chart pane (``main`` or ``sub``).
            description: Optional human-readable description.
            promoted_to_rl: Initial RL promotion flag.

        Returns:
            Persisted feature metadata dictionary.
        """
        require(not promoted_to_rl, "Promotion requires verified research evidence")
        clean_name = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name.strip())
        require(bool(clean_name), "feature name must contain alphanumeric characters")
        clean_expr = expression.strip()
        require(bool(clean_expr), "expression must be non-empty")
        # Dry-parse expression on a tiny synthetic bar sequence to reject unsafe AST immediately.
        sample = [
            {
                "open": 100.0 + i,
                "high": 101.0 + i,
                "low": 99.0 + i,
                "close": 100.5 + i,
                "volume": 10.0 + i,
            }
            for i in range(5)
        ]
        compute_expression_series(sample, clean_expr)
        clean_pane = "main" if pane == "main" else "sub"
        digest = _expression_sha256(clean_expr)
        now = datetime.now(UTC).isoformat()
        with studio_connection(self.db_path) as conn:
            conn.execute(
                _UPSERT_FEATURE_SQL,
                [
                    clean_name,
                    clean_expr,
                    clean_pane,
                    digest,
                    bool(promoted_to_rl),
                    description.strip(),
                    now,
                ],
            )
        return {
            "name": clean_name,
            "expression": clean_expr,
            "pane": clean_pane,
            "sha256": digest,
            "promoted_to_rl": bool(promoted_to_rl),
            "description": description.strip(),
            "source": "custom_duckdb",
            "updated_at_utc": now,
        }

    def list_features(self) -> list[dict[str, Any]]:
        """Return built-in repo causal features merged with custom DuckDB definitions.

        Returns:
            Ordered list of feature definition dictionaries.
        """
        with studio_connection(self.db_path, read_only=True) as conn:
            rows = conn.execute(_LIST_FEATURES_SQL).fetchall()
            approvals = dict(
                conn.execute("SELECT name, promotion_study_id FROM feature_definitions").fetchall()
            )
        custom_by_name: dict[str, dict[str, Any]] = {}
        for row in rows:
            custom_by_name[str(row[0])] = {
                "name": str(row[0]),
                "expression": str(row[1]),
                "pane": str(row[2]),
                "sha256": str(row[3]),
                "promoted_to_rl": bool(row[4]) and bool(approvals.get(row[0])),
                "promotion_study_id": approvals.get(row[0]),
                "description": str(row[5]),
                "source": "custom_duckdb",
                "updated_at_utc": str(row[6]),
            }
        merged: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in _BUILTIN_CAUSAL_FEATURES:
            name = item["name"]
            seen.add(name)
            if name in custom_by_name:
                merged.append(custom_by_name[name])
            else:
                merged.append(
                    {
                        "name": name,
                        "expression": item["expression"],
                        "pane": item["pane"],
                        "family": item["family"],
                        "sha256": _expression_sha256(item["expression"]),
                        "promoted_to_rl": False,
                        "description": item["description"],
                        "source": "repo_causal",
                    }
                )
        for name, item in sorted(custom_by_name.items()):
            if name not in seen:
                merged.append(item)
        return merged

    def promote_feature(
        self, *, name: str, promoted: bool = True, study_id: str | None = None
    ) -> dict[str, Any]:
        """Toggle RL/Strategy promotion flag for a built-in or custom feature.

        Args:
            name: Feature identifier name.
            promoted: Target promotion state.
            study_id: Operator-registered study used to verify promotion.

        Returns:
            Updated promoted feature summary and exported manifest path.
        """
        clean_name = name.strip()
        require(bool(clean_name), "feature name must be non-empty")
        if promoted:
            import re

            require(
                bool(re.fullmatch(r"[a-z][a-z0-9_]{0,55}", clean_name)),
                "promoted feature names must be lowercase identifiers",
            )
        now = datetime.now(UTC).isoformat()
        with studio_connection(self.db_path) as conn:
            existing = conn.execute(_GET_FEATURE_SQL, [clean_name]).fetchone()
            if promoted:
                from artifacts.atomic import write_json_atomic

                from .feature_evidence import verify_feature_promotion

                require(
                    existing is not None and bool(study_id),
                    "Promotion requires registered feature evidence",
                )
                evidence = verify_feature_promotion(
                    self.repo_root,
                    study_id=str(study_id),
                    name=clean_name,
                    expression=str(existing[1]),
                )
                target = (
                    self.repo_root
                    / "logs/studio/feature-evidence"
                    / (evidence["evidence_sha256"] + ".json")
                )
                write_json_atomic(target, evidence)
            if existing is not None:
                conn.execute(_SET_PROMOTED_SQL, [bool(promoted), now, clean_name])
                conn.execute(
                    "UPDATE feature_definitions SET promotion_study_id = ? WHERE name = ?",
                    [study_id if promoted else None, clean_name],
                )
            else:
                builtin = next(
                    (x for x in _BUILTIN_CAUSAL_FEATURES if x["name"] == clean_name), None
                )
                require(builtin is not None, "unknown feature name", context={"name": clean_name})
                if builtin is None:
                    raise InvariantViolationError("unknown feature name")
                conn.execute(
                    _UPSERT_FEATURE_SQL,
                    [
                        clean_name,
                        builtin["expression"],
                        builtin["pane"],
                        _expression_sha256(builtin["expression"]),
                        bool(promoted),
                        builtin["description"],
                        now,
                    ],
                )
        exported = self.export_promoted_config()
        return {"name": clean_name, "promoted_to_rl": bool(promoted), "export_path": exported}

    def export_promoted_config(self) -> str:
        """Write the current promoted feature set to ``logs/studio/promoted_features.json``.

        Returns:
            Repository-relative POSIX path to the exported JSON manifest.
        """
        promoted = [f for f in self.list_features() if f.get("promoted_to_rl")]
        bindings = []
        if promoted:
            from .feature_evidence import verify_feature_promotion

            for feature in promoted:
                require(bool(feature.get("promotion_study_id")), "promoted feature lacks evidence")
                evidence = verify_feature_promotion(
                    self.repo_root,
                    study_id=feature["promotion_study_id"],
                    name=feature["name"],
                    expression=feature["expression"],
                )
                name = feature["name"]
                bindings.append(
                    {
                        "name": name if name.startswith("studio_") else f"studio_{name}",
                        "expression": feature["expression"],
                        "timeframe": evidence["timeframe"],
                        "study_id": feature["promotion_study_id"],
                        "evidence_sha256": evidence["evidence_sha256"],
                        "expression_sha256": evidence["expression_sha256"],
                    }
                )
            from features.promoted import expression_bindings

            expression_bindings(bindings)
        out_path = (self.repo_root / "logs" / "studio" / "promoted_features.json").resolve()
        require(out_path.is_relative_to(self.repo_root), "export path escapes repo root")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "count": len(promoted),
            "expressions": bindings,
            "features": [
                {
                    "name": f["name"],
                    "expression": f["expression"],
                    "pane": f["pane"],
                    "sha256": f["sha256"],
                }
                for f in promoted
            ],
        }
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out_path.relative_to(self.repo_root).as_posix()

    def record_research_run(
        self,
        audit: Mapping[str, Any],
        *,
        symbol: str,
        timeframe: str,
    ) -> str:
        """Persist one feature causal/IC research audit run to DuckDB.

        Args:
            audit: Output dictionary from :func:`evaluate_feature_research`.
            symbol: Instrument symbol evaluated.
            timeframe: Bar timeframe evaluated.

        Returns:
            Generated ``run_id`` string.
        """
        run_id = uuid.uuid4().hex[:12]
        now = datetime.now(UTC).isoformat()
        with studio_connection(self.db_path) as conn:
            conn.execute(
                _INSERT_RUN_SQL,
                [
                    run_id,
                    str(audit["name"]),
                    symbol.strip(),
                    timeframe.strip(),
                    bool(audit["causal_passed"]),
                    audit.get("ic_1"),
                    audit.get("ic_5"),
                    audit.get("ic_15"),
                    audit.get("rank_ic_5"),
                    audit.get("quintile_spread_bps"),
                    str(audit["sha256"]),
                    now,
                    json.dumps(
                        audit.get("provenance", {"evidence_status": "unknown"}), sort_keys=True
                    ),
                ],
            )
        return run_id

    def list_research_runs(self, *, limit: int = 30) -> list[dict[str, Any]]:
        """List recent feature research audit runs stored in DuckDB.

        Args:
            limit: Maximum number of runs to return.

        Returns:
            List of research audit summary dictionaries.
        """
        safe_limit = max(1, min(200, int(limit)))
        with studio_connection(self.db_path, read_only=True) as conn:
            rows = conn.execute(_LIST_RUNS_SQL, [safe_limit]).fetchall()
        return [
            {
                "run_id": str(r[0]),
                "feature_name": str(r[1]),
                "symbol": str(r[2]),
                "timeframe": str(r[3]),
                "causal_passed": bool(r[4]),
                "ic_1": r[5],
                "ic_5": r[6],
                "ic_15": r[7],
                "rank_ic_5": r[8],
                "quintile_spread_bps": r[9],
                "sha256": str(r[10]),
                "created_at_utc": str(r[11]),
                "provenance": json.loads(str(r[12])) if r[12] else {"evidence_status": "unknown"},
            }
            for r in rows
        ]

    def compute_custom_indicators(
        self,
        candles: Sequence[Mapping[str, Any]],
    ) -> dict[str, list[float]]:
        """Compute all registered custom DuckDB features for Strategy Builder integration.

        Args:
            candles: Chronologically ordered OHLCV bar dictionaries.

        Returns:
            Mapping from custom feature name to aligned float series.
        """
        out: dict[str, list[float]] = {}
        if not candles:
            return out
        for feat in self.list_features():
            if feat.get("source") != "custom_duckdb":
                continue
            try:
                out[str(feat["name"])] = compute_expression_series(candles, str(feat["expression"]))
            except Exception:
                continue
        return out

    def save_journal_entry(
        self,
        *,
        trade_id: int,
        symbol: str,
        side: str,
        pnl_usd: float,
        tags: str = "",
        note: str = "",
        context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist a trade journal annotation in DuckDB.

        Args:
            trade_id: Associated trade identifier.
            symbol: Instrument ticker symbol.
            side: Trade side (``long`` or ``short``).
            pnl_usd: Realized PnL in USD.
            tags: Comma-separated setup tags.
            note: Free-form post-trade review note.
            context: Verified historical trade identity, when available.

        Returns:
            Saved journal record dictionary.
        """
        entry_id = (
            str(context["decision_id"])
            if context and context.get("decision_id")
            else f"{symbol.strip().upper()}_{int(trade_id)}"
        )
        now = datetime.now(UTC).isoformat()
        with studio_connection(self.db_path) as conn:
            conn.execute(
                _UPSERT_JOURNAL_SQL,
                [
                    entry_id,
                    int(trade_id),
                    symbol.strip(),
                    side.strip(),
                    float(pnl_usd),
                    tags.strip(),
                    note.strip(),
                    now,
                ],
            )
            if context:
                conn.execute(
                    "UPDATE trade_journal SET context_json = ? WHERE entry_id = ?",
                    [json.dumps(context, sort_keys=True), entry_id],
                )
        return {
            "entry_id": entry_id,
            "trade_id": int(trade_id),
            "symbol": symbol.strip(),
            "side": side.strip(),
            "pnl_usd": float(pnl_usd),
            "tags": tags.strip(),
            "note": note.strip(),
            "updated_at_utc": now,
            "context": dict(context) if context else None,
        }

    def list_journal_entries(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """List saved trade journal annotations from DuckDB.

        Args:
            limit: Maximum number of entries returned.

        Returns:
            List of journal entry dicts sorted newest first.
        """
        safe_limit = max(1, min(500, int(limit)))
        with studio_connection(self.db_path, read_only=True) as conn:
            rows = conn.execute(_LIST_JOURNAL_SQL, [safe_limit]).fetchall()
        return [
            {
                "entry_id": str(r[0]),
                "trade_id": int(r[1]),
                "symbol": str(r[2]),
                "side": str(r[3]),
                "pnl_usd": float(r[4]),
                "tags": str(r[5]),
                "note": str(r[6]),
                "updated_at_utc": str(r[7]),
                "context": json.loads(r[8]) if r[8] else None,
            }
            for r in rows
        ]

    def save_template(self, *, name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Persist a named chart workspace template in DuckDB.

        Args:
            name: Template display name.
            payload: JSON-serializable workspace layout configuration.

        Returns:
            Saved template metadata dictionary.
        """
        clean_name = name.strip()
        require(bool(clean_name), "template name must be non-empty")
        now = datetime.now(UTC).isoformat()
        raw_json = json.dumps(dict(payload), sort_keys=True)
        with studio_connection(self.db_path) as conn:
            conn.execute(_UPSERT_TEMPLATE_SQL, [clean_name, raw_json, now])
        return {"name": clean_name, "updated_at_utc": now}

    def list_templates(self) -> list[dict[str, Any]]:
        """List saved workspace templates from DuckDB.

        Returns:
            List of template dicts including parsed ``payload``.
        """
        with studio_connection(self.db_path, read_only=True) as conn:
            rows = conn.execute(_LIST_TEMPLATES_SQL).fetchall()
        return [
            {
                "name": str(r[0]),
                "payload": json.loads(str(r[1])),
                "updated_at_utc": str(r[2]),
            }
            for r in rows
        ]

    def save_drawings(
        self, *, symbol: str, drawings: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        """Persist chart drawing overlays for a symbol in DuckDB.

        Args:
            symbol: Instrument ticker symbol (case-insensitive key).
            drawings: List of serialized overlay dictionaries.

        Returns:
            Saved metadata dictionary including ``symbol``, ``count``, and timestamp.
        """
        clean_sym = symbol.strip().upper()
        require(bool(clean_sym), "symbol must be non-empty")
        now = datetime.now(UTC).isoformat()
        payload = [dict(item) for item in drawings]
        raw_json = json.dumps(payload, sort_keys=True)
        with studio_connection(self.db_path) as conn:
            conn.execute(_UPSERT_DRAWINGS_SQL, [clean_sym, raw_json, now])
        return {"symbol": clean_sym, "count": len(payload), "updated_at_utc": now}

    def load_drawings(self, *, symbol: str) -> dict[str, Any]:
        """Load persisted chart drawing overlays for a symbol from DuckDB.

        Args:
            symbol: Instrument ticker symbol (case-insensitive key).

        Returns:
            Dictionary with ``symbol``, ``drawings`` list, and ``updated_at_utc``.
        """
        clean_sym = symbol.strip().upper()
        require(bool(clean_sym), "symbol must be non-empty")
        with studio_connection(self.db_path, read_only=True) as conn:
            row = conn.execute(_GET_DRAWINGS_SQL, [clean_sym]).fetchone()
        if row is None:
            return {"symbol": clean_sym, "drawings": [], "updated_at_utc": None}
        parsed = json.loads(str(row[0]))
        return {
            "symbol": clean_sym,
            "drawings": parsed if isinstance(parsed, list) else [],
            "updated_at_utc": str(row[1]),
        }

    def save_script(self, *, name: str, code: str) -> dict[str, Any]:
        """Persist a named user QRL script in DuckDB.

        Args:
            name: Script display name.
            code: Raw script source code.

        Returns:
            Saved metadata dictionary including ``name`` and ``updated_at_utc``.
        """
        clean_name = name.strip()
        require(bool(clean_name), "script name must be non-empty")
        require(bool(code.strip()), "script code must be non-empty")
        now = datetime.now(UTC).isoformat()
        with studio_connection(self.db_path) as conn:
            conn.execute(_UPSERT_SCRIPT_SQL, [clean_name, code, now])
        return {"name": clean_name, "updated_at_utc": now}

    def list_scripts(self) -> list[dict[str, Any]]:
        """List saved user QRL scripts from DuckDB.

        Returns:
            Ordered list of dictionaries with ``name``, ``code``, and ``updated_at_utc``.
        """
        with studio_connection(self.db_path, read_only=True) as conn:
            rows = conn.execute(_LIST_SCRIPTS_SQL).fetchall()
        return [{"name": str(r[0]), "code": str(r[1]), "updated_at_utc": str(r[2])} for r in rows]

    def delete_script(self, name: str) -> bool:
        """Delete a saved user QRL script from DuckDB.

        Args:
            name: Script display name.

        Returns:
            ``True`` if a matching row was removed.
        """
        clean_name = name.strip()
        require(bool(clean_name), "script name must be non-empty")
        with studio_connection(self.db_path) as conn:
            existing = conn.execute(
                "SELECT 1 FROM user_scripts WHERE name = ?", [clean_name]
            ).fetchone()
            if existing is None:
                return False
            conn.execute("DELETE FROM user_scripts WHERE name = ?", [clean_name])
        return True

    def delete_feature(self, name: str) -> bool:
        """Delete a custom feature definition from DuckDB.

        Args:
            name: Feature identifier name.

        Returns:
            ``True`` if a matching row was deleted.
        """
        clean_name = name.strip()
        require(bool(clean_name), "feature name must be non-empty")
        with studio_connection(self.db_path) as conn:
            existing = conn.execute(_GET_FEATURE_SQL, [clean_name]).fetchone()
            if existing is None:
                return False
            conn.execute("DELETE FROM feature_definitions WHERE name = ?", [clean_name])
        return True

    def load_copy_state(self) -> dict[str, Any] | None:
        """Read the most recent paper copy ledger, if one has been recorded.

        Returns:
            Most recent copy ledger, or None if absent.
        """
        with studio_connection(self.db_path, read_only=True) as conn:
            row = conn.execute("SELECT payload_json FROM copy_state WHERE id = 1").fetchone()
        return json.loads(row[0]) if row else None

    def list_copy_accounts(self) -> list[dict[str, Any]]:
        """Load persisted copy-trader account profiles from DuckDB.

        Returns:
            List of deserialized account dictionaries.
        """
        with studio_connection(self.db_path, read_only=True) as conn:
            rows = conn.execute(_LIST_COPY_ACCOUNTS_SQL).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            parsed = json.loads(str(row[0]))
            if isinstance(parsed, dict):
                out.append(parsed)
        return out

    def query_readonly_sql(self, sql: str, *, limit: int = 100) -> dict[str, Any]:
        """Execute a strictly read-only ``SELECT`` / ``WITH`` query against Research DuckDB.

        Args:
            sql: Single SQL query string.
            limit: Maximum number of rows returned.

        Returns:
            Dictionary with ``columns``, ``rows``, and ``row_count``.

        Raises:
            InvariantViolationError: If the SQL contains mutating statements or multiple statements.
        """
        clean = sql.strip().rstrip(";").strip()
        require(bool(clean), "SQL query must be non-empty")
        require(";" not in clean, "only a single SQL statement is allowed")
        lowered = clean.lower()
        require(
            lowered.startswith("select") or lowered.startswith("with"),
            "only read-only SELECT or WITH queries are permitted",
        )
        for tok in _FORBIDDEN_SQL_TOKENS:
            require(
                f" {tok} " not in f" {lowered} " and not lowered.startswith(f"{tok} "),
                f"forbidden SQL keyword: {tok}",
            )
        safe_limit = max(1, min(500, int(limit)))
        with studio_connection(self.db_path, read_only=True) as conn:
            cur = conn.execute(clean)
            cols = [desc[0] for desc in (cur.description or [])]
            fetched = cur.fetchmany(safe_limit)
        rows = [
            [
                None if v is None else str(v) if not isinstance(v, (int, float, bool)) else v
                for v in r
            ]
            for r in fetched
        ]
        return {"columns": cols, "rows": rows, "row_count": len(rows)}


def screen_all_features(
    candles: Sequence[Mapping[str, Any]],
    store: ResearchFeatureStore,
    *,
    symbol: str = "US100.cash",
    timeframe: str = "M15",
) -> list[dict[str, Any]]:
    """Batch-audit and rank every registered causal feature by absolute Rank-IC.

    Args:
        candles: Chronologically ordered OHLCV candle dicts (minimum 20 bars).
        store: Active :class:`ResearchFeatureStore`.
        symbol: Instrument symbol recorded with audit runs.
        timeframe: Bar timeframe recorded with audit runs.

    Returns:
        Ranked list of compact research summary dictionaries.
    """
    results: list[dict[str, Any]] = []
    for feat in store.list_features():
        try:
            audit = evaluate_feature_research(
                candles,
                name=str(feat["name"]),
                expression=str(feat["expression"]),
                pane=str(feat.get("pane", "sub")),
            )
            store.record_research_run(audit, symbol=symbol, timeframe=timeframe)
            results.append(
                {
                    "name": audit["name"],
                    "expression": audit["expression"],
                    "pane": audit["pane"],
                    "source": feat.get("source", "repo_causal"),
                    "promoted_to_rl": bool(feat.get("promoted_to_rl", False)),
                    "causal_passed": audit["causal_passed"],
                    "ic_1": audit["ic_1"],
                    "ic_5": audit["ic_5"],
                    "ic_train_5": audit["ic_train_5"],
                    "ic_val_5": audit["ic_val_5"],
                    "rank_ic_5": audit["rank_ic_5"],
                    "quintile_spread_bps": audit["quintile_spread_bps"],
                    "max_baseline_corr": audit["max_baseline_corr"],
                    "max_baseline_name": audit["max_baseline_name"],
                }
            )
        except Exception:
            continue
    results.sort(
        key=lambda r: (
            1 if r["causal_passed"] else 0,
            abs(float(r["rank_ic_5"])) if r["rank_ic_5"] is not None else -1.0,
        ),
        reverse=True,
    )
    return results
