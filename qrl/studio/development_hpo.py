"""Bounded registered rule-strategy HPO on development data."""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields
from pathlib import Path
from typing import Any

import pandas as pd
from omegaconf import OmegaConf

from artifacts.atomic import write_json_atomic
from artifacts.identity import file_sha256
from artifacts.invariants import require
from experiments.hpo.walkforward_hpo import SearchParamSpec, run_purged_walkforward_trials

from .admission import _development_window, _registry, _source_commit
from .strategy_builder import NoCodeStrategySpec, RuleCondition, evaluate_custom_strategy


def run_development_hpo(root: Path, study_id: str) -> dict[str, Any]:
    """Run only an operator-registered, bounded development objective.

    Args:
        root: Repository root containing the registered artifacts.
        study_id: Identifier of the registered study.

    Returns:
        Bounded development study results.
    """
    root = root.resolve()
    matches = [r for r in _registry(root).get("hpo_studies", []) if r.get("study_id") == study_id]
    require(len(matches) == 1, "unique registered HPO study required")
    record = matches[0]
    from .governance import _load_study_catalog_cached

    catalog = _load_study_catalog_cached(root)["studies"]
    require(
        any(s["id"] == study_id and s["revision"] == record.get("revision") for s in catalog),
        "HPO catalog revision differs",
    )
    require(record.get("source_commit") == _source_commit(root), "HPO source revision differs")
    paths = {}
    for key in ("config", "data"):
        path = (root / str(record.get(key + "_path", ""))).resolve()
        require(
            path.is_relative_to(root / ("config" if key == "config" else "data"))
            and path.is_file()
            and file_sha256(path) == record.get(key + "_sha256"),
            f"HPO {key} identity differs",
        )
        paths[key] = path
    require(
        paths["data"].stat().st_size <= 8 * 1024 * 1024, "interactive HPO input exceeds size limit"
    )
    cfg = OmegaConf.load(paths["config"])
    start, end = _development_window(cfg)
    from market_data.loading.bars import load_research_bars

    frame = load_research_bars(paths["data"], tz=str(cfg.data.tz))
    require(len(frame) <= 100000, "bounded normalized data required")
    stamp = pd.Series(frame.index, index=frame.index)
    require(
        stamp.is_monotonic_increasing and not stamp.duplicated().any(),
        "HPO timestamps must be chronological",
    )
    dates = stamp.dt.tz_convert(str(cfg.data.tz)).dt.date.astype(str)
    frame = frame.loc[(dates >= start) & (dates <= end)].copy()
    frame["time"] = stamp.loc[frame.index].astype("int64") // 1_000_000_000
    bars = frame.to_dict("records")
    objective = record.get("objective")
    require(
        objective in {"net_pnl_usd", "max_drawdown_pct", "sharpe_ratio"},
        "unsupported HPO objective",
    )
    params = [SearchParamSpec(**p) for p in record["param_space"]]
    require(
        all(p.name in {"stop_atr_mult", "rr_ratio", "risk_per_trade_pct"} for p in params),
        "unsupported strategy parameter",
    )
    require(
        type(record.get("n_trials")) is int and 1 <= record["n_trials"] <= 60,
        "invalid trial budget",
    )
    require(
        len(bars) * int(record["n_trials"]) * int(record["n_splits"]) <= 2_000_000,
        "HPO exceeds interactive work budget",
    )
    spec = record["strategy"]
    require(
        isinstance(spec, dict) and set(spec) <= {f.name for f in fields(NoCodeStrategySpec)},
        "unknown fixed strategy setting",
    )

    def score(values: Any, fold: Any) -> float:
        """Evaluate a parameter candidate on the held-out development fold.

        Args:
            values: Ordered parameter or feature values to validate.
            fold: Purged walk-forward fold being evaluated or resumed.

        Returns:
            Objective score on the held-out fold.
        """

        def rules(name: str) -> tuple[RuleCondition, ...]:
            """Resolve one named group of registered strategy conditions.

            Args:
                name: Name of the requested command, field, or metric.

            Returns:
                Validated conditions for the named rule group.
            """
            return tuple(RuleCondition(**r) for r in spec.get(name, []))

        fixed = {**spec, **dict(values)}
        for key in ("long_rules", "short_rules", "exit_long_rules", "exit_short_rules"):
            fixed[key] = rules(key)
        strategy = NoCodeStrategySpec(**fixed)
        # Prefix supplies causal indicator warm-up. Only test-fold exits contribute.
        test_start = int(fold.test_idx[0])
        result = evaluate_custom_strategy(
            bars[: int(fold.test_idx[-1]) + 1], strategy, entry_start_idx=test_start
        )
        trades = [t for t in result["trades"] if t["entry_idx"] >= test_start]
        from .replay import TradeRecord, compute_valuation_metrics

        equity = [strategy.initial_equity]
        for trade in trades:
            equity.append(equity[-1] + trade["pnl_usd"])
        metrics = compute_valuation_metrics(
            strategy.initial_equity, equity, [TradeRecord(**t) for t in trades]
        )
        return (
            -float(metrics[objective])
            if objective == "max_drawdown_pct"
            else float(metrics[objective])
        )

    result = run_purged_walkforward_trials(
        params,
        score,
        n_rows=len(bars),
        n_splits=int(record["n_splits"]),
        purge_bars=int(record["purge_bars"]),
        embargo_bars=int(record["embargo_bars"]),
        label_horizon=int(record["label_horizon"]),
        n_trials=record["n_trials"],
        seed=int(record["seed"]),
        period_role="development_validation",
    )
    require(
        all(file_sha256(path) == record[key + "_sha256"] for key, path in paths.items()),
        "HPO input changed during evaluation",
    )
    require(record["source_commit"] == _source_commit(root), "HPO source changed during evaluation")
    result.update(
        study_id=study_id,
        objective=objective,
        source_commit=record["source_commit"],
        config_sha256=record["config_sha256"],
        data_sha256=record["data_sha256"],
        development=[start, end],
        selection_allowed=False,
        status="development_diagnostic",
    )
    digest = hashlib.sha256(
        json.dumps(result, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    result["sha256"] = digest
    write_json_atomic(root / "logs/studio/hpo" / f"{digest}.json", result)
    return result
