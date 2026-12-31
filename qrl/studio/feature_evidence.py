"""Production-path, development-only feature evidence and independent promotion."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from artifacts.identity import file_sha256
from artifacts.invariants import require
from configuration import load_config
from features import build_features
from features.expressions import expression_warmup
from features.promoted import bar_window_identity, feature_fit_identity
from market_data.loading import run_pipeline
from market_data.loading.verified_sources import verified_sources
from market_data.splits.definitions import make_train_mask
from market_data.transforms.align import timeframe_close_times
from market_data.transforms.session_schedule import scheduled_session_close_map
from market_data.transforms.sessions import ny_session_mask, session_reference_index

from .admission import _development_window, _registry, _source_commit
from .feature_lab import _expression_sha256


def _time_index(frame: pd.DataFrame) -> pd.DatetimeIndex:
    """Return the verified datetime index used by causal feature calculations.

    Args:
        frame: Market frame containing timestamped source bars.

    Returns:
        Normalized time index for the supplied market frame.
    """
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("feature input requires a datetime index")
    return frame.index


def _digest(value: Any) -> str:
    """Hash canonical JSON for the feature evidence identity.

    Args:
        value: Input value to parse, hash, or redact.

    Returns:
        Hexadecimal SHA-256 of canonical JSON.
    """
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _column(name: str, timeframe: str) -> str:
    """Resolve the production feature column name for a timeframe.

    Args:
        name: Name of the requested command, field, or metric.
        timeframe: Bar interval used for the source observations.

    Returns:
        Production column name for the requested timeframe.
    """
    name = name if name.startswith("studio_") else f"studio_{name}"
    return name if timeframe == "M1" else f"{timeframe}_{name}"


def _corr(x: pd.Series, y: pd.Series, *, rank: bool = False) -> float | None:
    """Compute a finite linear or rank correlation when both series vary.

    Args:
        x: First series used in the correlation.
        y: Second series used in the correlation.
        rank: Whether to correlate ranks instead of raw values.

    Returns:
        Correlation coefficient, or None for insufficient variation.
    """
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return None
    if rank:
        x, y = x.rank(method="average"), y.rank(method="average")
    value = float(x.corr(y))
    return value if np.isfinite(value) else None


def _production_audit(
    cfg: Any,
    data: dict[str, pd.DataFrame],
    *,
    name: str,
    expression: str,
    timeframe: str,
    start: str,
    end: str,
    secondary_data: dict[str, pd.DataFrame] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build and perturb the exact production matrix on the continuous M1 spine.

    Args:
        cfg: Resolved configuration used by the caller.
        data: Primary source frames keyed by timeframe.
        name: Name of the requested command, field, or metric.
        expression: Validated feature expression to evaluate.
        timeframe: Bar interval used for the source observations.
        start: Start of the registered development interval.
        end: End of the registered development interval.
        secondary_data: Additional source frames used by the feature expression.

    Returns:
        Production matrix and its fitted evidence state.
    """
    primary = data["M1"]
    require(timeframe in data and len(primary) >= 20, "native feature input is unavailable")
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    cfg.features.expressions = [
        {
            "name": _column(name, "M1"),
            "expression": expression,
            "timeframe": timeframe,
            "study_id": "research",
            "evidence_sha256": "0" * 64,
            "expression_sha256": _expression_sha256(expression),
        }
    ]
    split = cfg.data.split
    mask = make_train_mask(_time_index(primary), str(split.train_end), str(split.train_start))
    require(bool(mask.any()), "feature training window is empty")
    zone = str(cfg.data.tz)
    local_dates = _time_index(primary).tz_convert(zone).date.astype(str)
    dev = (local_dates >= start) & (local_dates <= end)
    require(int(dev.sum()) >= 20, "feature development window is too small")
    column = _column(name, timeframe)
    with tempfile.TemporaryDirectory() as temp:
        counter = 0

        def build(
            frames: dict[str, pd.DataFrame], secondary_frames: dict[str, pd.DataFrame]
        ) -> tuple[pd.DataFrame, dict[str, Any]]:
            """Build the production feature matrix and fit using the supplied source frames.

            Args:
                frames: Source frames keyed by timeframe.
                secondary_frames: Additional source frames used by the feature expression.

            Returns:
                Feature matrix and the fit used to produce it.
            """
            nonlocal counter
            counter += 1
            path = Path(temp) / f"fit-{counter}.json"
            m1 = frames["M1"]
            train = make_train_mask(_time_index(m1), str(split.train_end), str(split.train_start))
            matrix = build_features(
                m1,
                secondary=secondary_frames.get("M1"),
                cfg=cfg,
                timeframe_bars=frames,
                secondary_timeframe_bars=secondary_frames,
                train_mask=train,
                fit_state_path=path,
                force=True,
            )
            return matrix.reindex(m1.index), json.loads(path.read_text())

        secondary_data = secondary_data or {}
        matrix, state = build(data, secondary_data)
        require(column in matrix, "production feature column is missing")
        fit = feature_fit_identity(state, column)
        values = matrix[column]
        checks = []
        dev_index = primary.index[dev]
        schedule = scheduled_session_close_map(cfg)

        def available(frame: pd.DataFrame, tf: str) -> pd.Series:
            """Return the close times that govern availability for a source timeframe.

            Args:
                frame: Source frame with timestamped market observations.
                tf: Timeframe whose close times are calculated.

            Returns:
                Close timestamps defining when the source bars become available.
            """
            return timeframe_close_times(frame, tf, schedule, str(cfg.session.start))

        for position in sorted({len(dev_index) // 4, len(dev_index) // 2, 3 * len(dev_index) // 4}):
            cutoff = dev_index[position]
            prefix = {
                tf: frame.loc[available(frame, tf) <= cutoff].copy() for tf, frame in data.items()
            }

            def poison(
                frames: dict[str, pd.DataFrame], cutoff: pd.Timestamp = cutoff
            ) -> dict[str, pd.DataFrame]:
                """Perturb observations unavailable at the cutoff to test causal isolation.

                Args:
                    frames: Source frames keyed by timeframe.
                    cutoff: Latest timestamp available to the operation.

                Returns:
                    Source frames with unavailable observations perturbed.
                """
                result = {}
                for tf, frame in frames.items():
                    altered = frame.copy()
                    future = available(frame, tf) > cutoff
                    for field in ("open", "high", "low", "close", "volume", "tickvol"):
                        if field in altered:
                            altered[field] = altered[field].astype(float)
                            altered.loc[future, field] = altered.loc[future, field] * 2.5
                    result[tf] = altered
                return result

            poisoned = poison(data)
            secondary_prefix = {
                tf: frame.loc[available(frame, tf) <= cutoff].copy()
                for tf, frame in secondary_data.items()
            }
            require(
                all(len(frame) for frame in prefix.values()), "feature prefix lacks native history"
            )
            prefix_matrix, prefix_state = build(prefix, secondary_prefix)
            poison_matrix, poison_state = build(poisoned, poison(secondary_data))
            original = values.loc[values.index < cutoff]
            passed = (
                original.index.equals(prefix_matrix.index)
                and np.array_equal(np.isfinite(original), np.isfinite(prefix_matrix[column]))
                and np.array_equal(
                    np.isfinite(original), np.isfinite(poison_matrix.loc[original.index, column])
                )
                and np.allclose(original, prefix_matrix[column], equal_nan=True, atol=1e-12, rtol=0)
                and np.allclose(
                    original,
                    poison_matrix.loc[original.index, column],
                    equal_nan=True,
                    atol=1e-12,
                    rtol=0,
                )
                and feature_fit_identity(prefix_state, column)
                == fit
                == feature_fit_identity(poison_state, column)
            )
            checks.append({"cutoff": cutoff.isoformat(), "passed": bool(passed)})

    close = primary.close.astype(float)
    future = close.shift(-5)
    times = pd.Series(primary.index, index=primary.index)
    contiguous = (times.shift(-5) - times).eq(pd.Timedelta(minutes=5))
    in_dev = pd.Series(dev, index=primary.index)
    if "session" in primary:
        eligible = primary.session.eq("ny")
    else:
        eligible = ny_session_mask(
            _time_index(primary),
            cfg.session.get("start"),
            cfg.session.get("end"),
            session_tz=cfg.session.get("tz"),
            source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
        )
    if "session_id" in primary:
        session_id = primary["session_id"]
    else:
        session_clock = session_reference_index(
            _time_index(primary), str(cfg.data.get("timestamp_clock", "native"))
        )
        session_id = pd.Series(
            session_clock.tz_convert(str(cfg.session.tz)).date, index=primary.index
        )
    same_day = session_id.eq(session_id.shift(-5))
    target = future / close - 1
    warmup = expression_warmup(expression)
    native = data[timeframe]
    require(len(native) > warmup, "feature warmup exceeds native history")
    first_valid = (
        native.index[warmup] if timeframe == "M1" else available(native, timeframe).iloc[warmup]
    )
    warmed = pd.Series(primary.index >= first_valid, index=primary.index)
    finite = pd.Series(np.isfinite(values) & np.isfinite(target), index=primary.index)
    candidates = in_dev & in_dev.shift(-5, fill_value=False)
    session_pairs = same_day & eligible & eligible.shift(-5, fill_value=False)
    pairs = candidates & contiguous & session_pairs & warmed & finite
    x, y = values.loc[pairs], target.loc[pairs]
    ic, rank_ic = _corr(x, y), _corr(x, y, rank=True)
    stats = {
        "horizon": 5,
        "unit": "M1 close-to-close return",
        "pair_count": int(pairs.sum()),
        "development_rows": int(in_dev.sum()),
        "candidate_pairs": int(candidates.sum()),
        "gap_pairs_excluded": int((candidates & ~contiguous).sum()),
        "session_pairs_excluded": int((candidates & contiguous & ~session_pairs).sum()),
        "warmup_pairs_excluded": int((candidates & contiguous & session_pairs & ~warmed).sum()),
        "nonfinite_pairs_excluded": int(
            (candidates & contiguous & session_pairs & warmed & ~finite).sum()
        ),
        "session_rule": "both endpoints NY eligible, same session",
        "warmup_source_bars": warmup,
        "ic": ic,
        "rank_ic": rank_ic,
    }
    rows = {tf: bar_window_identity(data[tf]) for tf in sorted({"M1", timeframe})}
    payload = {"column": column, "fit": fit, "rows": rows, "ic": stats, "causal_checks": checks}
    plot = values.loc[in_dev]
    audit = {
        "name": name,
        "expression": expression,
        "pane": "main" if timeframe == "M1" else "sub",
        "sha256": _expression_sha256(expression),
        "causal_passed": all(c["passed"] for c in checks),
        "causal_checks": checks,
        "ic_1": None,
        "ic_5": ic,
        "ic_15": None,
        "rank_ic_5": rank_ic,
        "ic_train_5": None,
        "ic_val_5": ic,
        "quintile_spread_bps": None,
        "max_baseline_corr": 0.0,
        "max_baseline_name": "",
        "bar_count": len(plot),
        "timestamps": [int(t.timestamp()) for t in plot.index],
        "values": [float(v) if np.isfinite(v) else None for v in plot],
    }
    return audit, payload


def evaluate_registered_feature(
    root: Path, study_id: str, *, name: str, expression: str, pane: str = "sub"
) -> dict[str, Any]:
    """Evaluate the registered production column with verified inputs and train-only fit.

    Args:
        root: Repository root containing the registered artifacts.
        study_id: Identifier of the registered study.
        name: Name of the requested command, field, or metric.
        expression: Validated feature expression to evaluate.
        pane: Requested display pane for the feature.

    Returns:
        Registered feature evaluation and its evidence identity.
    """
    root = root.resolve()
    matches = [
        r for r in _registry(root).get("feature_studies", []) if r.get("study_id") == study_id
    ]
    require(len(matches) == 1, "a unique operator-registered feature study is required")
    record = matches[0]
    from .governance import _load_study_catalog_cached

    study = next(
        (s for s in _load_study_catalog_cached(root)["studies"] if s["id"] == study_id), None
    )
    require(
        study is not None
        and study.get("type") == "empirical"
        and record.get("revision") == study["revision"]
        and record.get("name") == name,
        "feature study catalog identity differs",
    )
    require(
        record.get("source_commit") == _source_commit(root)
        and record.get("expression_sha256") == _expression_sha256(expression)
        and type(record.get("seed")) is int,
        "feature study identity differs",
    )
    timeframe = record.get("timeframe", "M1")
    require(
        timeframe in {"M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1"},
        "invalid feature timeframe",
    )
    config = (root / str(record.get("config_path", ""))).resolve()
    require(
        config.is_relative_to(root / "config")
        and config.is_file()
        and file_sha256(config) == record.get("config_sha256"),
        "registered config identity differs",
    )
    manifest = str(record.get("data_manifest_path", ""))
    manifest_sha = str(record.get("data_manifest_sha256", ""))
    require(bool(manifest) and len(manifest_sha) == 64, "registered input manifest is required")
    cfg = load_config(config_path=config)
    start, end = _development_window(cfg)
    from market_data.loading.verified_sources import configured_source_paths

    specs = list(cfg.data.datasets.values()) if cfg.data.get("datasets") else [cfg.data]
    for spec in specs:
        if timeframe != "M1":
            require(
                bool(spec.get("timeframe_files", {}).get(timeframe, {}).get(str(cfg.data.primary))),
                f"feature research requires native {timeframe} sources",
            )
    # Keep interactive work bounded before the ingestion pipeline opens any files.
    sources = configured_source_paths(cfg, root)
    require(
        all(p.is_file() and p.stat().st_size <= 8 * 1024 * 1024 for p in sources),
        "interactive feature source exceeds size limit",
    )
    with verified_sources(cfg, root, manifest, manifest_sha):
        data = run_pipeline(cfg, force=True, end_inclusive=end)
        primary = data[str(cfg.data.primary)]
        require(
            all(len(frame) <= 100000 for frame in primary.values()),
            "feature input exceeds row limit",
        )
        audit, payload = _production_audit(
            cfg,
            primary,
            name=name,
            expression=expression,
            timeframe=timeframe,
            start=start,
            end=end,
            secondary_data=data.get(str(cfg.data.secondary)),
        )
    require(
        file_sha256(config) == record["config_sha256"]
        and record["source_commit"] == _source_commit(root),
        "feature inputs changed during evaluation",
    )
    from market_data.transforms.live_bar_calendar import expected_live_opens, live_source_contract

    primary_frame = data[str(cfg.data.primary)]["M1"]
    primary_index = _time_index(primary_frame)
    live_source = live_source_contract(
        cfg, root, first=primary_index[0], cutoff=primary_index[-1] + pd.Timedelta(minutes=1)
    )
    if live_source:
        cutoff = primary_index[-1] + pd.Timedelta(minutes=1)
        for tf in sorted({"M1", timeframe}):
            frame = data[str(cfg.data.primary)][tf]
            expected = expected_live_opens(
                cfg.features.live_source,
                symbol=str(cfg.data.primary),
                timeframe=tf,
                first=frame.index[0],
                cutoff=cutoff,
                config=cfg,
                root=root,
            )
            require(
                pd.DatetimeIndex(frame.index).tz_convert("UTC").equals(expected),
                f"registered {tf} bars differ from the live source calendar",
            )
    evidence = {
        "schema": "studio-feature-evidence-v3" if live_source else "studio-feature-evidence-v2",
        "live_source": live_source,
        "study_id": study_id,
        "revision": record["revision"],
        "source_commit": record["source_commit"],
        "config_sha256": record["config_sha256"],
        "resolved_config_sha256": _digest(OmegaConf.to_container(cfg, resolve=True)),
        "data_manifest_sha256": manifest_sha,
        "source_files": {p.relative_to(root).as_posix(): file_sha256(p) for p in sorted(sources)},
        "clock": {
            "timestamp_clock": str(cfg.data.get("timestamp_clock", "native")),
            "timezone": str(cfg.data.tz),
            "convention": str(cfg.data.get("bar_timestamp_convention", "open")),
            "schedule_sha256": file_sha256(root / str(cfg.data.session_schedule_file)),
        },
        "expression_sha256": _expression_sha256(expression),
        "seed": record["seed"],
        "timeframe": timeframe,
        "train": [str(cfg.data.split.train_start), str(cfg.data.split.train_end)],
        "development": [start, end],
        **payload,
        "causal_passed": audit["causal_passed"],
        "ic_5": audit["ic_5"],
        "rank_ic_5": audit["rank_ic_5"],
        "evidence_status": "registered_development",
        "selection_allowed": False,
    }
    evidence["evidence_sha256"] = _digest(evidence)
    audit["provenance"] = evidence
    return audit


def verify_feature_promotion(
    root: Path, *, study_id: str, name: str, expression: str
) -> dict[str, Any]:
    """Require independent operator approval of freshly recomputed production evidence.

    Args:
        root: Repository root containing the registered artifacts.
        study_id: Identifier of the registered study.
        name: Name of the requested command, field, or metric.
        expression: Validated feature expression to evaluate.

    Returns:
        Verified promotion record for the recomputed feature evidence.
    """
    audit = evaluate_registered_feature(root, study_id, name=name, expression=expression)
    evidence = audit["provenance"]
    require(
        evidence["causal_passed"] and evidence["ic_5"] is not None, "feature evidence is incomplete"
    )
    approvals = _registry(root.resolve()).get("feature_promotions", [])
    require(
        any(
            a.get("study_id") == study_id
            and a.get("name") == name
            and a.get("evidence_sha256") == evidence["evidence_sha256"]
            for a in approvals
        ),
        "independent feature promotion approval is missing or stale",
    )
    return cast(dict[str, Any], evidence)
