"""Verify independently approved expression bindings before training data use."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from omegaconf import OmegaConf

from artifacts.identity import file_sha256
from artifacts.invariants import require
from features.promoted import bar_window_identity, expression_bindings, feature_fit_identity


def _configured_expressions(cfg: Any) -> list[dict[str, Any]]:
    """Resolve and validate the configured expression list.

    Args:
        cfg: Resolved application configuration containing feature bindings.

    Returns:
        Validated expression bindings as a list of mappings.
    """
    values = OmegaConf.to_container(cfg.features.get("expressions", []), resolve=True)
    if not isinstance(values, list) or not all(isinstance(item, dict) for item in values):
        raise ValueError("configured expressions must be a list of mappings")
    return values


def _approved_source(root: Path, cfg: Any, binding: dict[str, Any]) -> dict[str, str] | None:
    """Resolve the source contract through the operator's study and promotion registry.

    Args:
        root: Repository root containing the registered artifacts.
        cfg: Resolved configuration used by the caller.
        binding: Feature binding whose approval is checked.

    Returns:
        Approved source contract, or None when unavailable.
    """
    from configuration import load_config
    from market_data.transforms.live_bar_calendar import live_source_contract

    registry = json.loads((root / "logs/studio/admissions.json").read_text())
    require(registry.get("schema_version") == "studio-admissions-v1", "invalid feature registry")
    studies = [
        r for r in registry.get("feature_studies", []) if r.get("study_id") == binding["study_id"]
    ]
    require(len(studies) == 1, "unique feature study is required")
    study = studies[0]
    require(
        study.get("name") == binding["name"] or f"studio_{study.get('name')}" == binding["name"],
        "feature study name differs",
    )
    require(
        any(
            a.get("study_id") == binding["study_id"]
            and a.get("name") == study.get("name")
            and a.get("evidence_sha256") == binding["evidence_sha256"]
            for a in registry.get("feature_promotions", [])
        ),
        "feature approval differs",
    )
    config_path = (root / str(study.get("config_path", ""))).resolve()
    require(
        config_path.is_relative_to(root / "config")
        and config_path.is_file()
        and file_sha256(config_path) == study.get("config_sha256"),
        "registered config identity differs",
    )
    path = root / "logs/studio/feature-evidence" / (binding["evidence_sha256"] + ".json")
    require(path.is_file(), "feature evidence is unavailable")
    evidence = json.loads(path.read_text())
    digest = evidence.pop("evidence_sha256", None)
    actual = hashlib.sha256(
        json.dumps(evidence, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    require(
        digest == actual == binding["evidence_sha256"]
        and evidence.get("causal_passed") is True
        and evidence.get("fit", {}).get("scope") == "train_only"
        and evidence.get("column")
        == (
            binding["name"]
            if binding["timeframe"] == "M1"
            else f"{binding['timeframe']}_{binding['name']}"
        )
        and evidence.get("study_id") == binding["study_id"]
        and evidence.get("revision") == study.get("revision")
        and evidence.get("source_commit") == study.get("source_commit")
        and evidence.get("config_sha256") == study.get("config_sha256")
        and evidence.get("expression_sha256")
        == study.get("expression_sha256")
        == binding["expression_sha256"]
        and evidence.get("timeframe") == study.get("timeframe", "M1") == binding["timeframe"],
        "feature evidence identity differs",
    )
    research_cfg = load_config(config_path=config_path)
    resolved = OmegaConf.to_container(research_cfg, resolve=True)
    resolved_digest = hashlib.sha256(
        json.dumps(resolved, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    require(
        evidence.get("resolved_config_sha256") == resolved_digest,
        "resolved feature research config differs",
    )
    for key in ("data", "session", "evaluation", "features", "strategy"):
        left = OmegaConf.to_container(research_cfg.get(key), resolve=True)
        right = OmegaConf.to_container(cfg.get(key), resolve=True)
        if key == "features":
            if not isinstance(left, dict) or not isinstance(right, dict):
                raise ValueError("feature configuration must be a mapping")
            left = {k: v for k, v in left.items() if k != "expressions"}
            right = {k: v for k, v in right.items() if k != "expressions"}
        require(left == right, f"feature research {key} differs from run")
    require(
        research_cfg.costs.get("point_size") == cfg.costs.get("point_size"),
        "feature point size differs",
    )
    source = live_source_contract(cfg, root)
    registered = live_source_contract(research_cfg, root)
    require(source == registered == evidence.get("live_source"), "approved live source differs")
    require(
        evidence.get("schema")
        == ("studio-feature-evidence-v3" if source else "studio-feature-evidence-v2"),
        "feature evidence does not approve this live source",
    )
    return source


def verify_promoted_fit(
    root: Path,
    cfg: Any,
    state: dict[str, Any],
    *,
    require_live: bool = False,
    expected_source_commit: str | None = None,
) -> None:
    """Require the fitted state, source contract and operator approval to agree.

    Args:
        root: Repository root containing the registered artifacts.
        cfg: Resolved configuration used by the caller.
        state: Resolved state used by the caller.
        require_live: Whether the source must satisfy the live source contract.
        expected_source_commit: Source revision expected by the registered run.
    """
    from market_data.transforms.live_bar_calendar import live_source_contract

    source = live_source_contract(cfg, root, require_live=require_live)
    require(state.get("promoted_live_source") == source, "feature fit live source differs")
    payload = {k: v for k, v in state.items() if k != "state_sha256"}
    actual = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    require(state.get("state_sha256") == actual, "feature fit checksum differs")
    if require_live:
        from evaluation.reporting.run_manifest import source_state

        current = source_state(root)
        require(
            current.get("available") is True
            and not current.get("dirty_files")
            and current.get("head") == expected_source_commit
            and bool(expected_source_commit),
            "live source revision differs",
        )
    for binding in expression_bindings(_configured_expressions(cfg)):
        require(_approved_source(root, cfg, binding) == source, "feature approval source differs")
        path = root / "logs/studio/feature-evidence" / (binding["evidence_sha256"] + ".json")
        evidence = json.loads(path.read_text())
        if require_live:
            require(
                evidence.get("source_commit") == expected_source_commit,
                "live study source revision differs",
            )
        clock = evidence.get("clock", {})
        schedule = (root / str(cfg.data.get("session_schedule_file", ""))).resolve()
        require(
            schedule.is_file()
            and clock.get("schedule_sha256") == file_sha256(schedule)
            and clock.get("timestamp_clock") == str(cfg.data.get("timestamp_clock", "native"))
            and clock.get("timezone") == str(cfg.data.tz)
            and clock.get("convention") == str(cfg.data.get("bar_timestamp_convention", "open")),
            "feature source clock or schedule differs",
        )
        column = (
            binding["name"]
            if binding["timeframe"] == "M1"
            else f"{binding['timeframe']}_{binding['name']}"
        )
        require(
            feature_fit_identity(state, column) == evidence.get("fit"),
            "feature fit differs from approved evidence",
        )


def verify_promoted_bindings(
    root: Path,
    cfg: Any,
    *,
    manifest_path: str | None,
    manifest_sha256: str | None,
    bars: dict[str, pd.DataFrame] | None = None,
) -> None:
    """Verify approval, ordered bindings and the actual ingested source rows.

    Args:
        root: Repository root containing the registered artifacts.
        cfg: Resolved configuration used by the caller.
        manifest_path: Path to the pinned source manifest.
        manifest_sha256: Trusted SHA-256 of the deployment manifest.
        bars: Ingested source bars used to verify the binding.
    """
    root = root.resolve()
    bindings = expression_bindings(_configured_expressions(cfg))
    if not bindings:
        return
    require(
        bool(manifest_path and manifest_sha256), "promoted features require verified input sources"
    )
    from market_data.loading.verified_sources import verify_configured_sources

    verify_configured_sources(cfg, root, Path(str(manifest_path)), str(manifest_sha256))
    registry_path = root / "logs/studio/admissions.json"
    require(registry_path.is_file(), "feature approval registry is unavailable")
    registry = json.loads(registry_path.read_text())
    require(registry.get("schema_version") == "studio-admissions-v1", "invalid feature registry")
    from evaluation.reporting.run_manifest import source_state

    source = source_state(root)
    require(
        source.get("available") is True
        and not source.get("dirty_files")
        and bool(source.get("head")),
        "promoted features require a clean source revision",
    )
    manifest = json.loads((root / str(manifest_path)).read_text())
    for binding in bindings:
        matches = [
            r
            for r in registry.get("feature_studies", [])
            if r.get("study_id") == binding["study_id"]
            and (r.get("name") == binding["name"] or f"studio_{r.get('name')}" == binding["name"])
        ]
        require(len(matches) == 1, "unique feature study is required")
        study = matches[0]
        _approved_source(root, cfg, binding)
        require(
            study.get("source_commit") == source["head"]
            and study.get("expression_sha256") == binding["expression_sha256"]
            and study.get("timeframe", "M1") == binding["timeframe"],
            "feature study identity differs",
        )
        require(
            any(
                a.get("study_id") == binding["study_id"]
                and a.get("name") == study.get("name")
                and a.get("evidence_sha256") == binding["evidence_sha256"]
                for a in registry.get("feature_promotions", [])
            ),
            "feature approval differs",
        )
        evidence_path = (
            root / "logs/studio/feature-evidence" / (binding["evidence_sha256"] + ".json")
        )
        require(evidence_path.is_file(), "feature evidence is unavailable")
        evidence = json.loads(evidence_path.read_text())
        digest = evidence.pop("evidence_sha256", None)
        actual = hashlib.sha256(
            json.dumps(evidence, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        require(
            evidence.get("schema") in {"studio-feature-evidence-v2", "studio-feature-evidence-v3"}
            and digest == actual == binding["evidence_sha256"]
            and evidence.get("causal_passed") is True
            and evidence.get("fit", {}).get("scope") == "train_only"
            and evidence.get("source_commit") == source["head"]
            and evidence.get("expression_sha256") == binding["expression_sha256"]
            and evidence.get("timeframe") == binding["timeframe"]
            and evidence.get("revision") == study.get("revision")
            and evidence.get("study_id") == binding["study_id"],
            "feature evidence identity differs",
        )
        config_path = (root / str(study.get("config_path", ""))).resolve()
        require(
            config_path.is_relative_to(root / "config")
            and config_path.is_file()
            and file_sha256(config_path)
            == study.get("config_sha256")
            == evidence.get("config_sha256")
            and evidence.get("data_manifest_sha256") == manifest_sha256
            and evidence.get("source_files") == manifest.get("files"),
            "feature study inputs differ from verified run inputs",
        )
        from configuration import load_config

        research_cfg = load_config(config_path=config_path)
        resolved_digest = hashlib.sha256(
            json.dumps(
                OmegaConf.to_container(research_cfg, resolve=True),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        ).hexdigest()
        require(
            evidence.get("resolved_config_sha256") == resolved_digest,
            "resolved feature research config differs",
        )

        def plain(value: Any) -> Any:
            """Resolve OmegaConf values before comparing research and run configuration.

            Args:
                value: Configuration subtree or ordinary Python value.

            Returns:
                Resolved container for an OmegaConf subtree, otherwise the original value.
            """
            return (
                OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value
            )

        for key in ("data", "session", "evaluation", "features"):
            left, right = plain(research_cfg.get(key)), plain(cfg.get(key))
            if key == "features":
                left = {k: v for k, v in left.items() if k not in {"expressions"}}
                right = {k: v for k, v in right.items() if k not in {"expressions"}}
            require(left == right, f"feature research {key} differs from run")
        require(
            evidence.get("column")
            == (
                binding["name"]
                if binding["timeframe"] == "M1"
                else f"{binding['timeframe']}_{binding['name']}"
            )
            and evidence.get("fit", {}).get("sha256")
            and evidence.get("ic", {}).get("horizon") == 5,
            "feature production evidence differs",
        )
        if bars is not None:
            end = str(evidence["development"][1])
            for tf in sorted({"M1", binding["timeframe"]}):
                require(tf in bars and tf in evidence["rows"], f"native {tf} bars are required")
                frame = bars[tf].copy()
                index = pd.DatetimeIndex(frame.index)
                if index.tz is None:
                    index = index.tz_localize(str(cfg.data.tz))
                frame.index = index.tz_convert(str(cfg.data.tz))
                frame = frame.loc[frame.index.date.astype(str) <= end]
                require(
                    bar_window_identity(frame) == evidence["rows"][tf],
                    f"ingested feature source values differ for {tf}",
                )
