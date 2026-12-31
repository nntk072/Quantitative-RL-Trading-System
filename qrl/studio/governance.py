"""Read-only and preview-only research governance adapters backing QRL Studio (A01-A32)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from itertools import islice
from pathlib import Path
from typing import Any

import yaml

from artifacts.invariants import InvariantViolationError, require

from .slurm_bridge import inspect_slurm_inventory

_SECRET_KEY_TOKENS = ("token", "secret", "password", "passwd", "api_key", "credential", "private")
_STUDY_CACHE: dict[str, tuple[str, dict[str, Any]]] = {}
_DEFAULT_CONFIG_REL = Path("config/base/default.yaml")
_DEFAULT_STUDIES_REL = Path("config/studies/default.yaml")


def _utc_now() -> str:
    """Return an ISO-8601 UTC timestamp string.

    Returns:
        Current UTC timestamp formatted with timezone offset.
    """
    return datetime.now(UTC).isoformat()


def _sha256_json(payload: Any) -> str:
    """Compute a deterministic SHA-256 digest over a JSON-serializable object.

    Args:
        payload: JSON-serializable Python value.

    Returns:
        Hexadecimal SHA-256 digest string.
    """
    encoded = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _redact_mapping(data: Any) -> Any:
    """Recursively redact dictionary values whose keys appear sensitive.

    Args:
        data: Arbitrarily nested mapping, list, or scalar value.

    Returns:
        Redacted copy suitable for UI display and preview receipts.
    """
    if isinstance(data, Mapping):
        out: dict[str, Any] = {}
        for k, v in data.items():
            key_str = str(k)
            lowered = key_str.lower()
            if any(tok in lowered for tok in _SECRET_KEY_TOKENS):
                out[key_str] = "<REDACTED>"
            else:
                out[key_str] = _redact_mapping(v)
        return out
    if isinstance(data, list):
        return [_redact_mapping(item) for item in data]
    if isinstance(data, float) and not math.isfinite(data):
        return None
    return data


def _load_default_yaml(repo_root: Path) -> dict[str, Any]:
    """Read ``config/base/default.yaml`` safely as a plain dictionary.

    Args:
        repo_root: Resolved repository root directory.

    Returns:
        Parsed YAML mapping (empty dict if the file is absent).
    """
    cfg_path = (repo_root / _DEFAULT_CONFIG_REL).resolve()
    if not cfg_path.is_relative_to(repo_root.resolve()) or not cfg_path.is_file():
        return {}
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def _resolve_safe_path(repo_root: Path, rel_path: str) -> Path:
    """Resolve a repository-relative path and refuse traversal or symlink escape.

    Args:
        repo_root: Resolved repository root directory.
        rel_path: Relative path supplied by the client.

    Returns:
        Resolved absolute path strictly within ``repo_root``.

    Raises:
        InvariantViolationError: If the path is empty or escapes ``repo_root``.
    """
    base = repo_root.resolve()
    clean = rel_path.strip().lstrip("/")
    require(bool(clean), "path must be non-empty")
    target = (base / clean).resolve()
    require(target.is_relative_to(base), "path escapes repository root")
    return target


def _safe_metric(val: Any) -> dict[str, Any]:
    """Represent a metric without ever converting missing/NaN values into zero.

    Args:
        val: Raw metric value from a run summary or manifest.

    Returns:
        Dictionary with ``value`` (float or ``None``) and ``availability``.
    """
    if val is None or isinstance(val, bool):
        return {"value": None, "availability": "unavailable"}
    try:
        num = float(val)
    except (TypeError, ValueError):
        return {"value": None, "availability": "unavailable"}
    if not math.isfinite(num):
        return {"value": None, "availability": "unavailable"}
    return {"value": round(num, 6), "availability": "available"}


def _flatten_diff(
    base: Mapping[str, Any],
    resolved: Mapping[str, Any],
    prefix: str = "",
) -> list[dict[str, Any]]:
    """Compute a flat list of leaf differences between default and resolved configs.

    Args:
        base: Default configuration mapping.
        resolved: Resolved configuration mapping after overrides.
        prefix: Dotted key prefix for recursion.

    Returns:
        List of ``{key, default, resolved}`` dictionaries.
    """
    diffs: list[dict[str, Any]] = []
    keys = sorted(set(base.keys()) | set(resolved.keys()))
    for key in keys:
        path = f"{prefix}.{key}" if prefix else str(key)
        b_val = base.get(key)
        r_val = resolved.get(key)
        if isinstance(b_val, Mapping) and isinstance(r_val, Mapping):
            diffs.extend(_flatten_diff(b_val, r_val, path))
        elif b_val != r_val:
            diffs.append({"key": path, "default": b_val, "resolved": r_val})
    return diffs


def inspect_studio_preflight(repo_root: Path) -> dict[str, Any]:
    """Run lightweight preflight checks separating run readiness from developer validation.

    Args:
        repo_root: Resolved repository root directory.

    Returns:
        Structured preflight report with ``readiness_groups``, ``developer_checks``,
        ``goals``, ``observed_at_utc``, and ``has_warnings``.
    """
    observed = _utc_now()
    root = repo_root.resolve()
    env_checks: list[dict[str, Any]] = []
    cfg_checks: list[dict[str, Any]] = []
    data_checks: list[dict[str, Any]] = []
    study_checks: list[dict[str, Any]] = []
    risk_checks: list[dict[str, Any]] = []
    compute_checks: list[dict[str, Any]] = []
    dev_checks: list[dict[str, Any]] = []

    mt5_ok = False
    raw_dir_has_files = False
    config_ok = False

    try:
        from qrl.doctor import run_checks as doctor_run_checks

        for item in doctor_run_checks(check_cuda=False):
            mapped_status = (
                "ready"
                if item.status == "ok"
                else ("warning" if item.status == "warn" else "blocked")
            )
            entry = {
                "code": f"doctor.{item.name.replace(' ', '_').lower()}",
                "name": item.name,
                "status": mapped_status,
                "detail": item.detail,
                "source": "qrl.doctor",
                "observed_at_utc": observed,
                "remediation": (
                    "Optional unless using MT5 Windows live bridge."
                    if "metatrader" in item.name.lower()
                    else (
                        "Run on a GPU allocation to inspect CUDA availability."
                        if "cuda" in item.name.lower()
                        else "Inspect configuration and environment paths."
                    )
                ),
            }
            low = item.name.lower()
            if "metatrader" in low:
                mt5_ok = item.status == "ok"
                env_checks.append(entry)
            elif "cuda" in low or "slurm" in low:
                compute_checks.append(entry)
            elif "config" in low:
                config_ok = item.status == "ok"
                cfg_checks.append(entry)
            elif "data." in low:
                data_checks.append(entry)
            else:
                env_checks.append(entry)
    except Exception as exc:
        env_checks.append(
            {
                "code": "doctor.error",
                "name": "doctor runner",
                "status": "unknown",
                "detail": str(exc),
                "source": "qrl.doctor",
                "observed_at_utc": observed,
                "remediation": "Verify qrl.doctor imports cleanly.",
            }
        )

    # Explicitly verify raw data files exist (never treat empty directory as Ready).
    raw_cfg = _load_default_yaml(root)
    raw_dir_val = str(raw_cfg.get("data", {}).get("raw_dir", "data"))
    raw_dir = (root / raw_dir_val).resolve()
    csv_files = (
        [p for p in raw_dir.glob("*.csv") if p.is_file() and p.resolve().is_relative_to(raw_dir)]
        if raw_dir.is_relative_to(root) and raw_dir.is_dir()
        else []
    )
    raw_dir_has_files = len(csv_files) > 0
    data_cfg = raw_cfg.get("data", {})
    training = data_cfg.get("datasets", {}).get("training", {})
    expected = list(training.get("m1_files", {}).values())
    missing = [name for name in expected if not (raw_dir / name).is_file()]
    coverage_known = bool(expected) and not missing and raw_dir_has_files
    data_checks.append(
        {
            "code": "data.raw_csv_presence",
            "name": "raw CSV bar coverage",
            "status": "warning" if not coverage_known else "unknown",
            "detail": (
                f"Found {len(csv_files)} CSV files. Missing {len(missing)} configured M1 files. Coverage unverified."
                if raw_dir_has_files
                else f"No CSV files found under {raw_dir_val} (directory existence alone is not readiness)"
            ),
            "source": "studio.governance",
            "observed_at_utc": observed,
            "remediation": "Download or upload bar CSVs under data/ via Files & Disk.",
        }
    )

    # Risk limits presence check
    account_cfg = raw_cfg.get("account", {}) if isinstance(raw_cfg.get("account"), dict) else {}
    limits = raw_cfg.get("ftmo", {})
    risk_checks.append(
        {
            "code": "risk.hard_limits",
            "name": "configured account/risk limits",
            "status": "unknown",
            "detail": (
                "Hard floor / account limits loaded from config/base/default.yaml (live broker locked)."
                if account_cfg and limits
                else "Account or hard limits are missing."
            ),
            "source": "config/base/default.yaml",
            "observed_at_utc": observed,
            "remediation": "Verify account limits in config/base/default.yaml.",
        }
    )

    # Separate study validation from developer-only checks (A32).
    catalog = _load_study_catalog_cached(root)
    study_count = len(catalog["studies"])
    study_checks.append(
        {
            "code": "studies.catalog",
            "name": "registered studies",
            "status": "ready" if study_count > 0 else "warning",
            "detail": f"Indexed {study_count} registered studies across {len(catalog['modules'])} modules (catalog metadata only; not empirical pass).",
            "source": "config/studies/default.yaml",
            "observed_at_utc": observed,
            "remediation": "Run individual study dry-runs or checks from Studies tab.",
        }
    )

    for label in ("validate-profiles", "validate-rules"):
        dev_checks.append(
            {
                "code": f"dev.{label}",
                "name": label,
                "status": "unknown",
                "detail": "Developer/repository governance check (not required to browse studies or run offline analysis).",
                "source": "qrl.config_validate",
                "observed_at_utc": observed,
                "remediation": "Run `qrl config validate` when editing agent roles or rules.",
            }
        )

    all_run_checks = (
        env_checks + cfg_checks + data_checks + study_checks + risk_checks + compute_checks
    )
    has_warnings = any(c["status"] in {"warning", "unknown"} for c in all_run_checks)
    has_blocked = any(c["status"] == "blocked" for c in all_run_checks)

    goals = {
        "browse_workspace": {
            "status": "ready",
            "reason": "The workspace can be browsed without CUDA or MT5.",
        },
        "browse_studies": {
            "status": "ready"
            if study_checks and study_checks[0]["status"] == "ready"
            else "blocked",
            "reason": "MT5 and CUDA are not required to browse studies.",
        },
        "run_backtest": {
            "status": "unknown" if coverage_known and config_ok else "warning",
            "reason": "Verify source coverage and execution settings before a research backtest."
            if coverage_known
            else "Configured data incomplete. Demo simulation is available separately.",
        },
        **_registered_goal_status(root),
        "paper_mt5": {
            "status": "unknown" if mt5_ok else "blocked",
            "reason": "Package installed. Connection and permissions have not been verified."
            if mt5_ok
            else "MT5 unavailable. Use the paper simulator.",
        },
    }

    return {
        "observed_at_utc": observed,
        "has_warnings": has_warnings,
        "has_blocked": has_blocked,
        "overall_status": "blocked" if has_blocked else ("warning" if has_warnings else "ready"),
        "readiness_groups": {
            "environment": env_checks,
            "configuration": cfg_checks,
            "data": data_checks,
            "studies": study_checks,
            "risk": risk_checks,
            "compute": compute_checks,
        },
        "developer_checks": dev_checks,
        "goals": goals,
        "goal_guidance": _preflight_goal_guidance(
            env_checks, cfg_checks, data_checks, study_checks, risk_checks, compute_checks, goals
        ),
    }


def _preflight_goal_guidance(
    environment: list[dict[str, Any]],
    config: list[dict[str, Any]],
    data: list[dict[str, Any]],
    studies: list[dict[str, Any]],
    risk: list[dict[str, Any]],
    compute: list[dict[str, Any]],
    goals: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Associate observed checks with goals without granting execution admission.

    Args:
        environment: Local environment checks.
        config: Configuration checks.
        data: Data coverage checks.
        studies: Study catalog checks.
        risk: Risk policy checks.
        compute: Local compute tool observations.
        goals: Goal statuses from the preflight report.

    Returns:
        Per-goal checks with their scope and optional read-only doctor command.
    """
    groups = {
        "local": environment,
        "configuration": config,
        "data": data,
        "studies": studies,
        "risk": risk,
        "compute": compute,
    }
    relevant = {
        "browse_studies": ("studies",),
        "browse_workspace": (),
        "run_backtest": ("local", "configuration", "data", "risk"),
        "train_rl": ("local", "configuration", "data", "studies", "risk", "compute"),
        "evaluate_run": ("local", "configuration", "data", "studies"),
        "resume_run": ("local", "configuration", "data", "studies", "risk", "compute"),
        "paper_mt5": ("local",),
    }
    return {
        goal: [
            {
                **check,
                "scope": "bridge"
                if goal == "paper_mt5"
                else "local"
                if group == "compute"
                else group,
                "command": "qrl doctor" if str(check["code"]).startswith("doctor.") else None,
            }
            for group in relevant.get(goal, ())
            for check in groups[group]
            if (
                "metatrader" in str(check["code"]).lower()
                if goal == "paper_mt5"
                else "metatrader" not in str(check["code"]).lower()
            )
        ]
        for goal in goals
    }


def _study_config_digest(root: Path, study: Mapping[str, Any]) -> str:
    """Hash the bounded, repository-local configurations referenced by a study.

    Args:
        root: Repository root containing the registered artifacts.
        study: Registered study whose configuration files are hashed.

    Returns:
        SHA-256 of the referenced repository-local configuration identities.
    """
    entries = []
    for arm in study.get("arms", []) or []:
        if not isinstance(arm, Mapping):
            continue
        for name in arm.get("config_paths", []) or []:
            path = (root / str(name)).resolve()
            if path.is_relative_to(root.resolve()) and path.is_file():
                entries.append((str(name), hashlib.sha256(path.read_bytes()).hexdigest()))
    return _sha256_json(sorted(entries))


def _load_study_catalog_cached(repo_root: Path) -> dict[str, Any]:
    """Load and cache all registered study YAML profiles without running heavy caller validation.

    Args:
        repo_root: Resolved repository root directory.

    Returns:
        Dictionary containing ``studies`` list, ``modules`` list, and ``observed_at_utc``.
    """
    master = (repo_root / _DEFAULT_STUDIES_REL).resolve()
    key = str(master)
    fingerprint = hashlib.sha256()
    if master.is_file():
        fingerprint.update(master.read_bytes())
        raw = yaml.safe_load(master.read_text(encoding="utf-8")) or {}
        profile_dir = (master.parent / str(raw.get("profile_dir", "profiles"))).resolve()
        if profile_dir.is_relative_to(repo_root.resolve()):
            for profile in sorted(profile_dir.glob("*.yaml")):
                if profile.resolve().is_relative_to(repo_root.resolve()):
                    fingerprint.update(profile.name.encode())
                    profile_bytes = profile.read_bytes()
                    fingerprint.update(profile_bytes)
                    document = yaml.safe_load(profile_bytes) or {}
                    for study in document.get("studies", []) if isinstance(document, dict) else []:
                        if not isinstance(study, dict):
                            continue
                        for arm in study.get("arms", []) or []:
                            if not isinstance(arm, dict):
                                continue
                            for name in arm.get("config_paths", []) or []:
                                path = (repo_root / str(name)).resolve()
                                if path.is_relative_to(repo_root.resolve()) and path.is_file():
                                    fingerprint.update(str(name).encode())
                                    fingerprint.update(path.read_bytes())
    revision = fingerprint.hexdigest()
    cached = _STUDY_CACHE.get(key)
    if cached is not None and cached[0] == revision:
        return cached[1]

    t0 = time.perf_counter()
    items: list[dict[str, Any]] = []
    modules: set[str] = set()
    if master.is_file():
        raw_master = yaml.safe_load(master.read_text(encoding="utf-8")) or {}
        if isinstance(raw_master, dict):
            prof_dir = master.parent / str(raw_master.get("profile_dir", "profiles"))
            mod_map = raw_master.get("modules", {})
            if isinstance(mod_map, dict):
                for mod_key, mod_meta in mod_map.items():
                    if isinstance(mod_meta, dict) and mod_meta.get("enabled") is False:
                        continue
                    p_path = (prof_dir / f"{mod_key}.yaml").resolve()
                    if not p_path.is_relative_to(repo_root.resolve()) or not p_path.is_file():
                        continue
                    prof = yaml.safe_load(p_path.read_text(encoding="utf-8")) or {}
                    if not isinstance(prof, dict):
                        continue
                    mod_id = str(prof.get("module_id") or mod_key)
                    modules.add(mod_id)
                    for study in prof.get("studies", []) or []:
                        if not isinstance(study, dict):
                            continue
                        sid = str(study.get("id", "")).strip()
                        if not sid:
                            continue
                        items.append(
                            {
                                "id": sid,
                                "module_id": mod_id,
                                "type": str(study.get("type", "unknown")),
                                "question": str(
                                    study.get("question")
                                    or study.get("title")
                                    or study.get("summary")
                                    or sid
                                ),
                                "prerequisites": list(study.get("prerequisites", []) or []),
                                "arms": study.get("arms", []),
                                "replication": study.get("replication", {}),
                                "config_sha256": _study_config_digest(repo_root, study),
                                "checks_count": len(study.get("checks", []) or []),
                                "source_paths": study.get("source_paths", []),
                                "checks": study.get("checks", []),
                                "outputs": study.get("outputs", []),
                                "scope": study.get("scope"),
                                "factors": study.get("factors"),
                                "cost": study.get("cost"),
                                "seeds": study.get("seeds"),
                                "metric": study.get("metric"),
                                "stop_rule": study.get("stop_rule"),
                                "data_permissions": study.get("data_permissions"),
                                "revision": hashlib.sha256(
                                    json.dumps(study, sort_keys=True, default=str).encode()
                                ).hexdigest(),
                                "status": "registered_not_run",
                            }
                        )
    payload = {
        "studies": items,
        "modules": sorted(modules),
        "load_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "observed_at_utc": _utc_now(),
    }
    _STUDY_CACHE[key] = (revision, payload)
    return payload


def list_studio_studies(
    repo_root: Path,
    *,
    query: str = "",
    module: str = "",
    page: int = 1,
    page_size: int = 20,
) -> dict[str, Any]:
    """Search, filter, and paginate registered repository studies (A09, A28).

    Args:
        repo_root: Resolved repository root directory.
        query: Optional case-insensitive substring match against ID or question.
        module: Optional exact module ID filter.
        page: 1-based page number.
        page_size: Number of items per page (clamped to ``[5, 100]``).

    Returns:
        Paginated catalog dictionary with ``total``, ``items``, ``modules``, and timestamps.
    """
    catalog = _load_study_catalog_cached(repo_root.resolve())
    q = query.strip().lower()
    mod = module.strip().lower()
    filtered = [
        item
        for item in catalog["studies"]
        if (not mod or str(item["module_id"]).lower() == mod)
        and (
            not q
            or q in str(item["id"]).lower()
            or q in str(item["question"]).lower()
            or q in str(item["type"]).lower()
        )
    ]
    safe_size = max(5, min(100, int(page_size)))
    safe_page = max(1, int(page))
    start = (safe_page - 1) * safe_size
    return {
        "total": len(filtered),
        "page": safe_page,
        "page_size": safe_size,
        "modules": catalog["modules"],
        "load_ms": catalog["load_ms"],
        "observed_at_utc": catalog["observed_at_utc"],
        "items": filtered[start : start + safe_size],
    }


def preview_study_dry_run(repo_root: Path, study_id: str) -> dict[str, Any]:
    """Render a non-executing dry-run summary for one study ID (A09, A29).

    Args:
        repo_root: Resolved repository root directory.
        study_id: Registered study identifier.

    Returns:
        Summary dictionary marking ``passed=False``, ``execution="dry_run"``,
        and retaining the raw domain payload for inspection.
    """
    clean_id = study_id.strip()
    require(bool(clean_id), "study_id must be non-empty")
    catalog = _load_study_catalog_cached(repo_root.resolve())
    match = next((study for study in catalog["studies"] if study["id"] == clean_id), None)
    if match is None or match["type"] != "code_check":
        return {
            "study_id": clean_id,
            "execution": "not_started",
            "summary_label": "Blocked (not executed)",
            "passed": False,
            "step_count": 0,
            "blocked_count": 1,
            "empirical_not_run": [clean_id] if match else [],
            "observed_at_utc": _utc_now(),
            "preflight": {"execution": "not_started"},
            "raw_payload": {"study": match},
        }
    try:
        from research_tools.studies.study_runner import run_study_checks

        raw = run_study_checks(repo_root.resolve(), study_id=clean_id, dry_run=True)
        steps = list(raw.get("steps", []))
        blocked = [s for s in steps if s.get("blocked_by")]
        return {
            "study_id": clean_id,
            "execution": "dry_run",
            "summary_label": "Planned (not executed)",
            "preflight": {"execution": "not_started"},
            "passed": False,
            "step_count": len(steps),
            "blocked_count": len(blocked),
            "empirical_not_run": list(raw.get("empirical_studies_not_run", [])),
            "observed_at_utc": _utc_now(),
            "raw_payload": raw,
        }
    except Exception as exc:
        catalog = _load_study_catalog_cached(repo_root.resolve())
        match = next((s for s in catalog["studies"] if s["id"] == clean_id), None)
        return {
            "study_id": clean_id,
            "execution": "dry_run",
            "summary_label": "Planned (catalog drift warning — not executed)",
            "passed": False,
            "step_count": 1 if match else 0,
            "blocked_count": 1,
            "empirical_not_run": [],
            "observed_at_utc": _utc_now(),
            "raw_payload": {"study": match, "validation_warning": str(exc)},
        }


def inspect_resolved_config(
    repo_root: Path,
    *,
    overrides: Sequence[str] = (),
) -> dict[str, Any]:
    """Resolve ``config/base/default.yaml`` with optional overrides and diff view (A07, A08).

    Args:
        repo_root: Resolved repository root directory.
        overrides: Sequence of ``key=value`` dotted override strings.

    Returns:
        Dictionary with ``resolved_sha256``, ``diff_from_default``, ``views``
        (``basic``, ``research``, ``expert``), and ``reward_note``.
    """
    from omegaconf import OmegaConf

    from configuration import apply_overrides
    from configuration.configuration_loader import load_config_overlay
    from configuration.hashing import config_sha256, resolved_config_mapping

    source = _resolve_safe_path(repo_root, str(_DEFAULT_CONFIG_REL))
    require(source.is_file(), "default configuration missing")
    clean = [item.strip() for item in overrides if item.strip()]
    require(not any("${" in item for item in clean), "interpolation in overrides is not supported")
    try:
        config = load_config_overlay(source)
        base = OmegaConf.to_container(config, resolve=True)
        resolved = OmegaConf.to_container(apply_overrides(config, clean), resolve=True)
    except (ValueError, KeyError, TypeError) as exc:
        raise InvariantViolationError("invalid configuration or override") from exc
    require(
        isinstance(base, dict) and isinstance(resolved, dict), "configuration must be a mapping"
    )
    redacted_base = _redact_mapping(base)
    redacted_resolved = _redact_mapping(resolved)
    diffs = _flatten_diff(redacted_base, redacted_resolved)
    views = {
        "basic": {
            "data": redacted_resolved.get("data", {}),
            "account": redacted_resolved.get("account", {}),
        },
        "research": {
            "env": redacted_resolved.get("env", {}),
            "features": redacted_resolved.get("features", {}),
            "splits": redacted_resolved.get("data", {}).get("split", {}),
        },
        "expert": redacted_resolved,
    }
    return {
        "source_path": str(_DEFAULT_CONFIG_REL),
        "resolved_sha256": config_sha256(resolved_config_mapping(resolved)),
        "override_count": len([o for o in overrides if o.strip()]),
        "diff_from_default": diffs,
        "views": views,
        "reward_note": (
            "CLI --reward is a legacy sweep-shaping selector; the economic objective "
            "is configured separately via env.reward_mode."
        ),
        "observed_at_utc": _utc_now(),
    }


def inspect_dataset_governance(repo_root: Path) -> dict[str, Any]:
    """Inspect configured dataset paths and split declarations without scanning bar data.

    Args:
        repo_root: Repository containing the canonical configuration.

    Returns:
        Declared intervals, bounded file metadata and unverified identity status.
    """
    import stat
    from datetime import date

    from features.pipeline.feature_cache_identity import FEATURE_CACHE_VERSION

    root = repo_root.resolve()
    cfg = _load_default_yaml(root)
    if not cfg or not isinstance(cfg.get("data"), dict):
        raise ValueError("Canonical dataset configuration is unavailable")
    data = cfg["data"]
    splits = data.get("split") or {}
    timeline: list[dict[str, Any]] = []
    previous_end: date | None = None
    chronology_valid = True
    for role, label, start_key, end_key in (
        ("train", "Training", "train_start", "train_end"),
        ("development", "Development validation", "validation_start", "validation_end"),
        ("report_only", "Locked report period", "test_start", "test_end"),
    ):
        start, end = splits.get(start_key), splits.get(end_key)
        if start is None and end is None:
            continue
        try:
            first, last = date.fromisoformat(str(start)), date.fromisoformat(str(end))
            valid = first <= last and (previous_end is None or first > previous_end)
        except ValueError:
            valid = False
        if not valid:
            chronology_valid = False
        elif previous_end is not None and first > previous_end + timedelta(days=1):
            timeline.append(
                {
                    "role": f"gap_before_{role}",
                    "label": "Unassigned interval",
                    "start": (previous_end + timedelta(days=1)).isoformat(),
                    "end": (first - timedelta(days=1)).isoformat(),
                    "selection_blocked": True,
                }
            )
        timeline.append(
            {
                "role": role,
                "label": label,
                "start": str(start) if start is not None else None,
                "end": str(end) if end is not None else None,
                "selection_blocked": role != "development",
                "valid": valid,
            }
        )
        if valid:
            previous_end = last

    files: list[dict[str, Any]] = []
    seen: set[str] = set()
    truncated = False
    for dataset in (data.get("datasets") or {}).values():
        if not isinstance(dataset, dict):
            continue
        directory = Path(str(dataset.get("raw_dir", data.get("raw_dir", "data"))))
        groups = [("M1", dataset.get("m1_files")), ("ticks", dataset.get("tick_files"))]
        groups.extend((dataset.get("timeframe_files") or {}).items())
        for timeframe, symbols in groups:
            if not isinstance(symbols, dict):
                continue
            for symbol, filename in symbols.items():
                if not isinstance(filename, str):
                    continue
                target = (root / directory / filename).resolve()
                if not target.is_relative_to(root):
                    continue
                rel = target.relative_to(root).as_posix()
                if rel in seen:
                    continue
                if len(files) >= 120:
                    truncated = True
                    continue
                seen.add(rel)
                item: dict[str, Any] = {
                    "path": rel,
                    "symbol": str(symbol),
                    "timeframe": str(timeframe),
                    "kind": "ticks" if timeframe == "ticks" else "bars",
                    "status": "missing",
                    "manifest_status": "missing",
                    "size_bytes": None,
                }
                try:
                    info = target.stat()
                    if not stat.S_ISREG(info.st_mode):
                        raise OSError("not a regular file")
                    item.update(status="present", size_bytes=info.st_size)
                    manifest = target.with_name(target.name + ".manifest.json").resolve()
                    if not manifest.is_relative_to(root):
                        raise OSError("manifest outside repository")
                    try:
                        if manifest.exists() and not manifest.is_file():
                            raise OSError("manifest is not a regular file")
                        with manifest.open("rb") as stream:
                            payload = stream.read(65537)
                        if len(payload) > 65536:
                            raise ValueError("manifest too large")
                        document = json.loads(payload)
                        digest = document.get("sha256") if isinstance(document, dict) else None
                        if not isinstance(digest, str) or not re.fullmatch(
                            r"[a-fA-F0-9]{64}", digest
                        ):
                            raise ValueError("invalid digest")
                        item.update(manifest_status="declared_unverified", declared_sha256=digest)
                    except FileNotFoundError:
                        pass
                    except (OSError, ValueError, UnicodeError):
                        item["manifest_status"] = "failed"
                except FileNotFoundError:
                    pass
                except OSError:
                    item["status"] = "failed"
                files.append(item)

    cache_dir = (root / str(data.get("cache_dir", "cache"))).resolve()
    cache_present = cache_dir.is_relative_to(root) and cache_dir.is_dir()
    return {
        "observed_at_utc": _utc_now(),
        "declared": {
            "raw_dir": data.get("raw_dir"),
            "symbols": data.get("symbols"),
            "timezone": data.get("tz"),
            "timestamp_clock": data.get("timestamp_clock"),
            "timestamp_convention": data.get("bar_timestamp_convention"),
            "session": cfg.get("session"),
        },
        "measured": {
            "file_count": len(files),
            "files": files,
            "truncated": truncated,
            "status": "metadata_only",
            "coverage_status": "unmeasured",
            "quality_status": "unmeasured",
        },
        "split_timeline": timeline,
        "split_config": _redact_mapping(splits),
        "chronology_status": (
            "declared_valid"
            if chronology_valid
            and all(
                splits.get(key) is not None
                for key in ("train_start", "train_end", "test_start", "test_end")
            )
            else "unknown_or_invalid"
        ),
        "causality_contract": {
            "htf_alignment": "Higher-timeframe values become available after close and align forward.",
            "fit_scope": "Train rows only; later rows reuse the last training state.",
            "session_mask": "Eligibility mask only; all bars remain in the feature dataset.",
        },
        "cache_status": {
            "mode": data.get("feature_cache_mode"),
            "cache_dir": data.get("cache_dir"),
            "status": "directory_present" if cache_present else "missing",
            "feature_version": FEATURE_CACHE_VERSION,
            "identity_status": "unverified",
            "identity_rule": "Feature version and content hash are required. No cache content was verified.",
        },
    }


def _extract_run_payload(run_dir: Path) -> dict[str, Any]:
    """Read run metadata without treating unreadable files as absent.

    Args:
        run_dir: Directory containing the run's manifest and summary files.

    Returns:
        Parsed documents keyed by filename, plus an ``_errors`` list.
    """
    payload: dict[str, Any] = {}
    errors: list[str] = []
    for fname in (
        "experiment_run.json",
        "manifest.json",
        "run_manifest.json",
        "summary.json",
        "metrics.json",
        "report_export_timing.json",
    ):
        candidate = run_dir / fname
        if not candidate.is_file():
            continue
        try:
            loaded = json.loads(candidate.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("expected an object")
            payload[fname] = loaded
        except (OSError, UnicodeError, ValueError):
            errors.append(f"{fname} is unreadable or invalid")
    payload["_errors"] = errors
    return payload


def _classify_policy(merged: Mapping[str, Any]) -> tuple[str, str]:
    """Classify explicit policy provenance without inferring it from a filename.

    Args:
        merged: Combined run metadata containing policy and checkpoint fields.

    Returns:
        Machine-readable policy class and its display label.
    """
    raw = str(
        merged.get("policy_type") or merged.get("policy_kind") or merged.get("runner") or ""
    ).lower()
    if "random" in raw:
        return "random_policy", "Random Policy (Sanity Only)"
    if "baseline" in raw or "rule" in raw:
        return "rule_baseline", "Rule Baseline"
    checkpoint = merged.get("checkpoint")
    if (
        "checkpoint" in raw
        or "reanalyze" in raw
        or merged.get("checkpoint_sha256")
        or merged.get("checkpoint_path")
        or (isinstance(checkpoint, Mapping) and checkpoint.get("path"))
    ):
        return "checkpoint_evaluation", "Checkpoint Evaluation"
    return "unknown", "Unknown Policy"


def _development_selection_errors(
    repo_root: Path, run_dir: Path, manifest: Mapping[str, Any]
) -> list[str]:
    """Verify selection dates against the owning config and recorded source context.

    Args:
        repo_root: Repository containing the run's resolved configuration.
        run_dir: Directory owning the recorded run.
        manifest: Run manifest with config and metrics protocol identities.

    Returns:
        Reasons the development selection cannot be verified.
    """
    from omegaconf import OmegaConf

    from evaluation.metrics.study_design import DateWindow
    from evaluation.period_role import evaluation_input_end, evaluation_period_start
    from training.configuration.research_protocol import EXPECTED_EXPOSED

    try:
        config = manifest["config"]
        path = (repo_root / str(config["path"])).resolve()
        if path != (run_dir / "config.yaml").resolve() or not path.is_relative_to(
            repo_root.resolve()
        ):
            raise ValueError("config is outside the owning run")
        if hashlib.sha256(path.read_bytes()).hexdigest() != config["sha256"]:
            raise ValueError("config hash mismatch")
        cfg = OmegaConf.load(path)
        split = manifest["split"]
        protocol = manifest["metrics_protocol"]
        context = protocol["source_context"]

        def day(value: Any) -> date:
            """Parse a canonical ISO date from the recorded protocol.

            Args:
                value: Date value from the protocol document.

            Returns:
                Parsed calendar date.
            """
            parsed = date.fromisoformat(str(value))
            if parsed.isoformat() != str(value):
                raise ValueError("noncanonical date")
            return parsed

        start = day(split["train_start"])
        train_end = day(split["train_end"])
        evaluation_start = day(split["evaluation_start"])
        evaluation_end = day(split["evaluation_end"])
        test_start = day(split["test_start"])
        test_end = day(split["test_end"])
        if not start <= train_end < evaluation_start <= evaluation_end < test_start <= test_end:
            raise ValueError("invalid chronology")
        for key in ("train_start", "train_end", "test_start", "test_end"):
            if str(cfg.data.split[key]) != str(split[key]):
                raise ValueError("split differs from config")
        if str(cfg.evaluation.period_role) != "development_validation":
            raise ValueError("config is not development validation")
        if evaluation_period_start(cfg) != evaluation_start.isoformat():
            raise ValueError("evaluation start differs from config")
        if str(cfg.evaluation.development_end) != evaluation_end.isoformat():
            raise ValueError("evaluation end differs from config")
        if (
            protocol.get("evaluation_period_role") != "development_validation"
            or protocol.get("evaluation_scope") != "development_validation"
            or protocol.get("report_only_test_evaluation") != "not_applicable"
        ):
            raise ValueError("report stage or unknown evaluation scope")
        if protocol.get("development_validation_evaluation") != "completed":
            raise ValueError("development evaluation is incomplete")
        if (
            day(context["validation_decision_start"]) != evaluation_start
            or day(context["development_validation_end"]) != evaluation_end
        ):
            raise ValueError("source context differs from evaluation")
        loaded_end = day(context["loaded_data_end_inclusive"])
        if loaded_end > evaluation_end or evaluation_input_end(cfg) != loaded_end.isoformat():
            raise ValueError("loaded data cap differs from development boundary")
        exposed = DateWindow("exposed", *(day(value) for value in EXPECTED_EXPOSED))
        if DateWindow("training", start, train_end).overlaps(exposed) or DateWindow(
            "evaluation", evaluation_start, evaluation_end
        ).overlaps(exposed):
            raise ValueError("selection overlaps exposed report period")
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        return [f"Development selection provenance is unverified: {exc}"]
    return []


@dataclass(frozen=True)
class SelectionAdmission:
    """Admission supplied by a trusted study registry, never by a browser request."""

    receipt_path: Path
    expected_identity: Mapping[str, Any]
    required_gates: Mapping[str, str | Sequence[str]]


def _has_selection_admission(
    repo_root: Path,
    run_dir: Path,
    manifest: Mapping[str, Any],
    admission: SelectionAdmission | None,
) -> bool:
    """Require a separately registered receipt bound to this run's identity.

    Args:
        repo_root: Repository containing the receipt and evidence.
        run_dir: Directory owning the recorded run.
        manifest: Run manifest whose identity must match the receipt.
        admission: Independently supplied selection admission, if available.

    Returns:
        Whether the receipt and required gates validate for this run.
    """
    from experiments.runs.run_admission import validate_admission_receipt

    if admission is None:
        return False
    try:
        identity = admission.expected_identity
        if not {"run_id", "config_sha256", "source_commit", "seed"} <= identity.keys():
            return False
        if (
            identity["run_id"] != run_dir.name
            or identity["config_sha256"] != manifest["config"]["sha256"]
            or identity["source_commit"] != manifest["source"]["head"]
            or identity["seed"] != manifest["seed"]
        ):
            return False
        receipt = admission.receipt_path.resolve()
        if not receipt.is_relative_to(repo_root.resolve()):
            return False
        validate_admission_receipt(
            receipt,
            expected_identity=identity,
            required_gates=admission.required_gates,
            evidence_root=repo_root,
        )
    except (OSError, KeyError, TypeError, ValueError):
        return False
    return True


def inspect_run_governance(
    repo_root: Path, rel_path: str, *, admission: SelectionAdmission | None = None
) -> dict[str, Any]:
    """Inspect run provenance, outcomes and metrics with explicit validity limits.

    Args:
        repo_root: Repository containing the recorded run.
        rel_path: Repository-relative run directory.
        admission: Independent selection admission, if available.

    Returns:
        Run metadata, metric values and reasons limiting selection or comparison.
    """
    from artifacts.typed_manifests import RunManifest, validate_run_document

    target = _resolve_safe_path(repo_root, rel_path)
    require(target.is_dir(), "run directory not found")
    data = _extract_run_payload(target)
    manifest = data.get("run_manifest.json", {})
    legacy = {**data.get("experiment_run.json", {}), **data.get("manifest.json", {})}
    summary = data.get("summary.json", {}) or data.get("metrics.json", {})
    merged = {**legacy, **manifest, **summary}
    errors = list(data["_errors"])
    validity = "legacy" if legacy or summary or manifest else "unknown"
    if "manifest_version" in manifest:
        try:
            validate_run_document(manifest)
            RunManifest.from_document(manifest)
            if set(manifest["checkpoint"]) != {"path", "sha256", "kind"}:
                raise ValueError("checkpoint block must declare path, sha256 and kind")
            validity = "valid"
        except ValueError as exc:
            errors.append(str(exc))
    elif "manifest_version" in legacy:
        errors.append("Legacy manifest version is not a validated v7 run document.")
    if errors:
        validity = "invalid"
    report = data.get("report_export_timing.json", {})
    protocol = manifest.get("metrics_protocol", {})
    protocol = protocol if isinstance(protocol, Mapping) else {}
    roles = [
        protocol.get("evaluation_period_role"),
        report.get("evaluation_period_role"),
        merged.get("period_role"),
        merged.get("evidence_role"),
    ]
    declarations = {str(value) for value in roles if isinstance(value, str) and value}
    evidence_role = str(
        next((value for value in roles if isinstance(value, str) and value), "unknown")
    )
    training = manifest.get("training_protocol", {})
    training = training if isinstance(training, Mapping) else {}
    campaign = training.get("plan2_campaign_identity", {})
    campaign = campaign if isinstance(campaign, Mapping) else {}
    study_id = training.get("study_id") or campaign.get("campaign_id")
    split = manifest.get("split", {})
    execution = manifest.get("execution_protocol", {})
    execution = execution if isinstance(execution, Mapping) else {}
    workers = training.get("worker_seeds")
    seed = manifest.get("seed")
    valid_workers = (
        type(seed) is int
        and isinstance(workers, list)
        and bool(workers)
        and all(type(value) is int and value == seed + index for index, value in enumerate(workers))
        and training.get("seed") == seed
    )
    required = {
        "study_id": isinstance(study_id, str) and bool(study_id.strip()),
        "datasets": isinstance(manifest.get("datasets"), Mapping) and bool(manifest["datasets"]),
        "split": isinstance(split, Mapping)
        and all(
            isinstance(split.get(key), str) and bool(split[key].strip())
            for key in (
                "train_start",
                "train_end",
                "test_start",
                "evaluation_start",
                "evaluation_end",
            )
        ),
        "action_schema": isinstance(manifest.get("action_schema"), Mapping)
        and bool(manifest.get("action_schema")),
        "execution_protocol": all(
            isinstance(execution.get(key), Mapping) and bool(execution[key])
            for key in ("costs", "trading_policy", "execution")
        )
        and bool(execution.get("primary_symbol")),
        "seed_protocol": valid_workers
        and training.get("algorithm") in {"ppo", "sac"}
        and type(training.get("requested_steps")) is int
        and training["requested_steps"] > 0,
    }
    missing_protocol = [key for key, present in required.items() if not present]
    allowed_roles = {"development_validation", "development"}
    selection_errors = _development_selection_errors(repo_root, target, manifest)
    selection_blocked = (
        validity != "valid"
        or len(declarations) != 1
        or evidence_role not in allowed_roles
        or bool(missing_protocol)
        or bool(selection_errors)
        or not _has_selection_admission(repo_root, target, manifest, admission)
    )

    def identity_digest(value: Any) -> str:
        """Digest a nonempty identity mapping, preserving unknown provenance.

        Args:
            value: Candidate identity mapping from the run metadata.

        Returns:
            Canonical JSON digest, or ``unknown`` when the identity is unavailable.
        """
        if not isinstance(value, Mapping) or not value:
            return "unknown"
        try:
            encoded = json.dumps(
                value, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        except (TypeError, ValueError):
            return "unknown"
        return hashlib.sha256(encoded).hexdigest()

    seed_protocol = {
        "seed": seed,
        "worker_seeds": workers,
        "algorithm": training.get("algorithm"),
        "requested_steps": training.get("requested_steps"),
    }
    comparison_identity = {
        "study_id": study_id if required["study_id"] else "unknown",
        "split": identity_digest(split),
        "action_schema": identity_digest(manifest.get("action_schema")),
        "execution_protocol": identity_digest(execution),
        "seed_protocol": identity_digest(seed_protocol) if required["seed_protocol"] else "unknown",
    }
    dataset_identity = identity_digest(manifest.get("datasets")) if manifest else "unknown"
    cost_model = identity_digest(execution.get("costs"))
    risk_limits = identity_digest(execution.get("trading_policy"))
    action_mode = identity_digest(manifest.get("action_schema"))
    breached = bool(merged.get("breached") or merged.get("breach_latched"))
    trade_count = merged.get("trade_count")
    pnl = merged.get("net_pnl_usd")
    if breached:
        outcome = "breached"
    elif type(trade_count) is int and trade_count == 0:
        outcome = "no_trade"
    elif isinstance(pnl, (int, float)) and not isinstance(pnl, bool) and pnl < 0:
        outcome = "negative"
    elif validity in {"unknown", "invalid"}:
        outcome = "incomplete"
    else:
        outcome = str(merged.get("outcome") or "normal")
    checkpoints = [
        p.relative_to(repo_root.resolve()).as_posix()
        for p in target.rglob("*")
        if p.is_file() and p.suffix.lower() in {".zip", ".pt", ".pth"}
    ][:25]
    policy_type, policy_label = _classify_policy(merged)
    return {
        "run_id": str(merged.get("run_id") or target.name),
        "rel_path": target.relative_to(repo_root.resolve()).as_posix(),
        "study_id": str(study_id or "unassigned"),
        "comparison_identity": comparison_identity,
        "missing_protocol_fields": missing_protocol,
        "policy_type": policy_type,
        "policy_label": policy_label,
        "action_mode": str(action_mode),
        "evidence_role": evidence_role,
        "selection_blocked": selection_blocked,
        "selection_errors": selection_errors,
        "validity": validity,
        "validation_errors": errors,
        "outcome": outcome,
        "dataset_identity": str(dataset_identity),
        "cost_model": str(cost_model),
        "risk_limits": str(risk_limits),
        "seed": merged.get("seed"),
        "metrics": {
            name: _safe_metric(merged.get(name))
            for name in (
                "net_pnl_usd",
                "sharpe_ratio",
                "max_drawdown_pct",
                "win_rate_pct",
                "trade_count",
            )
        },
        "checkpoints": checkpoints,
        "observed_at_utc": _utc_now(),
    }


def verify_checkpoint_eligibility(
    repo_root: Path,
    run_path: str,
    checkpoint_rel: str,
    *,
    expected_identity: Mapping[str, Any] | None = None,
    maximum_timesteps: int | None = None,
) -> dict[str, Any]:
    """Verify ownership and a resumable receipt against an independently supplied fit identity.

    Args:
        repo_root: Repository containing the run and checkpoint.
        run_path: Repository-relative owning run directory.
        checkpoint_rel: Repository-relative checkpoint filename.
        expected_identity: Independent fit identity, or ``None`` if unavailable.
        maximum_timesteps: Upper bound on completed transitions, when known.

    Returns:
        Eligibility classification, reasons and whether resume is allowed.
    """
    from artifacts.checkpoint_resume import validate_checkpoint_receipt
    from artifacts.typed_manifests import RunManifest, validate_run_document

    def result(classification: str, reason: str) -> dict[str, Any]:
        """Build a timestamped eligibility decision.

        Args:
            classification: Checkpoint eligibility classification.
            reason: Explanation for the classification.

        Returns:
            Decision with resume permission derived from the classification.
        """
        return {
            "classification": classification,
            "resume_allowed": classification == "verified",
            "reasons": [reason],
            "observed_at_utc": _utc_now(),
        }

    try:
        run_dir = _resolve_safe_path(repo_root, run_path)
        ckpt = _resolve_safe_path(repo_root, checkpoint_rel)
    except InvariantViolationError as exc:
        return result("incompatible", str(exc))
    if not ckpt.is_relative_to(run_dir):
        return result("incompatible", "Checkpoint is outside its owning run.")
    if not ckpt.is_file():
        return result("missing", "Checkpoint file does not exist.")
    manifest_file = run_dir / "run_manifest.json"
    if not manifest_file.is_file():
        return result("discovered", "No run manifest is available.")
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("run manifest must be an object")
        validate_run_document(manifest)
        identity = RunManifest.from_document(manifest)
        if identity.checkpoint_kind != "full_resume" or identity.checkpoint_path is None:
            raise ValueError("run manifest does not declare a full-resume checkpoint")
        recorded_path = (repo_root.resolve() / identity.checkpoint_path).resolve()
        if recorded_path != ckpt:
            raise ValueError("checkpoint path differs from the owning run manifest")
        from artifacts.identity import file_sha256

        if file_sha256(ckpt) != identity.checkpoint_sha256:
            raise ValueError("checkpoint hash differs from the owning run manifest")
        if expected_identity is None or maximum_timesteps is None:
            return result(
                "discovered", "Registered fit identity and budget are required for resume."
            )
        from artifacts.checkpoint_resume import build_checkpoint_identity

        normalized = build_checkpoint_identity(**dict(expected_identity))
        if (
            normalized != dict(expected_identity)
            or normalized["requested_transitions"] != maximum_timesteps
        ):
            raise ValueError("registered fit identity or budget is incomplete")
        if expected_identity.get("seed") != identity.seed:
            raise ValueError("registered seed differs from the owning run manifest")
        config = manifest["config"]
        source = manifest["source"]
        snapshot = (repo_root / str(config["path"])).resolve()
        if snapshot != (run_dir / "config.yaml").resolve() or not snapshot.is_relative_to(
            repo_root.resolve()
        ):
            raise ValueError("run config snapshot is outside the owning run")
        if file_sha256(snapshot) != config.get("sha256"):
            raise ValueError("run config snapshot differs from its manifest")
        if expected_identity.get("source_commit") != source.get("head"):
            raise ValueError("registered source differs from the owning run manifest")
        validate_checkpoint_receipt(
            ckpt,
            expected_identity=expected_identity,
            maximum_timesteps=maximum_timesteps,
            require_training_runtime=True,
        )
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        return result("incompatible", str(exc))
    return result("verified", "Run ownership, checkpoint hash and resumable receipt verified.")


def compare_studio_runs(
    repo_root: Path,
    run_paths: Sequence[str],
    *,
    admissions: Mapping[str, SelectionAdmission] | None = None,
) -> dict[str, Any]:
    """Compare runs while withholding selection for unknown or incompatible provenance.

    Args:
        repo_root: Repository containing the runs.
        run_paths: Repository-relative paths of at least two runs.
        admissions: Optional independent selection admissions keyed by run path.

    Returns:
        Run reports, provenance differences and the selection permission.
    """
    require(len(run_paths) >= 2, "select at least 2 runs to compare")
    runs = [
        inspect_run_governance(repo_root, p, admission=(admissions or {}).get(p)) for p in run_paths
    ]
    differences: list[str] = []
    for field_name in (
        "dataset_identity",
        "evidence_role",
        "cost_model",
        "risk_limits",
        "action_mode",
    ):
        vals = {str(r[field_name]) for r in runs}
        if len(vals) > 1:
            differences.append(f"{field_name}: {sorted(vals)}")
        if "unknown" in vals:
            differences.append(f"{field_name}: unavailable")
    for field_name in ("study_id", "split", "action_schema", "execution_protocol", "seed_protocol"):
        vals = {str(r["comparison_identity"][field_name]) for r in runs}
        if len(vals) > 1:
            differences.append(f"{field_name}: {sorted(vals)}")
        if "unknown" in vals:
            differences.append(f"{field_name}: unavailable")
    blocked = any(r["selection_blocked"] for r in runs)
    status = "blocked" if blocked else "diagnostic" if differences else "comparable"
    return {
        "status": status,
        "selection_allowed": status == "comparable",
        "differences": differences,
        "runs": runs,
        "observed_at_utc": _utc_now(),
    }


def build_action_preview(repo_root: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Build a non-executing launch preview enforcing locked OOS refusal (A11, A16).

    Args:
        repo_root: Resolved repository root directory.
        payload: Preview request dictionary (action, study_id, period_role, seed, overrides).

    Returns:
        Deterministic ``ActionPreview`` dictionary with ``executed=False``.
    """
    action = str(payload.get("action", "train")).strip().lower()
    period_role = str(payload.get("period_role", "development")).strip().lower()
    study_id = str(payload.get("study_id", "unassigned")).strip()
    seed = payload.get("seed", 42)
    require(type(seed) is int and seed >= 0, "invalid seed")
    require(bool(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", study_id)), "invalid study ID")
    require(action in {"train", "evaluate", "resume"}, "unsupported action")
    overrides = [str(x) for x in payload.get("overrides", [])]
    cfg = inspect_resolved_config(repo_root, overrides=overrides)
    blocking: list[str] = []
    actual = cfg["views"]["expert"].get("evaluation", {}).get("period_role", "unknown")
    if actual != "development_validation":
        blocking.append("Effective config does not declare development validation.")
    if (repo_root / "outputs" / "runs" / study_id / f"seed_{seed}").exists():
        blocking.append("Output already exists.")
    if not any(item["id"] == study_id for item in _load_study_catalog_cached(repo_root)["studies"]):
        blocking.append("Study is not registered.")
    if period_role != "development_validation":
        blocking.append("A verified development validation window is required.")
    if not (repo_root / "data").is_dir():
        blocking.append("Data directory unavailable.")
    if not (repo_root / "config/base/default.yaml").is_file():
        blocking.append("Missing default configuration.")
    blocking.append("Admission has not been verified for this draft.")
    if any(tok in period_role for tok in ("locked", "report", "holdout")):
        blocking.append(
            "Selection/training launch is blocked on locked or report-only OOS interval."
        )

    preview_payload = {
        "action": action,
        "study_id": study_id,
        "period_role": period_role,
        "seed": seed,
        "resolved_sha256": cfg["resolved_sha256"],
        "overrides": overrides,
    }
    return {
        "preview_id": _sha256_json(preview_payload)[:16],
        "actual_period_role": actual,
        "executed": False,
        "action": action,
        "study_id": study_id,
        "period_role": period_role,
        "seed": seed,
        "resolved_config_sha256": cfg["resolved_sha256"],
        "output_scope": f"outputs/runs/{study_id}/seed_{seed}",
        "resource_estimate": {
            "kind": "estimate_only",
            "assumption": "Depends on allocation type and dataset length; not a completion guarantee.",
        },
        "blocking_reasons": blocking,
        "can_submit": len(blocking) == 0,
        "observed_at_utc": _utc_now(),
    }


def inspect_risk_parity(repo_root: Path) -> dict[str, Any]:
    """Inspect configured training limits and report the limits of live verification.

    Args:
        repo_root: Repository containing the canonical configuration.

    Returns:
        Effective simulation guardrail settings and explicitly unknown runtime state.
    """
    from omegaconf import OmegaConf

    from qrl.studio.risk import StudioRiskLedger
    from simulation.environment.trading_environment_factory import max_loss_per_trade
    from trading.account.cfd_policy import CfdFirmPolicyProfile
    from trading.policy import resolve_trading_policy

    root = repo_root.resolve()
    config_path = (root / _DEFAULT_CONFIG_REL).resolve()
    if not config_path.is_relative_to(root) or not config_path.is_file():
        raise ValueError("Canonical risk configuration is unavailable")
    cfg = OmegaConf.load(config_path)
    ledger = StudioRiskLedger(cfg)
    policy = resolve_trading_policy(cfg)
    guardrails = ledger.guardrails
    initial = ledger.initial
    daily_pct = guardrails.daily_loss_limit_pct
    maximum_pct = guardrails.max_loss_limit_initial_pct
    profiles = OmegaConf.select(cfg, "broker_providers.cfd_policy_profiles", default={})
    if not isinstance(profiles, Mapping):
        raise ValueError("invalid CFD policy profiles")
    profile_status = []
    for raw in profiles.values():
        profile = CfdFirmPolicyProfile.from_mapping(dict(raw))
        profile_status.append(
            {
                "policy_id": profile.policy_id,
                "firm_id": profile.firm_id,
                "state": str(profile.state),
            }
        )
    return {
        "observed_at_utc": _utc_now(),
        "live_broker_locked": True,
        "basis": "initial_balance_usd",
        "initial_balance_usd": initial,
        "policy_mode": policy.mode,
        "risk_per_trade_ceiling_usd": max_loss_per_trade(cfg),
        "risk_per_trade_pct": guardrails.risk_per_trade_limit_pct,
        "limit_value_mode": guardrails.limit_value_mode,
        "max_drawdown_mode": guardrails.max_drawdown_mode,
        "limits": [
            {
                "name": "Daily loss",
                "tier": "hard",
                "usd": initial * daily_pct,
                "pct": daily_pct * 100,
                "breach_latch_supported": True,
            },
            {
                "name": "Maximum loss",
                "tier": "hard",
                "usd": initial * maximum_pct,
                "pct": maximum_pct * 100,
                "breach_latch_supported": True,
            },
        ],
        "runtime": {
            "status": "unavailable",
            "session_id": None,
            "daily_breach_latched": None,
            "maximum_breach_latched": None,
        },
        "cfd_policy_profiles": profile_status,
        "parity_gaps": [
            "No current account snapshot or live risk-gate state is supplied to Studio.",
            "Live CFD enforcement requires an effective policy for the exact firm, program, jurisdiction and platform.",
            "Configured training limits do not establish live execution parity.",
        ],
    }


def _csv_tail(path: Path) -> list[dict[str, str]]:
    """Read the header and last complete rows of a bounded telemetry file tail.

    Args:
        path: Local telemetry CSV file.

    Returns:
        Up to two complete rows, or an empty list if the file cannot be read.
    """
    try:
        with path.open("rb") as stream:
            header = stream.readline(16384)
            stream.seek(0, 2)
            size = stream.tell()
            offset = max(len(header), size - 65536)
            stream.seek(offset)
            tail = stream.read(65536)
        if offset > len(header):
            tail = tail.partition(b"\n")[2]
        text = (header + tail).decode("utf-8")
        return list(csv.DictReader(text.splitlines()))[-2:]
    except (OSError, UnicodeError, csv.Error):
        return []


def _training_progress(scope: Path, job: Mapping[str, Any]) -> dict[str, Any] | None:
    """Read the current seed after a verified sequential prefix of completed seeds.

    Args:
        scope: Output directory for the running training job.
        job: Job record with target seeds and transition count.

    Returns:
        Measured progress for the active seed, or ``None`` when unverified.
    """
    seeds = job.get("target_seeds")
    target = job.get("target_steps")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(seed) is not int for seed in seeds)
        or type(target) is not int
        or target <= 0
    ):
        return None
    samples: dict[int, tuple[dict[str, Any], Path]] = {}
    run_root = None
    limit = len(seeds) + 1
    paths = list(islice(scope.glob("*/model/training_progress.json"), limit))
    paths.extend(islice(scope.glob("*/seeds/seed*/model/training_progress.json"), limit))
    if len(paths) > len(seeds):
        return None
    for path in paths:
        if not path.resolve().is_relative_to(scope) or path.stat().st_size > 8192:
            return None
        try:
            sample = json.loads(path.read_text(encoding="utf-8"))
            seed = sample["seed"]
            multi_seed = path.parent.parent.parent.name == "seeds"
            current_root = path.parent.parent.parent.parent if multi_seed else path.parent.parent
            if (
                sample["schema"] != "training-progress-v1"
                or type(seed) is not int
                or seed not in seeds
                or seed in samples
                or sample["target_steps"] != target
                or (len(seeds) > 1 and not multi_seed)
                or (multi_seed and path.parent.parent.name != f"seed{seed}")
                or (run_root is not None and current_root != run_root)
            ):
                return None
            run_root = current_root
            samples[seed] = (sample, path)
        except (OSError, ValueError, TypeError, KeyError):
            return None
    if len(set(seeds)) != len(seeds):
        return None
    for index, seed in enumerate(seeds):
        if seed not in samples:
            return None
        sample, path = samples[seed]
        if sample.get("stage") == "training_complete":
            if type(sample.get("steps")) is not int or sample["steps"] < target:
                return None
            continue
        if sample.get("stage") != "training" or len(samples) != index + 1:
            return None
        return {
            **sample,
            "source": path.as_posix(),
            "completed_seeds": index,
            "total_seeds": len(seeds),
        }
    return None


def _job_measurements(
    root: Path, jobs: Sequence[dict[str, Any]]
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Read measured GPU samples and callback progress from active job outputs.

    Args:
        root: Repository containing the declared job outputs.
        jobs: Current Studio job records.

    Returns:
        Latest GPU sample and unambiguous training progress, when available.
    """
    gpu = None
    progress_samples = []
    active_jobs = 0
    for job in jobs:
        if job.get("status") != "running" or job.get("kind") != "train":
            continue
        active_jobs += 1
        if (job.get("worker_process") or {}).get("status") != "running":
            continue
        observed = job.get("worker_gpu_sample")
        if isinstance(observed, dict) and observed.get("scope") == "host_device_average":
            try:
                stamp = datetime.fromisoformat(observed["observed_at_utc"])
                if stamp.tzinfo and (
                    gpu is None or stamp > datetime.fromisoformat(str(gpu["observed_at_utc"]))
                ):
                    gpu = observed
            except (KeyError, TypeError, ValueError):
                pass
        for raw in job.get("required_outputs", []):
            scope = (root / str(raw)).resolve()
            if not scope.is_relative_to(root.resolve()) or not scope.is_dir():
                continue
            paths = [scope / "resources.csv"]
            paths.extend(islice(scope.glob("*/resources.csv"), 32))
            for path in paths:
                if not path.resolve().is_relative_to(scope):
                    continue
                rows = _csv_tail(path)
                if not rows:
                    continue
                row = rows[-1]
                try:
                    stamp = datetime.fromisoformat(row["timestamp_utc"])
                    value = float(row["gpu_utilization_pct"])
                    if stamp.tzinfo and (
                        gpu is None or stamp > datetime.fromisoformat(str(gpu["observed_at_utc"]))
                    ):
                        gpu = {
                            "observed_at_utc": stamp.isoformat(),
                            "value_pct": value,
                            "source": path.relative_to(root).as_posix(),
                            "scope": "host_device_average",
                        }
                except (KeyError, ValueError, TypeError):
                    continue
            progress = _training_progress(scope, job)
            if progress:
                progress["source"] = Path(progress["source"]).relative_to(root.resolve()).as_posix()
                progress_samples.append(progress)
    return gpu, progress_samples[0] if active_jobs == 1 and len(progress_samples) == 1 else None


def _measured_operations(
    now: datetime, gpu: Mapping[str, Any] | None, progress: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Summarize fresh measurements without estimating evaluation or unobserved work.

    Args:
        now: Current timezone-aware UTC time for freshness checks.
        gpu: Latest GPU utilization sample, if available.
        progress: Latest training callback progress, if available.

    Returns:
        Fresh measurements and an estimated training completion when supported.
    """

    def age(sample: Mapping[str, Any] | None, *, use_sample_limit: bool = False) -> float | None:
        """Return the age of a recent measurement in seconds.

        Args:
            sample: Measurement with an observed UTC timestamp, if available.
            use_sample_limit: Honor the GPU monitor's configured sampling interval.

        Returns:
            Age within the 30-second freshness window, or ``None``.
        """
        try:
            stamp = datetime.fromisoformat(str((sample or {})["observed_at_utc"]))
            seconds = (now - stamp).total_seconds()
            limit = (sample or {}).get("max_age_seconds", 30) if use_sample_limit else 30
            if (
                not isinstance(limit, (int, float))
                or isinstance(limit, bool)
                or not 0 < limit < float("inf")
            ):
                return None
            return seconds if 0 <= seconds <= limit else None
        except (KeyError, TypeError, ValueError):
            return None

    gpu_age = age(gpu, use_sample_limit=True)
    value = (gpu or {}).get("value_pct")
    valid_gpu = (
        gpu_age is not None
        and isinstance(value, (float, int))
        and not isinstance(value, bool)
        and 0 <= value <= 100
    )
    eta = None
    if progress and age(progress) is not None and progress.get("stage") == "training":
        try:
            elapsed = (
                datetime.fromisoformat(str(progress["observed_at_utc"]))
                - datetime.fromisoformat(str(progress["previous_at_utc"]))
            ).total_seconds()
            previous, steps, target = (
                progress[k] for k in ("previous_steps", "steps", "target_steps")
            )
            if (
                all(type(x) is int for x in (previous, steps, target))
                and 0 <= previous < steps <= target
                and elapsed > 0
            ):
                eta = (target - steps) * elapsed / (steps - previous)
        except (KeyError, TypeError, ValueError):
            pass
    return {
        "gpu_utilization": {
            "status": "measured" if valid_gpu else "unknown",
            "value_pct": value if valid_gpu else None,
            "age_seconds": gpu_age if valid_gpu else None,
            "source": (gpu or {}).get("source", "unmeasured"),
            "scope": (gpu or {}).get("scope"),
            "observed_at_utc": (gpu or {}).get("observed_at_utc") if valid_gpu else None,
        },
        "training_progress": {
            "status": "measured" if eta is not None else "unknown",
            "monitor_label": "train_prefix_monitor",
            "eta_scope": "active_seed_training",
            "eta_seconds": eta,
            "seed": (progress or {}).get("seed"),
            "completed_seeds": (progress or {}).get("completed_seeds"),
            "total_seeds": (progress or {}).get("total_seeds"),
            "source": (progress or {}).get("source", "unmeasured"),
            "observed_at_utc": (progress or {}).get("observed_at_utc") if eta is not None else None,
        },
    }


def _registered_goal_status(root: Path) -> dict[str, dict[str, str]]:
    """Report whether each action has a local registration to verify.

    Args:
        root: Workspace containing the admission registry.

    Returns:
        Goal statuses and reasons. A registration alone leaves status unknown.
    """
    from .admission import list_registered_actions

    try:
        actions = {item["action"] for item in list_registered_actions(root)}
    except (OSError, ValueError, InvariantViolationError):
        actions = set()
    return {
        goal: {
            "status": "unknown" if action in actions else "blocked",
            "reason": "Verify the registered revision before submission."
            if action in actions
            else "No local action registration is available.",
        }
        for goal, action in (
            ("train_rl", "train"),
            ("evaluate_run", "evaluate"),
            ("resume_run", "resume"),
        )
    }


def inspect_measured_operations(repo_root: Path, jobs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Read local worker measurements without querying the scheduler.

    Args:
        repo_root: Repository containing job output directories.
        jobs: Current Studio job records.

    Returns:
        Fresh utilization and progress information with explicit unknown states.
    """
    return _measured_operations(datetime.now(UTC), *_job_measurements(repo_root, jobs))


def studio_service_readiness(
    repo_root: Path, jobs: Sequence[dict[str, Any]] = ()
) -> dict[str, Any]:
    """Report shell availability separately from admission of individual goals.

    Args:
        repo_root: Repository containing configuration and registrations.
        jobs: Current Studio job records for measured status.

    Returns:
        Service and goal readiness with available worker measurements.
    """
    catalog = (repo_root / "config/studies/default.yaml").is_file()
    config = (repo_root / "config/base/default.yaml").is_file()
    return {
        "status": "ready",
        "scope": "studio_services",
        "training_admitted": False,
        "goals": {
            "browse_studies": {"status": "ready" if catalog else "blocked"},
            "browse_workspace": {"status": "ready"},
            "run_backtest": {"status": "unknown" if config else "blocked"},
            **_registered_goal_status(repo_root),
            "paper_mt5": {"status": "unknown"},
        },
        **inspect_measured_operations(repo_root, jobs),
    }


def inspect_operations_status(repo_root: Path, jobs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Return separated scheduler, worker, GPU utilization, and training progress status (A12, A21).

    Args:
        repo_root: Resolved repository root directory.
        jobs: Current Studio job list.

    Returns:
        Dictionary keeping scheduler RUNNING strictly distinct from measured GPU utilization.
    """
    observed = _utc_now()
    slurm = inspect_slurm_inventory()
    running_jobs = [j for j in jobs if j.get("status") == "running"]
    verified = [
        j for j in running_jobs if (j.get("worker_process") or {}).get("status") == "running"
    ]
    unverified = [
        j for j in running_jobs if (j.get("worker_process") or {}).get("status") != "running"
    ]
    return {
        "observed_at_utc": observed,
        "scheduler": {
            "status": "available" if slurm.get("available") else "unavailable",
            "source": "slurm.squeue",
            "detail": slurm,
            "observed_at_utc": observed,
        },
        "workers": {
            "status": "active" if verified else "unknown" if unverified else "idle",
            "active_count": len(verified),
            "unverified_count": len(unverified),
            "source": "studio.subprocess_handles",
            "observed_at_utc": observed,
        },
        **inspect_measured_operations(repo_root, jobs),
    }
