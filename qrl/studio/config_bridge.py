"""Read-only bridge exposing repository configs, variants, and checkpoints to QRL Studio."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_CHECKPOINT_SUFFIXES = frozenset({".zip", ".pt", ".safetensors"})


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    """Read a YAML file safely as a dictionary (empty dict when missing or malformed).

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed dictionary mapping or an empty dictionary.
    """
    if not path.is_file():
        return {}
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def _list_checkpoints(repo_root: Path, *, max_items: int = 80) -> list[str]:
    """Discover model checkpoint files under ``outputs/`` without escaping ``repo_root``.

    Args:
        repo_root: Resolved repository root path.
        max_items: Maximum number of checkpoint paths returned.

    Returns:
        Sorted list of relative POSIX checkpoint paths.
    """
    outputs = repo_root / "outputs"
    if not outputs.exists():
        return []
    found: list[str] = []
    for path in sorted(outputs.rglob("*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if len(found) >= max_items:
            break
        if path.suffix.lower() not in _CHECKPOINT_SUFFIXES or not path.is_file():
            continue
        resolved = path.resolve()
        if resolved.is_relative_to(repo_root):
            found.append(resolved.relative_to(repo_root).as_posix())
    return found


def load_training_config_schema(repo_root: Path) -> dict[str, Any]:
    """Extract real default training settings, variants, and checkpoints for the UI form.

    Args:
        repo_root: Resolved repository root path.

    Returns:
        Dictionary containing defaults from ``config/base/default.yaml``, registered
        variant IDs from ``config/variant_catalog.yaml``, and discovered checkpoints.
    """
    root = repo_root.resolve()
    base = _read_yaml_mapping(root / "config" / "base" / "default.yaml")
    catalog = _read_yaml_mapping(root / "config" / "variant_catalog.yaml")

    data_cfg = base.get("data", {}) if isinstance(base.get("data"), dict) else {}
    train_cfg = base.get("training", {})
    env_cfg = base.get("env", {})
    agent_cfg = base.get("agent", {})
    ppo_cfg = base.get("ppo", {}) if isinstance(base.get("ppo"), dict) else {}
    sac_cfg = base.get("sac", {}) if isinstance(base.get("sac"), dict) else {}
    reward_cfg = base.get("env", {}) if isinstance(base.get("env"), dict) else {}
    risk_cfg = base.get("risk", {})
    ftmo = base.get("ftmo", {})
    balance = base.get("account", {}).get("initial_balance")
    split_cfg = data_cfg.get("split", {}) if isinstance(data_cfg.get("split"), dict) else {}

    variants_raw = catalog.get("variants", [])
    variants: list[dict[str, str]] = []
    if isinstance(variants_raw, dict):
        for vid, meta in list(variants_raw.items())[:80]:
            label = str(meta.get("description", vid)) if isinstance(meta, dict) else str(vid)
            variants.append({"id": str(vid), "label": label[:90]})
    elif isinstance(variants_raw, list):
        for item in variants_raw[:80]:
            if isinstance(item, dict) and item.get("id"):
                vid = str(item["id"])
                variants.append({"id": vid, "label": str(item.get("description", vid))[:90]})
            elif isinstance(item, str):
                variants.append({"id": item, "label": item})

    if not any(item["id"] == "default" for item in variants):
        variants.insert(0, {"id": "default", "label": "Default base configuration"})

    symbols = data_cfg.get("symbols") or ["US100.cash", "US500.cash"]
    timeframes = data_cfg.get("timeframes") or ["M1", "M5", "M15", "H1", "H4", "D1"]

    return {
        "symbols": [str(s) for s in symbols],
        "primary_symbol": str(data_cfg.get("primary", symbols[0])),
        "timeframes": [str(tf) for tf in timeframes],
        "split": {
            "train_start": str(split_cfg.get("train_start", "2024-12-30")),
            "train_end": str(split_cfg.get("train_end", "2025-12-31")),
            "test_start": str(split_cfg.get("test_start", "2026-01-01")),
            "test_end": str(split_cfg.get("test_end", "2026-10-16")),
            "locked_oos": True,
        },
        "defaults": {
            "algorithm": str(agent_cfg.get("type", "ppo")).lower(),
            "learning_rate": float(ppo_cfg.get("learning_rate", 3e-4)),
            "batch_size": int(ppo_cfg.get("batch_size", 64)),
            "gamma": float(ppo_cfg.get("gamma", 0.99)),
            "clip_range": float(ppo_cfg.get("clip_range", 0.2)),
            "total_timesteps": int(ppo_cfg.get("total_timesteps", 100_000)),
            "reward_type": str(reward_cfg.get("reward_mode", "dsr")),
            "seed": int(train_cfg.get("seed", 42)),
            "n_envs": int(env_cfg.get("n_envs", 1)),
            "device": str(base.get("device", "auto")),
        },
        "ppo": {
            "learning_rate": float(ppo_cfg.get("learning_rate", 3e-4)),
            "batch_size": int(ppo_cfg.get("batch_size", 64)),
            "gamma": float(ppo_cfg.get("gamma", 0.99)),
            "gae_lambda": float(ppo_cfg.get("gae_lambda", 0.95)),
            "clip_range": float(ppo_cfg.get("clip_range", 0.2)),
            "ent_coef": float(ppo_cfg.get("ent_coef", 0.01)),
            "vf_coef": float(ppo_cfg.get("vf_coef", 0.5)),
            "n_steps": int(ppo_cfg.get("n_steps", 2048)),
            "n_epochs": int(ppo_cfg.get("n_epochs", 10)),
            "max_grad_norm": float(ppo_cfg.get("max_grad_norm", 0.5)),
        },
        "sac": {
            "learning_rate": float(sac_cfg.get("learning_rate", 3e-4)),
            "batch_size": int(sac_cfg.get("batch_size", 256)),
            "gamma": float(sac_cfg.get("gamma", 0.99)),
            "buffer_size": int(sac_cfg.get("buffer_size", 100_000)),
            "tau": float(sac_cfg.get("tau", 0.005)),
            "ent_coef": str(sac_cfg.get("ent_coef", "auto")),
        },
        "reward": {
            "type": str(reward_cfg.get("reward_mode", "dsr")),
            "available_types": [str(env_cfg.get("reward_mode", "dsr"))],
        },
        "risk": {
            "daily_loss_limit_usd": balance * ftmo["daily_loss_limit_pct"]
            if balance is not None and "daily_loss_limit_pct" in ftmo
            else None,
            "max_drawdown_usd": balance * ftmo["max_loss_limit_initial_pct"]
            if balance is not None and "max_loss_limit_initial_pct" in ftmo
            else None,
            "max_position_size": risk_cfg.get("max_lot"),
        },
        "architectures": [
            "tcn",
            "tcn_regime",
            "lite_tcn",
            "gru",
            "transformer",
            "mtf",
            "mtf_empty_stream_masked_v1",
            "mtf_reasoning",
            "mtf_shared_tcn_reasoning",
        ],
        "fine_tune_modes": ["scratch", "warm_start", "resume"],
        "lr_schedules": ["constant", "linear_decay", "cosine_warmup"],
        "variants": variants,
        "checkpoints": _list_checkpoints(root),
    }
