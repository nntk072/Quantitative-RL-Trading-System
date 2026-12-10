"""Resolve experiment variants into explicit training settings and arguments.

The resolver reads the experiment catalog, applies declared environment,
feature, strategy, algorithm, architecture, and risk settings, then records the
effective configuration used for a run. Launchers and the training CLI share
this resolution path so variant names have one meaning.
"""

from __future__ import annotations

import argparse
import functools
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from omegaconf.errors import OmegaConfBaseException

from artifacts.atomic import write_json_atomic
from artifacts.identity import file_sha256
from configuration.configuration_loader import load_config
from models.architecture_ids import ENCODER_ARCHITECTURE_IDS
from training.configuration.variant_registry import (
    ComponentRegistry,
    EffectiveVariant,
    RegistryError,
    build_effective_variant,
    legacy_facts,
    load_component_registry,
    overlay_overrides,
    select_components,
)
from training.configuration.variant_risk_policy import variant_ftmo_overrides

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Retained for the standalone tick-coverage audit only; training uses YAML values.
RANDOMIZED_FILL_LATENCY_MS = 30.0
EXPERIMENTS_PATH = PROJECT_ROOT / "config" / "experiments.yaml"
VARIANT_CATALOG_PATH = PROJECT_ROOT / "config" / "variant_catalog.yaml"
DEFAULT_BASE = "config/base/default.yaml"
FULL_PO3_BASE = "config/features/full_po3_mtf.yaml"

# DECISIONS Update 45 / decision 45: these existing full-PO3 variants keep the design identity they had before the
# base configuration was hashed into it. New variants on the full-PO3 base hash it; these names do not.
LEGACY_BASE_IDENTITY_VARIANTS: frozenset[str] = frozenset(
    {
        "ablation_distribution",
        "ablation_po3_ifvg",
        "entry_execution_market_control",
        "entry_execution_policy_market_limit",
        "knob_age_20",
        "knob_age_60",
        "knob_retest_true",
        "ladder_a0_flat_dist",
        "ladder_a0_flat_po3",
        "ladder_a1_sl",
        "ladder_a1_sl_dist",
        "ladder_a1_sl_po3",
        "ladder_a2_tp",
        "ladder_a2_tp_dist",
        "ladder_a2_tp_po3",
        "ladder_a3_multi_tp",
        "ladder_a3_multi_tp_dist",
        "ladder_a3_multi_tp_po3",
        "ladder_a4a_dollar_band_q5_off",
        "ladder_a4a_dollar_band_q5_on",
        "ladder_a4a_entry_fsm_hidden",
        "ladder_a4a_entry_fsm_hidden_dist",
        "ladder_a4a_entry_fsm_hidden_po3",
        "ladder_a4a_entry_fsm_hidden_qgrid025",
        "ladder_a4b_distribution",
        "ladder_a4b_entry_fsm",
        "ladder_a4b_entry_fsm_qgrid025",
        "ladder_a4b_po3_ifvg",
        "regime_d1_norm_tcn_control",
        "regime_d1_norm_tcn_regime",
        "rq_mtf_control_tcn",
        "rq_mtf_treatment_mtf",
        "rq_mtf_treatment_reasoning",
        "sustainable_growth_ppo_dsr",
        "sustainable_growth_ppo_log",
        "sustainable_growth_ppo_log_eod_dd10k",
        "sustainable_growth_ppo_log_q5",
        "sustainable_growth_sac_log",
    }
)

# The replacement-data experiment run builds content-hashed features in its fresh
# split cache tree. Historical named caches are not assigned to new runs.
PREBUILT_FEATURE_CACHES: dict[str, str] = {}

STRATEGIES = ("baseline", "po3_ifvg", "distribution")
ALGOS = ("ppo", "sac")
ARCHS = ENCODER_ARCHITECTURE_IDS
REWARD_MODES = (
    "dsr",
    "pnl",
    "rr",
    "equity_delta_r",
    "equity_log_growth",
    "equity_log_growth_drawdown",
    "survival",
)

LADDER_FLAGS: tuple[str, ...] = (
    "entry_state_machine",
    "entry_state_observation",
    "allow_agent_sl_mode",
    "allow_agent_tp_mode",
    "allow_multi_tp",
    "agent_direction_control",
    "direction_only_actions",
    "direction_only_stop_atr_mult",
    "strategy_actions",
    "trade_setup_actions",
    "candidate_geometry_actions",
    "agent_entry_execution",
    "arm_requires_retest",
    "candidate_max_age_bars",
    "peak_trailing_dd_limit",
    "risk_floor",
    "risk_mode",
    "risk_band_max_usd",
    "risk_band_hold_below_usd",
    "equity_log_growth_scale",
    "equity_log_growth_peak_dd_weight",
    "equity_log_growth_daily_dd_weight",
    "equity_log_growth_breach_penalty",
)

# Feature regime applied to every variant that uses strategy actions or a
# strategy (the full PO3 feature stack). Peak-drawdown behavior is a per-variant
# setting so matched research arms can share it without changing unrelated runs.
FULL_PO3_OVERRIDES: tuple[str, ...] = (
    "features.include_session_ohlc=true",
    "features.liquidity.enabled=true",
    "features.po3_state_mtf.enabled=true",
    "features.ifvg_mtf.enabled=true",
    "features.include_strategy_state=true",
    "env.open_manipulation_bars=0",
)

PD_CONTEXT_OVERRIDES: tuple[str, ...] = (
    "features.include_pd_context=true",
    "features.structure.enabled=true",
)


class VariantError(ValueError):
    """Raised when a variant cannot be resolved into a runnable configuration."""


def load_experiments(path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate the experiment catalog YAML.

    Args:
        path: Optional catalog path; defaults to the repository catalog.

    Returns:
        Parsed catalog mapping containing the variant list.

    Raises:
        VariantError: If the parsed file does not contain a variant list.
    """
    experiments_file = Path(path) if path is not None else EXPERIMENTS_PATH
    raw = yaml.safe_load(experiments_file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("variants"), list):
        raise VariantError("experiments.yaml must contain a 'variants' list")
    return raw


def _fmt(value: Any) -> str:
    """Process the requested value.

    Args:
        value: Value to process.

    Returns:
        Text returned by ``_fmt``.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _data_price_grid_overrides(variant: dict[str, Any]) -> list[str]:
    """Emit data-only overrides for a discretized market-data experiment.

    Args:
        variant: Key-value data used for the variant.

    Returns:
        Values returned by ``_data_price_grid_overrides``, in the declared order.
    """
    if "price_grid_increment" not in variant:
        return []
    increment = float(variant["price_grid_increment"])
    cache_dir = str(variant.get("price_grid_cache_dir", "")).strip()
    if not math.isfinite(increment) or increment <= 0.0 or not cache_dir:
        raise VariantError(
            "price-grid variants require a positive increment and an isolated cache directory"
        )
    return [
        "data.price_discretization.enabled=true",
        f"data.price_discretization.increment={increment:.12g}",
        "data.price_discretization.rounding=nearest_half_away_from_zero",
        f"data.cache_dir={cache_dir}",
    ]


def resolve_variant(
    name: str,
    *,
    experiments_path: Path | str | None = None,
    steps: int | None = None,
    seeds: list[int] | None = None,
    vae_path: str | None = None,
    config_overrides: list[str] | None = None,
) -> dict[str, Any]:
    """Resolve one variant into a fully explicit, validated configuration.

    Args:
        name: Name used to identify the requested file, artifact, or item.
        experiments_path: Path or filename identifying the experiments.
        steps: Number of environment or optimization steps to run.
        seeds: Items supplied for the seeds, in input order.
        vae_path: Path or filename identifying the vae.
        config_overrides: Items supplied for the config overrides, in input order.

    Returns:
        Mapping from ``str`` keys to ``Any`` values.
    """
    exp = load_experiments(experiments_path)
    defaults = dict(exp.get("defaults") or {})
    matches = [v for v in exp["variants"] if str(v.get("name")) == name]
    if len(matches) != 1:
        raise VariantError(f"variant {name!r} must be defined exactly once (found {len(matches)})")
    declared = {**defaults, **matches[0]}
    declared_overrides = declared.get("config_overrides", [])
    if not isinstance(declared_overrides, list) or any(
        not isinstance(item, str) for item in declared_overrides
    ):
        raise VariantError(f"{name}: config_overrides must be a list of key=value strings")
    run_overrides: list[str] = []
    for item in config_overrides or []:
        key, separator, value = item.partition("=")
        if not separator or not key.strip() or not value.strip():
            raise VariantError(
                f"invalid experiment run config override {item!r}; expected key=value"
            )
        run_overrides.append(f"{key.strip()}={value.strip()}")
    for item in [*declared_overrides, *run_overrides]:
        key, separator, value = item.partition("=")
        if not separator or not key.strip() or not value.strip():
            raise VariantError(f"{name}: invalid config override {item!r}; expected key=value")

    if "reward_mode" not in matches[0]:
        raise VariantError(f"{name}: reward_mode must be declared explicitly on the variant")
    reward_mode = str(matches[0]["reward_mode"])
    if reward_mode not in REWARD_MODES:
        raise VariantError(f"{name}: reward_mode {reward_mode!r} not in {REWARD_MODES}")

    strategy = str(declared.get("strategy", "baseline"))
    if strategy not in STRATEGIES:
        raise VariantError(f"{name}: strategy {strategy!r} not in {STRATEGIES}")

    algo = str(declared.get("algo", "ppo"))
    arch = str(declared.get("arch", "gru"))
    if algo not in ALGOS:
        raise VariantError(f"{name}: algo {algo!r} not in {ALGOS}")
    if arch not in ARCHS:
        raise VariantError(f"{name}: arch {arch!r} not in {ARCHS}")

    use_vae = bool(int(declared.get("use_vae", 0)))
    if use_vae and not vae_path:
        raise VariantError(
            f"{name}: use_vae=1 needs a trained VAE; set VAE_PATH to a .pth file "
            "(the old launcher silently ran this variant without a VAE)"
        )

    strategy_actions = bool(
        matches[0].get("strategy_actions", declared.get("strategy_actions", False))
    )
    trade_setup_actions = bool(declared.get("trade_setup_actions", False))
    candidate_geometry_actions = bool(declared.get("candidate_geometry_actions", False))
    agent_entry_execution = bool(declared.get("agent_entry_execution", False))

    def configured_flag(key: str, fallback: bool) -> bool:
        """Resolve a boolean config flag after declared variant overrides.

        Args:
            key: Fully qualified configuration key.
            fallback: Resolved base value used when no override is present.

        Returns:
            The final boolean value after validated override application.
        """
        value = fallback
        for item in [*declared_overrides, *run_overrides]:
            override_key, _, override_value = item.partition("=")
            if override_key.strip() != key:
                continue
            normalized = override_value.strip().lower()
            if normalized not in {"true", "false", "1", "0"}:
                raise VariantError(f"{name}: {key} must be true or false, got {normalized!r}")
            value = normalized in {"true", "1"}
        return value

    strategy_actions = configured_flag("env.strategy_actions", strategy_actions)
    trade_setup_actions = configured_flag("env.trade_setup_actions", trade_setup_actions)
    agent_entry_execution = configured_flag("env.agent_entry_execution", agent_entry_execution)
    if trade_setup_actions and not strategy_actions:
        raise VariantError(f"{name}: trade_setup_actions requires strategy_actions=true")
    if agent_entry_execution and not trade_setup_actions:
        raise VariantError(f"{name}: agent_entry_execution requires trade_setup_actions=true")
    if candidate_geometry_actions and not trade_setup_actions:
        raise VariantError(f"{name}: candidate_geometry_actions requires trade_setup_actions=true")
    if candidate_geometry_actions and not agent_entry_execution:
        raise VariantError(
            f"{name}: candidate_geometry_actions requires agent_entry_execution=true"
        )
    include_pd = bool(declared.get("include_pd_context", False))
    full_po3 = strategy != "baseline" or strategy_actions
    base_config = FULL_PO3_BASE if full_po3 else DEFAULT_BASE
    if not (PROJECT_ROOT / base_config).is_file():
        raise VariantError(f"{name}: base config missing: {base_config}")

    resolved_steps = int(steps if steps is not None else declared.get("steps", 100_000))
    resolved_seeds = list(seeds if seeds is not None else declared.get("seeds", [42]))
    if resolved_steps <= 0:
        raise VariantError(f"{name}: steps must be positive, got {resolved_steps}")
    if not resolved_seeds:
        raise VariantError(f"{name}: at least one seed is required")

    overrides: list[str] = []
    if full_po3:
        overrides.extend(FULL_PO3_OVERRIDES)
    if include_pd:
        overrides.extend(PD_CONTEXT_OVERRIDES)
    for key in LADDER_FLAGS:
        if key in matches[0]:
            overrides.append(f"env.{key}={_fmt(matches[0][key])}")
    overrides.extend(_data_price_grid_overrides(matches[0]))
    overrides.extend(variant_ftmo_overrides(name, required=experiments_path is None))
    for item in declared_overrides:
        key, separator, value = item.partition("=")
        if not separator or not key.strip() or not value.strip():
            raise VariantError(f"{name}: invalid config override {item!r}; expected key=value")
        overrides.append(f"{key.strip()}={value.strip()}")
    # strategy_actions implies full_po3, which already sets include_strategy_state.
    if strategy == "baseline":
        overrides.append("strategy.name=baseline")
    overrides.append(f"env.reward_mode={reward_mode}")
    overrides.append(f"ppo.total_timesteps={resolved_steps}")  # train_rl uses this for SAC too
    prebuilt_cache = PREBUILT_FEATURE_CACHES.get(name)
    if prebuilt_cache is not None:
        overrides.append(f"data.prebuilt_feature_cache={prebuilt_cache}")
    overrides.extend(run_overrides)

    # Trade-setup actions require the categorical setup distribution. A plain
    # diagonal Gaussian silently models categorical coordinates as continuous,
    # so fail during profile resolution instead of at policy construction (or,
    # worse, training with the wrong action contract).
    distribution_values = [
        item.partition("=")[2]
        for item in overrides
        if item.partition("=")[0].strip() == "ppo.policy_distribution"
    ]
    if trade_setup_actions:
        policy_distribution = (
            distribution_values[-1] if distribution_values else "trade_setup_hybrid_v1"
        )
        if policy_distribution not in {
            "trade_setup_hybrid_v1",
            "trade_setup_conditioned_v1",
            "trade_setup_candidate_geometry_v1",
        }:
            raise VariantError(
                f"{name}: trade_setup_actions requires ppo.policy_distribution to be "
                "a supported masked setup distribution"
            )
        if (
            candidate_geometry_actions
            and policy_distribution != "trade_setup_candidate_geometry_v1"
        ):
            raise VariantError(
                f"{name}: candidate_geometry_actions requires "
                "ppo.policy_distribution=trade_setup_candidate_geometry_v1"
            )
        if (
            not candidate_geometry_actions
            and policy_distribution == "trade_setup_candidate_geometry_v1"
        ):
            raise VariantError(
                f"{name}: trade_setup_candidate_geometry_v1 requires "
                "env.candidate_geometry_actions=true"
            )
        if not distribution_values:
            overrides.append("ppo.policy_distribution=trade_setup_hybrid_v1")

    return {
        "variant": name,
        "algo": algo,
        "arch": arch,
        "use_vae": use_vae,
        "vae_path": vae_path if use_vae else None,
        "strategy": strategy,
        "strategy_actions": strategy_actions,
        "trade_setup_actions": trade_setup_actions,
        "candidate_geometry_actions": candidate_geometry_actions,
        "agent_entry_execution": agent_entry_execution,
        "policy_distribution": (
            distribution_values[-1]
            if distribution_values
            else ("trade_setup_hybrid_v1" if trade_setup_actions else None)
        ),
        "reward_mode": reward_mode,
        "include_pd_context": include_pd,
        "feature_profile": "full_po3" if full_po3 else "default",
        "base_config": base_config,
        "steps": resolved_steps,
        "seeds": [int(s) for s in resolved_seeds],
        "overrides": overrides,
    }


@functools.lru_cache(maxsize=8)
def _load_registry_cached(path: str) -> ComponentRegistry:
    """Load and validate the component registry from a catalog path.

    Args:
        path: Catalog YAML path.

    Returns:
        The validated registry.

    Raises:
        VariantError: If the catalog cannot be read or the registry is invalid.
    """
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise VariantError(f"cannot read variant catalog {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise VariantError("variant catalog must be a mapping")
    try:
        return load_component_registry(raw, root=PROJECT_ROOT)
    except RegistryError as exc:
        raise VariantError(f"invalid component registry: {exc}") from exc


def load_variant_component_registry(path: Path | str | None = None) -> ComponentRegistry:
    """Load the component registry declared in the variant catalog.

    Args:
        path: Optional catalog path; defaults to ``config/variant_catalog.yaml``.

    Returns:
        The validated, cached component registry.
    """
    return _load_registry_cached(str(Path(path) if path is not None else VARIANT_CATALOG_PATH))


@functools.lru_cache(maxsize=256)
def _validate_overrides(base_config: str, overrides: tuple[str, ...]) -> tuple[str, str]:
    """Check override keys and values against the configuration schema.

    Args:
        base_config: Repository-relative base configuration.
        overrides: Ordered ``key=value`` overrides.

    Returns:
        The validated ``data.split`` train end and test start.

    Raises:
        VariantError: If a key does not exist or a value has the wrong type.
    """
    try:
        cfg = load_config(list(overrides), config_path=PROJECT_ROOT / base_config)
    except (ValueError, OSError, OmegaConfBaseException) as exc:
        raise VariantError(f"override set rejected by the configuration schema: {exc}") from exc
    return str(cfg.data.split.train_end), str(cfg.data.split.test_start)


def _check_declared_fields(
    name: str, declared: Mapping[str, Any], allowed: frozenset[str], where: str
) -> None:
    """Reject declared keys that the component registry does not know.

    Args:
        name: Variant name for error messages.
        declared: Mapping loaded from the experiment catalog.
        allowed: Keys the registry allows in this block.
        where: Block name for error messages.

    Raises:
        VariantError: If an unknown key is declared.
    """
    unknown = sorted(set(declared) - allowed)
    if unknown:
        raise VariantError(f"{name}: unknown {where} fields {unknown}")


def resolve_effective_variant(
    name: str,
    *,
    experiments_path: Path | str | None = None,
    steps: int | None = None,
    seeds: list[int] | None = None,
    vae_path: str | None = None,
    config_overrides: list[str] | None = None,
    registry: ComponentRegistry | None = None,
) -> EffectiveVariant:
    """Resolve a variant into its component selection and identities.

    The legacy resolution is used unchanged for the overrides. This function adds
    the registry checks: unknown row or defaults fields are rejected, every
    override key is validated against the configuration schema, each component
    dimension must select exactly one component, and the compatibility predicates
    must hold. The result carries the design, run and resume identities.

    Args:
        name: Variant name.
        experiments_path: Optional experiment catalog path.
        steps: Optional training budget override.
        seeds: Optional seed list override.
        vae_path: Optional VAE checkpoint path for variants that use one.
        config_overrides: Run-scoped ``key=value`` overrides, applied last.
        registry: Optional registry; defaults to the variant catalog registry.

    Returns:
        The immutable effective variant.

    Raises:
        VariantError: If the variant or its composition is invalid.
    """
    active = registry if registry is not None else load_variant_component_registry()
    legacy = resolve_variant(
        name,
        experiments_path=experiments_path,
        steps=steps,
        seeds=seeds,
        vae_path=vae_path,
        config_overrides=config_overrides,
    )
    exp = load_experiments(experiments_path)
    row = next(v for v in exp["variants"] if str(v.get("name")) == name)
    defaults = dict(exp.get("defaults") or {})
    _check_declared_fields(name, row, active.variant_fields, "variant")
    _check_declared_fields(name, defaults, active.defaults_fields, "defaults")
    for key in ("train_end", "test_start"):
        if key not in defaults:
            raise VariantError(f"{name}: experiment defaults must declare {key}")

    overrides_items = tuple(str(item) for item in legacy["overrides"])
    config_train_end, config_test_start = _validate_overrides(
        str(legacy["base_config"]), overrides_items
    )
    if (str(defaults["train_end"]), str(defaults["test_start"])) != (
        config_train_end,
        config_test_start,
    ):
        raise VariantError(
            f"{name}: experiment fold {defaults['train_end']}/{defaults['test_start']} does not "
            f"match data.split {config_train_end}/{config_test_start}"
        )
    overrides = overlay_overrides({}, overrides_items)
    try:
        selection = select_components(active, legacy_facts(legacy, overrides))
    except RegistryError as exc:
        raise VariantError(f"{name}: {exc}") from exc

    parameters: dict[str, dict[str, Any]] = {
        "fold": {"train_end": config_train_end, "test_start": config_test_start}
    }
    if str(legacy["base_config"]) == FULL_PO3_BASE and name not in LEGACY_BASE_IDENTITY_VARIANTS:
        # B1 (DECISIONS Update 45): the full-PO3 base configuration is content-hashed into design
        # identity for new variants. Legacy names keep their pre-B1 identity (decision 45); an edit to the
        # base does not change their design id, which is recorded as a known gap.
        parameters["base_config"] = {
            "path": FULL_PO3_BASE,
            "sha256": file_sha256(PROJECT_ROOT / FULL_PO3_BASE),
        }
    identity_complete = True
    if legacy["use_vae"]:
        checkpoint = Path(str(legacy["vae_path"]))
        digest = file_sha256(checkpoint) if checkpoint.is_file() else None
        identity_complete = digest is not None
        parameters["vae"] = {"checkpoint_sha256": digest}
    try:
        return build_effective_variant(
            active,
            name=name,
            selection=selection,
            budget=int(legacy["steps"]),
            seeds=[int(seed) for seed in legacy["seeds"]],
            overrides=overrides,
            parameters=parameters,
            identity_complete=identity_complete,
        )
    except RegistryError as exc:
        raise VariantError(f"{name}: {exc}") from exc


def train_args(resolved: dict[str, Any], seed: int) -> list[str]:
    """Arguments for ``python -m training.runner.training`` for one seed.

    ``--out`` is added by the launcher. Overrides come last because train_rl
    applies positional ``key=value`` overrides after every config merge.

    Args:
        resolved: Key-value data used for the resolved.
        seed: Random seed used to make sampling reproducible.

    Returns:
        Values returned by ``train_args``, in the declared order.
    """
    args = [
        "--config",
        resolved["base_config"],
        "--strategy",
        resolved["strategy"],
        "--algo",
        resolved["algo"],
        "--arch",
        resolved["arch"],
        "--seed",
        str(seed),
    ]
    if resolved["use_vae"]:
        args += ["--use-vae", "--vae-path", str(resolved["vae_path"])]
    # Execution policy comes from the selected YAML configuration. In
    # particular, do not silently replace its configured default with latency.
    return args + list(resolved["overrides"])


def consistency_table(names: list[str], **kwargs: Any) -> list[dict[str, Any]]:
    """Per-variant summary of the settings that drive cross-variant comparisons.

    Args:
        names: Items supplied for the names, in input order.
        **kwargs: Kwargs used by the operation described above.

    Returns:
        Mapping from ``str`` keys to ``Any]`` values.
    """
    rows = []
    for name in names:
        kw = dict(kwargs)
        if kw.get("vae_path") is None:
            kw["vae_path"] = "UNSET"  # table is a dry view; VAE presence is not checked here
        r = resolve_variant(name, **kw)
        rows.append(
            {
                k: r[k]
                for k in (
                    "variant",
                    "strategy",
                    "strategy_actions",
                    "trade_setup_actions",
                    "candidate_geometry_actions",
                    "agent_entry_execution",
                    "policy_distribution",
                    "reward_mode",
                    "include_pd_context",
                    "feature_profile",
                    "algo",
                    "arch",
                    "use_vae",
                    "steps",
                )
            }
        )
    return rows


def _main(argv: list[str] | None = None) -> int:
    """Process the requested value.

    Args:
        argv: Items supplied for the argv, in input order.

    Returns:
        Numeric result returned by ``_main``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("meta", "args", "manifest", "table"):
        p = sub.add_parser(cmd)
        if cmd != "table":
            p.add_argument("variant")
            p.add_argument(
                "--config-override",
                action="append",
                default=[],
                help="experiment-run-scoped config override in key=value form; repeat as needed",
            )
        p.add_argument("--steps", type=int, default=None)
        p.add_argument("--seeds", default=None, help="comma or space separated")
        p.add_argument("--vae-path", default=None)
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--out", type=Path, default=None)
    ns = parser.parse_args(argv)

    seeds = None
    if ns.seeds:
        seeds = [int(s) for s in ns.seeds.replace(",", " ").split()]
    kwargs = {
        "steps": ns.steps,
        "seeds": seeds,
        "vae_path": ns.vae_path,
        "config_overrides": getattr(ns, "config_override", []),
    }

    if ns.cmd == "table":
        names = [str(v["name"]) for v in load_experiments()["variants"]]
        rows = consistency_table(names, steps=ns.steps, vae_path=ns.vae_path)
        keys = list(rows[0].keys())
        print(" | ".join(keys))
        print("|".join("---" for _ in keys))
        for row in rows:
            print(" | ".join(str(row[k]) for k in keys))
        return 0

    resolved = resolve_variant(ns.variant, **kwargs)
    if ns.cmd == "meta":
        print(f"ALGO={resolved['algo']}")
        print(f"ARCH={resolved['arch']}")
        print(f"USE_VAE={int(resolved['use_vae'])}")
        print(f"STEPS={resolved['steps']}")
        print(f"SEEDS={' '.join(str(s) for s in resolved['seeds'])}")
        print(f"STRATEGY={resolved['strategy']}")
        print(f"FEATURE_PROFILE={resolved['feature_profile']}")
        print(f"REWARD_MODE={resolved['reward_mode']}")
        return 0
    if ns.cmd == "args":
        if ns.seed is None:
            raise SystemExit("args requires --seed")
        for item in train_args(resolved, ns.seed):
            print(item)
        return 0
    if ns.cmd == "manifest":
        if ns.seed is None or ns.out is None:
            raise SystemExit("manifest requires --seed and --out")
        manifest = dict(resolved, seed=ns.seed, train_args=train_args(resolved, ns.seed))
        write_json_atomic(ns.out, manifest, default=None)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(_main())
