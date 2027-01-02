# mypy: ignore-errors
"""Compare MVP vs full seed50 policy open rates and action intensity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from stable_baselines3 import PPO

from configuration import load_config
from configuration.paths import repository_root
from market_data.loading import run_pipeline
from market_data.splits.definitions import get_split_config, get_train_start_config
from simulation.environment.env import TradingEnv
from simulation.environment.trading_environment_factory import configured_min_sl_points
from training.configuration.strategy_overlays import merge_strategy_config
from training.runner.feature_preparation import build_split_scoped_features
from training.setup.environments import (
    guardrail_kwargs,
    max_loss_per_trade,
    strategy_from_cfg,
    strategy_risk_ranges,
)

MVP = Path("outputs/20260920_205105_rl_train_seed50")
FULL = Path("outputs/20260920_210733_rl_train_seed50")


def make_env(cfg, bars, feat):
    """Build a probe environment for one configuration, bar set, and feature set.

    Args:
        cfg: Resolved configuration supplying the strategy and risk ranges.
        bars: M1 bars for the environment.
        feat: Feature frame aligned with ``bars``.

    Returns:
        ``TradingEnv`` built with the strategy and risk ranges from ``cfg``.
    """
    strategy, strategy_reward, strategy_weight = strategy_from_cfg(cfg)
    risk_frac_range, rr_ratio_range = strategy_risk_ranges(cfg)
    return TradingEnv(
        bars=bars,
        features=feat,
        obs_window=cfg.env.obs_window,
        initial_balance=cfg.account.initial_balance,
        guardrail_kwargs=guardrail_kwargs(cfg),
        risk_frac_range=risk_frac_range,
        rr_ratio_range=rr_ratio_range,
        swing_buffer_pts=cfg.risk.swing_buffer_pts,
        contract_size=cfg.account.contract_size,
        max_loss_per_trade_usd=max_loss_per_trade(cfg),
        dsr_eta=cfg.env.reward_dsr_eta,
        episodic=False,
        continuous_actions=False,
        strategy=strategy,
        strategy_actions=bool(cfg.env.get("strategy_actions", False)),
        strategy_reward=strategy_reward,
        strategy_weight=strategy_weight,
        sl_buffer_pts=float(cfg.env.get("sl_buffer_pts", 0.0)),
        block_overnight=bool(cfg.env.get("block_overnight", True)),
        eod_risk=dict(cfg.env.get("eod_risk", {})),
        min_sl_atr_mult=float(cfg.risk.get("min_sl_atr_mult", 0.5)),
        min_sl_points=configured_min_sl_points(cfg),
        max_entries_per_session=int(cfg.env.get("max_entries_per_session", 0)),
        entry_cooldown_bars=int(cfg.env.get("entry_cooldown_bars", 0)),
        reward_mode=str(cfg.env.get("reward_mode", "dsr")),
        max_episode_steps=None,
    )


def probe(run: Path, bars, feat, n_steps=2000):
    """Step the probe environment and print its open-position diagnostics.

    The function prints the results and returns nothing.

    Args:
        run: Run directory holding ``config.yaml`` and the ``model/ppo_final`` checkpoint.
        bars: M1 bars for the probe environment.
        feat: Feature frame aligned with ``bars``.
        n_steps: Maximum number of environment steps to take.
    """
    cfg = OmegaConf.load(run / "config.yaml")
    model = PPO.load(str(run / "model" / "ppo_final"), device="cuda")
    env = make_env(cfg, bars, feat)
    obs, _ = env.reset()
    intensities = []
    actions_u0 = []
    for _i in range(n_steps):
        action, _ = model.predict(obs, deterministic=True)
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        u = 0.5 * (np.clip(a, -1, 1) + 1)
        intensities.append(float(u[0]) if u.size else 0.0)
        actions_u0.append(float(a[0]) if a.size else 0.0)
        obs, r, done, trunc, info = env.step(action)
        if done or trunc:
            break
    diag = dict(env._entry_diag)
    opens = sum(1 for t in env.trade_log if t.get("type") == "open")
    print(f"=== {run.name} ===")
    print("action_space", model.action_space)
    print(
        "raw_a0 mean/std/min/max",
        float(np.mean(actions_u0)),
        float(np.std(actions_u0)),
        float(np.min(actions_u0)),
        float(np.max(actions_u0)),
    )
    print(
        "intensity mean/std/min/max",
        float(np.mean(intensities)),
        float(np.std(intensities)),
        float(np.min(intensities)),
        float(np.max(intensities)),
    )
    print("frac intensity>=0.25", float(np.mean(np.asarray(intensities) >= 0.25)))
    print("entry_diag", diag)
    print("opens_in_probe", opens, "steps", n_steps)
    print()


def main():
    """Run the seed-50 open-position probe and print the result."""
    cfg = load_config(
        config_path=repository_root(__file__) / "config/features/full_po3_mtf.yaml",
        overrides=[
            "features.include_session_ohlc=true",
            "features.context.liquidity.enabled=true",
            "features.po3.state_mtf.enabled=true",
            "features.ifvg_mtf.enabled=true",
        ],
    )
    cfg = merge_strategy_config(cfg, "po3_ifvg")
    frames = run_pipeline(cfg, force=False)
    primary_sym = cfg.data.primary
    primary_m1 = frames[primary_sym]["M1"]
    sec = cfg.data.get("secondary")
    secondary_m1 = frames[sec]["M1"] if sec else None
    train_end, _ = get_split_config(cfg)
    train_start = get_train_start_config(cfg)
    features = build_split_scoped_features(
        primary_m1,
        cfg=cfg,
        train_end=train_end,
        train_start=train_start,
        secondary=secondary_m1,
        cache_dir=Path(cfg.data.cache_dir),
        symbol=str(primary_sym),
    )
    bars = primary_m1.iloc[:5000]
    feat = features.reindex(bars.index).fillna(0)
    probe(MVP, bars, feat)
    probe(FULL, bars, feat)


if __name__ == "__main__":
    main()
