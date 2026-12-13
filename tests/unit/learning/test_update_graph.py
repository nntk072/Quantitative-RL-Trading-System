"""The captured PPO update must fall back to SB3 wherever it cannot apply, including on CPU."""

from __future__ import annotations

from typing import Any

from omegaconf import OmegaConf

from learning.rl.agent import build_agent
from learning.rl.update_graph import _graph_supported, install_graphed_update
from simulation.environment.env import TradingEnv
from tests.unit.models.test_sac_agent import make_env


def _cfg(target_kl: float | None = None) -> Any:
    return OmegaConf.create(
        {
            "env": {"obs_window": 10},
            "ppo": {
                "n_steps": 64,
                "batch_size": 32,
                "n_epochs": 1,
                "learning_rate": 3e-4,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "clip_range": 0.2,
                "ent_coef": 0.01,
                "ent_coef_continuous": 0.001,
                "target_kl": target_kl,
                "log_std_init": 0.0,
                "log_std_min": -2.0,
                "log_std_max": 0.0,
            },
        }
    )


def _model(target_kl: float | None = None) -> Any:
    return build_agent(_trading_env(), _cfg(target_kl), arch="tcn", algo="ppo")


def _trading_env() -> TradingEnv:
    source = make_env(continuous=True)
    return TradingEnv(
        source.bars,
        source.features,
        strategy_actions=True,
        agent_direction_control=True,
        allow_agent_sl_mode=False,
        obs_window=10,
        episodic=True,
    )


def test_build_agent_forwards_optional_target_kl_to_ppo() -> None:
    assert _model().target_kl is None
    assert _model(0.02).target_kl == 0.02


def test_build_agent_scales_rollout_horizon_for_factory_environments() -> None:
    env = _trading_env()
    cfg = _cfg()
    cfg.env.n_envs = 2
    cfg.env.vector_backend = "serial"
    cfg.ppo.n_steps = 128
    cfg.ppo.target_kl = 0.02
    model = build_agent(
        env,
        cfg,
        arch="tcn",
        algo="ppo",
        device="cpu",
        env_fn=_trading_env,
        seed=7,
    )

    try:
        assert model.n_envs == 2
        assert model.n_steps == 64
        assert model.n_steps * model.n_envs == 128
        assert model.target_kl == 0.02
    finally:
        model.get_env().close()


def test_factory_rollout_uses_target_kl_and_continues_the_transition_budget() -> None:
    env = _trading_env()
    cfg = _cfg(1e-10)
    cfg.env.n_envs = 2
    cfg.env.vector_backend = "serial"
    cfg.ppo.n_steps = 128
    cfg.ppo.n_epochs = 6
    cfg.ppo.learning_rate = 0.01
    model = build_agent(
        env,
        cfg,
        arch="tcn",
        algo="ppo",
        device="cpu",
        env_fn=_trading_env,
        seed=11,
    )

    try:
        rollout_steps = model.n_steps * model.n_envs
        model.learn(total_timesteps=rollout_steps)
        first_updates = model._n_updates

        assert model.num_timesteps == rollout_steps
        assert first_updates < cfg.ppo.n_epochs

        model.learn(total_timesteps=rollout_steps, reset_num_timesteps=False)

        assert model.num_timesteps == rollout_steps * 2
        assert model._n_updates > first_updates
    finally:
        model.get_env().close()


def test_graph_update_is_refused_off_cuda() -> None:
    model = _model()
    assert _graph_supported(model) is False


def test_installed_update_falls_back_to_sb3_and_still_learns() -> None:
    model = _model()
    install_graphed_update(model)
    model.learn(total_timesteps=model.n_steps * model.n_envs)
    assert model._n_updates >= 1
