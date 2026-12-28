"""RL agent wiring: builds SB3 PPO or SAC with sequence encoders.

Usage
-----
Construct policies inside the canonical training workflow. ``build_agent`` checks the survival
objective config, the encoder and action-schema contracts, and the hybrid-policy requirements
before building the learner.

    from learning.rl.agent import build_agent
    model = build_agent(env, cfg)                    # default PPO with TCN
    model = build_agent(env, cfg, arch="transformer")
    model = build_agent(env, cfg, arch="gru", algo="sac")  # SAC agent
"""

from __future__ import annotations

import multiprocessing
import sys
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import torch
from gymnasium import spaces
from omegaconf import DictConfig, OmegaConf

from compute.environment.precision import (
    configure_accelerator_for_training,
    get_autocast_dtype,
)
from decisioning.actions import ActionSchema
from decisioning.trade_setup import TradeSetupActionSchema
from learning.rl.agent_contracts import (
    bind_discrete_action_schema as bind_discrete_action_schema,  # noqa: F401 - re-exported checkpoint contract
)
from learning.rl.agent_contracts import (
    persist_action_schema as persist_action_schema,
)
from learning.rl.agent_contracts import (
    validate_model_action_schema as validate_model_action_schema,  # noqa: F401 - re-exported checkpoint contract
)
from learning.rl.agent_contracts import (
    validate_model_candidate_geometry_observation_schema as validate_model_candidate_geometry_observation_schema,  # noqa: F401 - re-export
)
from learning.rl.agent_contracts import (
    validate_model_discrete_action_schema as validate_model_discrete_action_schema,  # noqa: F401 - re-exported checkpoint contract
)
from learning.rl.agent_contracts import (
    validate_model_observation_schema as validate_model_observation_schema,  # noqa: F401 - re-exported checkpoint contract
)
from learning.rl.agent_contracts import (
    validate_model_trade_setup_observation_schema as validate_model_trade_setup_observation_schema,  # noqa: F401 - re-export
)
from learning.rl.ppo import ClampedStdMultiInputPolicy
from models.factory import encoder_for
from models.runtime.precision import enable_extractor_autocast

try:
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    class _FastSerialVecEnv(DummyVecEnv):
        """Serial ``DummyVecEnv`` that tags each step's info dicts for the environment wrappers."""

        def step_wait(self) -> Any:
            """Step every serial environment, auto-resetting any that finished.

            Each info dict gets ``TimeLimit.truncated`` (truncated and not terminated). A finished
            environment's last observation is stored as ``terminal_observation`` before its reset.

            Returns:
                ``(observations, rewards, dones, infos)``, where ``infos`` is a new list that holds
                the step's info dicts.
            """
            for env_idx in range(self.num_envs):
                obs, self.buf_rews[env_idx], terminated, truncated, self.buf_infos[env_idx] = (
                    self.envs[env_idx].step(self.actions[env_idx])
                )
                self.buf_dones[env_idx] = terminated or truncated
                self.buf_infos[env_idx]["TimeLimit.truncated"] = truncated and not terminated
                if self.buf_dones[env_idx]:
                    self.buf_infos[env_idx]["terminal_observation"] = obs
                    obs, self.reset_infos[env_idx] = self.envs[env_idx].reset()
                self._save_obs(env_idx, obs)
            return (
                self._obs_from_buf(),
                np.copy(self.buf_rews),
                np.copy(self.buf_dones),
                list(self.buf_infos),
            )

    _SB3_DUMMY_VEC_ENV = DummyVecEnv
    _SB3_AVAILABLE = True
except ImportError:
    _SB3_AVAILABLE = False


def build_vector_env(
    env: Any,
    cfg: DictConfig,
    env_fn: Callable[[], Any] | None,
) -> Any:
    """Build the VecEnv described by config for fresh or resumed PPO runs.

    Keeping this wiring shared matters when loading checkpoints: SB3 otherwise
    wraps the supplied raw environment in a single-env ``DummyVecEnv``, even
    when the resolved config requests many parallel environments.

    The backend comes from ``env.vector_backend``: ``serial``, ``subproc``, or
    ``sharded_bundle``. With ``n_envs <= 1`` or no ``env_fn``, a serial env wraps ``env`` directly.
    Parallel workers run with one thread each (BLAS and torch), and the ``forkserver`` start method
    is used for bundle data.

    Args:
        env: Environment used directly when the vector env is serial with one environment or
            ``env_fn`` is None.
        cfg: Run configuration. Reads ``env.n_envs``, ``env.vector_backend``, ``env.data_source``,
            and ``env.vector_shards``.
        env_fn: Zero-argument factory used to build the parallel environments. Ignored when the
            vector env is serial with one environment.

    Returns:
        SB3 ``VecEnv`` holding the configured number of environments.

    Raises:
        ImportError: If stable-baselines3 is not installed.
        ValueError: If ``env.vector_backend`` is unknown, ``sharded_bundle`` is requested without
            ``env.data_source='bundle'``, or ``env.vector_shards`` is outside ``[1, n_envs]``.
    """
    if not _SB3_AVAILABLE:
        raise ImportError("stable-baselines3 is required: pip install stable-baselines3")

    n_envs = int(getattr(cfg.get("env", {}), "n_envs", 1))
    vector_backend = str(getattr(cfg.get("env", {}), "vector_backend", "subproc"))
    if vector_backend not in {"subproc", "serial", "sharded_bundle"}:
        raise ValueError(
            "env.vector_backend must be 'subproc', 'serial', or 'sharded_bundle', "
            f"got {vector_backend!r}"
        )
    serial_cls = _FastSerialVecEnv if DummyVecEnv is _SB3_DUMMY_VEC_ENV else DummyVecEnv
    if n_envs <= 1 or env_fn is None:
        return serial_cls([lambda: env])

    bundle_workers = str(cfg.env.get("data_source", "frames")) == "bundle"
    use_forkserver = bundle_workers and "forkserver" in multiprocessing.get_all_start_methods()
    if use_forkserver:
        multiprocessing.set_forkserver_preload(
            [
                "stable_baselines3.common.vec_env.subproc_vec_env",
                "simulation.environment.worker",
                "simulation.environment.env",
            ]
        )

    def _thread_capped_env_fn() -> Any:
        """Cap BLAS and torch threads at one, then build the environment.

        Runs inside each worker process, so parallel workers do not oversubscribe the CPU.

        Returns:
            The environment returned by ``env_fn``.
        """
        import os as _os

        for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            _os.environ[_var] = "1"
        _torch = sys.modules.get("torch")
        if _torch is not None:
            _torch.set_num_threads(1)
        return env_fn()

    if vector_backend == "serial":
        return serial_cls([_thread_capped_env_fn] * n_envs)

    start_method = "forkserver" if use_forkserver else None
    if vector_backend == "sharded_bundle":
        if not bundle_workers:
            raise ValueError("vector_backend='sharded_bundle' requires env.data_source='bundle'")
        from learning.rl.environment_adapter import ShardedBundleVecEnv

        configured_shards = int(getattr(cfg.env, "vector_shards", 0))
        n_shards = min(8, n_envs) if configured_shards == 0 else configured_shards
        if n_shards < 1 or n_shards > n_envs:
            raise ValueError(
                f"env.vector_shards must be between 1 and env.n_envs ({n_envs}), got {n_shards}"
            )
        return ShardedBundleVecEnv(
            [_thread_capped_env_fn] * n_envs,
            n_shards=n_shards,
            start_method=start_method,
        )
    return SubprocVecEnv([_thread_capped_env_fn] * n_envs, start_method=start_method)


class LegacyFourToFiveActionAdapter:
    """Append the explicit structural-exit coordinate for a legacy 4D policy."""

    def __init__(self, model: Any) -> None:
        """Wrap a legacy model whose actions have four values.

        Args:
            model: Loaded SB3 model with a four-value action space.
        """
        self.model = model

    def __getattr__(self, name: str) -> Any:
        """Delegate every attribute that the adapter does not define to the wrapped model.

        Args:
            name: Attribute name.

        Returns:
            The wrapped model's attribute of that name.
        """
        return getattr(self.model, name)

    def predict(self, observation: Any, *, deterministic: bool = True) -> tuple[Any, Any]:
        """Predict with the wrapped model, then append a constant structural-exit value of -1.0.

        Args:
            observation: Batch or single observation passed to the wrapped model.
            deterministic: Whether the wrapped policy selects its modal action.

        Returns:
            ``(actions, state)``. ``actions`` has five values in its last axis. ``state`` is the
            wrapped model's state.

        Raises:
            ValueError: If the wrapped policy does not return four values in its last axis.
        """
        action, state = self.model.predict(observation, deterministic=deterministic)
        values = np.asarray(action)
        if values.shape[-1:] != (4,):
            raise ValueError(f"legacy 4D policy returned unexpected action shape {values.shape}")
        structural_exit = np.full((*values.shape[:-1], 1), -1.0, dtype=values.dtype)
        return np.concatenate((values, structural_exit), axis=-1), state


def validate_model_architecture(model: Any, expected_arch: str, *, use_vae: bool = False) -> None:
    """Fail closed when a checkpoint's encoder differs from the requested architecture.

    For architectures in the TCN, MTF, and reasoning families the encoder must be exactly the
    expected class. For every other architecture an ``isinstance`` check is used. The regime
    architecture also requires the stored regime observation schema to match the current one.

    Args:
        model: Loaded SB3 model whose ``policy.features_extractor`` is checked.
        expected_arch: Architecture name requested for the run.
        use_vae: When True the check is skipped, because the VAE path has no encoder lineage.

    Raises:
        ValueError: If the model has no feature extractor, the extractor does not match the
            architecture, or the regime observation schema differs from the current one.
    """
    if use_vae:
        return
    expected = encoder_for(expected_arch)
    extractor = getattr(getattr(model, "policy", None), "features_extractor", None)
    if extractor is None:
        raise ValueError(
            "checkpoint does not expose a feature extractor for architecture validation"
        )
    architecture_matches = (
        type(extractor) is expected
        if expected_arch
        in {
            "tcn",
            "tcn_regime",
            "mtf",
            "mtf_empty_stream_masked_v1",
            "mtf_reasoning",
            "mtf_shared_tcn_reasoning",
            "mtf_m1_tcn_htf_lite_reasoning",
            "mtf_m1_tcn_htf_snapshot_reasoning",
        }
        else isinstance(extractor, expected)
    )
    if not architecture_matches:
        raise ValueError(
            f"checkpoint encoder {type(extractor).__name__} does not match requested "
            f"architecture {expected_arch!r} ({expected.__name__})"
        )
    if expected_arch == "tcn_regime":
        from decisioning.regime_observations import regime_observation_schema

        expected_regime_schema = regime_observation_schema()
        actual_regime_schema = getattr(model, "_regime_observation_schema", None)
        if actual_regime_schema != expected_regime_schema:
            raise ValueError(
                "checkpoint regime observation schema differs from the current D1 feature "
                "order or semantics"
            )


def build_agent(
    env: Any,
    cfg: DictConfig,
    arch: str = "tcn",
    algo: str = "ppo",
    use_vae: bool = False,
    vae: Any | None = None,
    device: str | torch.device | None = None,
    env_fn: Callable[[], Any] | None = None,
    seed: int | None = None,
) -> Any:
    """Build an SB3 PPO or SAC agent wired to the sequence encoder.

    The encoder is chosen by ``encoder_for(arch)``. When ``use_vae`` is set and the observation
    space has ``vae_z``, the VAE feature extractor is used instead. Trade-setup and candidate-geometry
    actions require their matching PPO distribution. ``ppo.overlap_collect`` builds a second agent
    from the same config as a collection-only snapshot.

    Args:
        env: A :class:`simulation.environment.env.TradingEnv` instance.
        cfg: Full OmegaConf config.
        arch: Encoder name accepted by ``encoder_for``, for example ``"tcn"`` (default),
            ``"transformer"``, ``"gru"``, ``"lite_tcn"``, ``"tcn_regime"``, or an ``mtf`` variant.
            The ``mtf`` variants require an environment built with ``mtf=True``.
        algo: ``"ppo"`` (default) or ``"sac"``. Trade-setup actions require ``"ppo"``.
        use_vae: If True and the observation space has ``vae_z``, use the VAE feature extractor.
        vae: A trained :class:`models.auxiliary.vae.VAE` instance. Required when ``use_vae`` is
            ``True``.
        device: Torch device to place the policy on (e.g. ``"cpu"``, ``"cuda"``). None lets SB3
            auto-detect. On CUDA, PPO's optimizer is fused and capturable.
        env_fn: Factory ``() -> TradingEnv`` used to build parallel environments when
            ``cfg.env.n_envs > 1``. When it is omitted, or ``n_envs`` is 1, a single serial
            environment is used. With a factory, PPO's ``n_steps`` is divided by ``n_envs``.
        seed: Random seed used to initialize the agent and policy.

    Returns:
        ``stable_baselines3.PPO`` or ``stable_baselines3.SAC``, ready for ``.learn()``.

    Raises:
        ImportError: If stable-baselines3 is not installed.
        ValueError: If ``use_vae`` is ``True`` but ``vae`` is None; the regime architecture and its
            observation branch do not match; the configured PPO distribution, actor head, or action
            schema contradicts the environment's action mode; a Box-only option is used with a
            Discrete action space; or the survival objective config is invalid.
    """
    if not _SB3_AVAILABLE:
        raise ImportError("stable-baselines3 is required: pip install stable-baselines3")

    _validate_survival_objective_config(cfg, algo)

    from learning.rl.vae_extractor import VAEFeatureExtractor

    if use_vae and vae is None:
        raise ValueError("use_vae=True requires a constructed VAE instance passed via vae=")
    regime_enabled = "regime" in getattr(env.observation_space, "spaces", {})
    if (arch == "tcn_regime") != regime_enabled:
        raise ValueError(
            "tcn_regime requires the versioned regime observation branch, and other "
            "architectures must not receive it"
        )

    n_features: int = env.observation_space["seq"].shape[1]
    account_dim: int = int(env.observation_space["account"].shape[0])
    agent_cfg = cfg.get("agent", {})
    trade_setup_enabled = bool(getattr(env, "trade_setup_actions", False))
    candidate_geometry_enabled = bool(getattr(env, "candidate_geometry_actions", False))
    ppo_cfg = cfg.get("ppo", {})
    configured_distribution = str(ppo_cfg.get("policy_distribution", "clamped_diagonal_gaussian"))
    setup_distributions = {
        "trade_setup_hybrid_v1",
        "trade_setup_conditioned_v1",
        "trade_setup_candidate_geometry_v1",
    }
    if trade_setup_enabled and algo != "ppo":
        raise ValueError(
            "trade setup actions currently require PPO's masked categorical distribution"
        )
    if trade_setup_enabled and configured_distribution not in setup_distributions:
        raise ValueError("trade setup actions require a masked trade-setup PPO distribution")
    if configured_distribution in setup_distributions and not trade_setup_enabled:
        raise ValueError(f"{configured_distribution} requires trade setup actions to be enabled")
    if (
        candidate_geometry_enabled
        and configured_distribution != "trade_setup_candidate_geometry_v1"
    ):
        raise ValueError(
            "env.candidate_geometry_actions requires "
            "ppo.policy_distribution=trade_setup_candidate_geometry_v1"
        )
    if (
        configured_distribution == "trade_setup_candidate_geometry_v1"
        and not candidate_geometry_enabled
    ):
        raise ValueError(
            "trade_setup_candidate_geometry_v1 requires env.candidate_geometry_actions=true"
        )

    extractor_cls: Any
    if use_vae and "vae_z" in env.observation_space.spaces:
        extractor_cls = VAEFeatureExtractor
        latent_dim = env.observation_space["vae_z"].shape[0]
        extractor_kwargs: dict[str, Any] = {
            "vae": vae,
            "freeze": True,
            "account_dim": account_dim,
        }
    else:
        mtf_architectures = {
            "mtf",
            "mtf_empty_stream_masked_v1",
            "mtf_reasoning",
            "mtf_shared_tcn_reasoning",
            "mtf_m1_tcn_htf_lite_reasoning",
            "mtf_m1_tcn_htf_snapshot_reasoning",
        }
        if arch in mtf_architectures and "seq_m5" not in env.observation_space.spaces:
            raise ValueError(f"arch {arch!r} requires an environment built with mtf=True")
        extractor_cls = encoder_for(arch)

        latent_dim = 128
        if arch in {"mtf", "mtf_empty_stream_masked_v1"}:
            extractor_kwargs = dict(latent_dim=latent_dim, account_dim=account_dim)
        elif arch == "mtf_reasoning":
            reasoning_cfg = agent_cfg.get("mtf_reasoning", {})
            latent_dim = int(reasoning_cfg.get("latent_dim", 128))
            extractor_kwargs = dict(
                latent_dim=latent_dim,
                account_dim=account_dim,
                attention_heads=int(reasoning_cfg.get("attention_heads", 4)),
                feedforward_dim=int(reasoning_cfg.get("feedforward_dim", 256)),
                dropout=float(reasoning_cfg.get("dropout", 0.1)),
            )
        elif arch in {
            "mtf_shared_tcn_reasoning",
            "mtf_m1_tcn_htf_lite_reasoning",
            "mtf_m1_tcn_htf_snapshot_reasoning",
        }:
            reasoning_cfg = agent_cfg.get(arch, {})
            latent_dim = int(reasoning_cfg.get("latent_dim", 128))
            extractor_kwargs = dict(
                latent_dim=latent_dim,
                channels=tuple(
                    int(value) for value in reasoning_cfg.get("channels", [128, 128, 256, 256])
                ),
                kernel_size=int(reasoning_cfg.get("kernel_size", 3)),
                dropout=float(reasoning_cfg.get("dropout", 0.1)),
                account_dim=account_dim,
                attention_heads=int(reasoning_cfg.get("attention_heads", 4)),
                feedforward_dim=int(reasoning_cfg.get("feedforward_dim", 256)),
                adapter_dim=int(
                    reasoning_cfg.get(
                        "adapter_dim",
                        64 if arch == "mtf_shared_tcn_reasoning" else 32,
                    )
                ),
            )
        elif arch == "lite_tcn":
            lite_cfg = agent_cfg.get("lite_tcn", {})
            latent_dim = int(lite_cfg.get("latent_dim", 128))
            extractor_kwargs = dict(
                seq_len=cfg.env.obs_window,
                n_features=n_features,
                latent_dim=latent_dim,
                channels=int(lite_cfg.get("channels", 96)),
                dilations=tuple(int(value) for value in lite_cfg.get("dilations", [1, 4, 10])),
                kernel_size=int(lite_cfg.get("kernel_size", 3)),
                dropout=float(lite_cfg.get("dropout", 0.1)),
                account_dim=account_dim,
            )
        else:
            extractor_kwargs = dict(
                seq_len=cfg.env.obs_window,
                n_features=n_features,
                latent_dim=latent_dim,
                account_dim=account_dim,
            )

    # SAC names its critic head ``qf``; PPO names its value head ``vf``.
    head_cfg = agent_cfg.get("head_arch", {})
    head_arch = [int(value) for value in head_cfg.get(arch, [256, 128])]
    if algo == "sac":
        net_arch: dict[str, Any] = dict(pi=head_arch, qf=head_arch)
    else:
        net_arch = dict(pi=head_arch, vf=head_arch)

    policy_kwargs: dict[str, Any] = dict(
        features_extractor_class=extractor_cls,
        features_extractor_kwargs=extractor_kwargs,
        net_arch=net_arch,
    )
    actor_arch = str(cfg.ppo.get("actor_arch", "shared")) if algo == "ppo" else "shared"
    if actor_arch == "semantic_heads":
        if not isinstance(env.action_space, spaces.Box):
            raise ValueError("semantic actor heads require a continuous Box action space")
        schema = getattr(env, "action_schema", None)
        if not isinstance(schema, ActionSchema):
            raise ValueError("semantic actor heads require a declared strategy ActionSchema")
        policy_kwargs["semantic_action_coordinates"] = schema.names
        policy_kwargs["semantic_head_width"] = int(cfg.ppo.get("semantic_head_width", 64))
    elif actor_arch != "shared":
        raise ValueError(f"unknown PPO actor_arch: {actor_arch!r}")

    n_envs = int(getattr(cfg.get("env", {}), "n_envs", 1))
    vec_env = build_vector_env(env, cfg, env_fn)

    if algo == "sac":
        if not isinstance(env.action_space, spaces.Box):
            raise ValueError("SAC requires continuous action space (Box)")

        sac_cfg = cfg.get("sac", cfg.get("ppo", {}))
        sac_kwargs: dict[str, Any] = dict(
            learning_rate=sac_cfg.get("learning_rate", 3e-4),
            buffer_size=sac_cfg.get("buffer_size", 1_000_000),
            batch_size=sac_cfg.get("batch_size", 256),
            tau=sac_cfg.get("tau", 0.005),
            gamma=sac_cfg.get("gamma", 0.99),
            train_freq=sac_cfg.get("train_freq", 1),
            gradient_steps=sac_cfg.get("gradient_steps", 1),
            ent_coef=sac_cfg.get("ent_coef", "auto"),
            learning_starts=sac_cfg.get("learning_starts", 500),
            seed=seed,
            verbose=1,
        )
        if device is not None:
            sac_kwargs["device"] = device
        model = SAC(
            "MultiInputPolicy",
            vec_env,
            policy_kwargs=policy_kwargs,
            **sac_kwargs,
        )
        regime_schema = getattr(env, "regime_observation_schema", None)
        if isinstance(regime_schema, dict):
            cast(Any, model)._regime_observation_schema = regime_schema
        setup_schema = getattr(env, "trade_setup_observation_schema", None)
        if isinstance(setup_schema, dict):
            cast(Any, model)._trade_setup_observation_schema = setup_schema
        persist_action_schema(model, env)
        return _finalize_cuda_policy(model, device, _autocast_override(cfg))
    ppo_n_steps = cfg.ppo.n_steps
    if n_envs > 1 and env_fn is not None:
        ppo_n_steps = max(1, ppo_n_steps // n_envs)

    ppo_kwargs: dict[str, Any] = dict(
        n_steps=ppo_n_steps,
        batch_size=cfg.ppo.batch_size,
        n_epochs=cfg.ppo.n_epochs,
        learning_rate=cfg.ppo.learning_rate,
        gamma=cfg.ppo.gamma,
        gae_lambda=cfg.ppo.gae_lambda,
        clip_range=cfg.ppo.clip_range,
        ent_coef=cfg.ppo.ent_coef,
        target_kl=cfg.ppo.get("target_kl"),
        seed=seed,
        verbose=1,
    )
    if bool(cfg.ppo.get("rollout_buffer_on_device", False)):
        from learning.rl.rollout_buffer import DeviceDictRolloutBuffer

        ppo_kwargs["rollout_buffer_class"] = DeviceDictRolloutBuffer
    on_cuda = device is not None and torch.device(device).type == "cuda"
    if on_cuda:
        opt_kwargs = dict(policy_kwargs.get("optimizer_kwargs") or {})
        opt_kwargs.setdefault("fused", True)
        opt_kwargs.setdefault("capturable", True)
        policy_kwargs["optimizer_kwargs"] = opt_kwargs
    if device is not None:
        ppo_kwargs["device"] = device
    policy, policy_kwargs, ppo_kwargs["ent_coef"] = _ppo_policy_and_ent_coef(
        cfg,
        policy_kwargs,
        env.action_space,
        getattr(env, "action_schema", None),
        env.observation_space,
    )
    ppo_model = PPO(
        policy,
        vec_env,
        policy_kwargs=policy_kwargs,
        **ppo_kwargs,
    )
    if (
        on_cuda
        and (
            bool(cfg.ppo.get("update_graph", False))
            or bool(cfg.ppo.get("rollout_feature_graph", False))
        )
        and not torch.are_deterministic_algorithms_enabled()
    ):
        torch.backends.cudnn.benchmark = True
    observation_schema = getattr(env, "observation_schema", None)
    if observation_schema is not None:
        schema_manifest = observation_schema.to_dict()
        cast(Any, ppo_model)._observation_schema = schema_manifest
        ppo_model.policy._observation_schema = schema_manifest
    regime_schema = getattr(env, "regime_observation_schema", None)
    if isinstance(regime_schema, dict):
        cast(Any, ppo_model)._regime_observation_schema = regime_schema
    setup_schema = getattr(env, "trade_setup_observation_schema", None)
    if isinstance(setup_schema, dict):
        cast(Any, ppo_model)._trade_setup_observation_schema = setup_schema
    candidate_schema = getattr(env, "candidate_geometry_observation_schema", None)
    if isinstance(candidate_schema, dict):
        cast(Any, ppo_model)._candidate_geometry_observation_schema = candidate_schema
        cast(Any, ppo_model.policy)._candidate_geometry_observation_schema = candidate_schema
    persist_action_schema(ppo_model, env)
    from learning.rl.rollout_buffer import install_pinned_rollout_obs, install_single_copy_add

    install_single_copy_add(ppo_model.rollout_buffer)
    install_pinned_rollout_obs(ppo_model)
    # Graph features need CUDA. Other devices run the eager path, so one config serves both.
    on_cuda = device is not None and torch.device(device).type == "cuda"
    if bool(cfg.ppo.get("rollout_feature_graph", False)) and on_cuda:
        enable_feature_graph = getattr(ppo_model.policy, "enable_feature_graph", None)
        if enable_feature_graph is None:
            raise ValueError("ppo.rollout_feature_graph requires a hybrid policy")
        enable_feature_graph()
    if bool(cfg.ppo.get("rollout_host_mask_check", False)):
        from learning.rl.host_mask_check import install_host_mask_check

        install_host_mask_check(ppo_model)
    if bool(cfg.ppo.get("rollout_policy_graph", False)):
        if not bool(cfg.ppo.get("rollout_host_mask_check", False)):
            raise ValueError("ppo.rollout_policy_graph requires ppo.rollout_host_mask_check")
        if on_cuda:
            enable_policy_graph = cast(Any, ppo_model.policy).enable_rollout_policy_graph
            enable_policy_graph()
    if bool(cfg.ppo.get("torch_compile_features", False)) and on_cuda:
        # Compile the extractor's forward in place: state-dict names and parameters stay unchanged.
        extractor = ppo_model.policy.features_extractor
        extractor.forward = torch.compile(extractor.forward, dynamic=False)
    if bool(cfg.ppo.get("update_graph", False)):
        from learning.rl.update_graph import install_graphed_update

        install_graphed_update(ppo_model)
    if bool(cfg.ppo.get("skip_zero_reward_updates", False)):
        from learning.rl.update_guards import install_zero_reward_update_skip

        install_zero_reward_update_skip(ppo_model)
    if bool(cfg.ppo.get("overlap_collect", False)):
        from learning.rl.overlap_collect import install_overlap_collect

        # The snapshot is built from the same config and is used only for collection.
        snapshot_cfg = cast(DictConfig, OmegaConf.create(OmegaConf.to_container(cfg, resolve=True)))
        snapshot_cfg.ppo.overlap_collect = False
        snapshot = build_agent(
            env, snapshot_cfg, arch=arch, algo=algo, device=device, env_fn=None, seed=seed
        )
        install_overlap_collect(ppo_model, snapshot)
    return _finalize_cuda_policy(ppo_model, device, _autocast_override(cfg))


def _validate_survival_objective_config(cfg: DictConfig, algo: str) -> None:
    """Require undiscounted learning when the reward is the terminal survival objective.

    Applies only when ``env.reward_mode`` is ``survival``. PPO then needs ``gamma`` and
    ``gae_lambda`` of 1, and zero-reward update skipping must be off. SAC needs ``gamma`` of 1.

    Args:
        cfg: Effective run configuration.
        algo: Selected learner algorithm, ``"ppo"`` or ``"sac"``.

    Raises:
        ValueError: If discounting would change the binary path-survival objective, zero-reward
            skipping is enabled with survival rewards, or ``algo`` is unsupported for survival.
    """
    if str(cfg.env.get("reward_mode", "dsr")).strip().lower() != "survival":
        return
    if algo == "ppo":
        if float(cfg.ppo.gamma) != 1.0 or float(cfg.ppo.gae_lambda) != 1.0:
            raise ValueError("survival reward requires PPO gamma=1 and gae_lambda=1")
        if bool(cfg.ppo.get("skip_zero_reward_updates", False)):
            raise ValueError(
                "survival reward is sparse and terminal; ppo.skip_zero_reward_updates must be false"
            )
    elif algo == "sac":
        sac_cfg = cfg.get("sac", cfg.get("ppo", {}))
        if float(sac_cfg.get("gamma", 0.99)) != 1.0:
            raise ValueError("survival reward requires SAC gamma=1")
    else:
        raise ValueError(f"survival reward is unsupported for algo={algo!r}")


def _ppo_policy_and_ent_coef(
    cfg: DictConfig,
    policy_kwargs: dict[str, Any],
    action_space: spaces.Space[Any],
    action_schema: ActionSchema | TradeSetupActionSchema | None = None,
    observation_space: spaces.Space[Any] | None = None,
) -> tuple[Any, dict[str, Any], float]:
    """Choose the SB3 policy, its keyword arguments, and the entropy coefficient for the action space.

    A ``Discrete`` action space uses SB3's ``MultiInputPolicy`` with ``ent_coef`` unchanged. A
    ``Box`` space uses the configured ``policy_distribution``. The hybrid and trade-setup
    distributions require the matching action schema and observation keys. The clamped diagonal
    Gaussian uses ``ClampedStdMultiInputPolicy``, or ``SemanticClampedStdMultiInputPolicy`` with
    ``actor_arch: semantic_heads``. Box policies use ``ent_coef_continuous``.

    Args:
        cfg: Run configuration.
        policy_kwargs: Base policy keyword arguments. Copied, not modified.
        action_space: Environment action space.
        action_schema: Declared action schema of the environment, or None.
        observation_space: Environment observation space, used to check the required keys.

    Returns:
        ``(policy, policy_kwargs, ent_coef)``. ``policy`` is a policy class, or the string
        ``"MultiInputPolicy"`` for a Discrete space. ``policy_kwargs`` is the updated copy.

    Raises:
        ValueError: If a non-Box space uses a non-default distribution; a hybrid distribution is
            combined with ``actor_arch`` other than ``shared``, is missing its action schema or
            required observation keys, or has no entry-execution coordinate; a hybrid policy uses an
            exit coordinate while ``env.allow_ema_exit`` is false; or the distribution or actor
            architecture is unknown.
    """
    ent_coef = float(cfg.ppo.ent_coef)
    if not isinstance(action_space, spaces.Box):
        if str(cfg.ppo.get("policy_distribution", "clamped_diagonal_gaussian")) != (
            "clamped_diagonal_gaussian"
        ):
            raise ValueError("configured policy_distribution requires a Box action space")
        return "MultiInputPolicy", policy_kwargs, ent_coef
    actor_arch = str(cfg.ppo.get("actor_arch", "shared"))
    policy_distribution = str(cfg.ppo.get("policy_distribution", "clamped_diagonal_gaussian"))
    if policy_distribution in {
        "hybrid_v1",
        "trade_setup_hybrid_v1",
        "trade_setup_conditioned_v1",
        "trade_setup_candidate_geometry_v1",
    }:
        if actor_arch != "shared":
            raise ValueError("hybrid PPO distributions require ppo.actor_arch='shared'")
        setup_distribution = policy_distribution in {
            "trade_setup_hybrid_v1",
            "trade_setup_conditioned_v1",
            "trade_setup_candidate_geometry_v1",
        }
        conditioned_distribution = policy_distribution == "trade_setup_conditioned_v1"
        candidate_geometry_distribution = policy_distribution == "trade_setup_candidate_geometry_v1"
        if setup_distribution:
            if not isinstance(action_schema, TradeSetupActionSchema):
                raise ValueError(f"{policy_distribution} requires its matching action schema")
            observation_spaces = getattr(observation_space, "spaces", {})
            if "trade_setup_mask" not in observation_spaces:
                raise ValueError(f"{policy_distribution} requires the trade_setup_mask observation")
            if candidate_geometry_distribution:
                required_candidate_keys = {
                    "candidate_ids",
                    "candidate_features",
                    "candidate_mask",
                }
                missing_candidate_keys = sorted(
                    required_candidate_keys.difference(observation_spaces)
                )
                if missing_candidate_keys:
                    raise ValueError(
                        "trade_setup_candidate_geometry_v1 requires candidate observations: "
                        f"{missing_candidate_keys}"
                    )
                if not action_schema.has_entry_execution:
                    raise ValueError(
                        "trade_setup_candidate_geometry_v1 requires entry-execution coordinates"
                    )
        elif not isinstance(action_schema, ActionSchema):
            raise ValueError("hybrid_v1 requires a declared legacy strategy ActionSchema")
        if not setup_distribution and not isinstance(action_schema, ActionSchema):
            raise ValueError("hybrid_v1 requires a standard strategy action schema")
        if "exit" in action_schema.names and not bool(cfg.env.get("allow_ema_exit", True)):
            raise ValueError(
                "hybrid policy requires the EMA/structural exit coordinate to be active"
            )
        from learning.rl.hybrid import (
            HybridClampedStdMultiInputPolicy,
            TradeSetupConditionedClampedStdMultiInputPolicy,
        )

        kwargs = dict(policy_kwargs)
        kwargs["hybrid_action_coordinates"] = action_schema.names
        kwargs["trade_setup_mask_key"] = "trade_setup_mask" if setup_distribution else None
        kwargs["sl_mode_defer_threshold"] = float(cfg.env.get("sl_mode_defer_threshold", 0.1))
        kwargs["tp_mode_defer_threshold"] = float(cfg.env.get("tp_mode_defer_threshold", 0.1))
        kwargs["log_std_init"] = float(cfg.ppo.get("log_std_init", 0.0))
        kwargs["log_std_min"] = float(cfg.ppo.get("log_std_min", -0.7))
        kwargs["log_std_max"] = float(cfg.ppo.get("log_std_max", 0.0))
        kwargs["mode_prior_coef"] = float(cfg.ppo.get("mode_prior_coef", 1e-3))
        kwargs["bound_action_mean"] = bool(cfg.ppo.get("bound_action_mean", False))
        policy_cls: Any = HybridClampedStdMultiInputPolicy
        if conditioned_distribution:
            conditioned_cfg = cfg.ppo.get("trade_setup_conditioned", {})
            kwargs["trade_setup_embedding_dim"] = int(conditioned_cfg.get("embedding_dim", 32))
            kwargs["trade_setup_execution_hidden_dim"] = int(
                conditioned_cfg.get("execution_hidden_dim", 128)
            )
            policy_cls = TradeSetupConditionedClampedStdMultiInputPolicy
        elif candidate_geometry_distribution:
            from learning.rl.candidate_geometry_policy import (
                CandidateGeometryClampedStdMultiInputPolicy,
            )

            candidate_cfg = cfg.ppo.get("candidate_geometry", {})
            kwargs["candidate_ids_key"] = "candidate_ids"
            kwargs["candidate_features_key"] = "candidate_features"
            kwargs["candidate_mask_key"] = "candidate_mask"
            kwargs["candidate_embedding_dim"] = int(candidate_cfg.get("embedding_dim", 32))
            kwargs["candidate_execution_hidden_dim"] = int(
                candidate_cfg.get("execution_hidden_dim", 128)
            )
            kwargs["max_limit_offset_atr"] = float(
                cfg.execution.get("limit_order_max_offset_atr", 1.0)
            )
            kwargs["max_limit_ttl_bars"] = int(cfg.execution.get("limit_order_max_ttl_bars", 60))
            policy_cls = CandidateGeometryClampedStdMultiInputPolicy
        return (
            policy_cls,
            kwargs,
            float(cfg.ppo.get("ent_coef_continuous", 0.001)),
        )
    if policy_distribution != "clamped_diagonal_gaussian":
        raise ValueError(f"unknown PPO policy_distribution: {policy_distribution!r}")
    if actor_arch == "semantic_heads":
        from learning.rl.semantic import SemanticClampedStdMultiInputPolicy

        policy_cls = SemanticClampedStdMultiInputPolicy
    elif actor_arch == "shared":
        policy_cls = ClampedStdMultiInputPolicy
    else:
        raise ValueError(f"unknown PPO actor_arch: {actor_arch!r}")

    kwargs = dict(policy_kwargs)
    kwargs["log_std_init"] = float(cfg.ppo.get("log_std_init", 0.0))
    kwargs["log_std_min"] = float(cfg.ppo.get("log_std_min", -0.7))
    kwargs["log_std_max"] = float(cfg.ppo.get("log_std_max", 0.0))
    kwargs["mode_prior_coef"] = float(cfg.ppo.get("mode_prior_coef", 1e-3))
    kwargs["bound_action_mean"] = bool(cfg.ppo.get("bound_action_mean", False))
    return policy_cls, kwargs, float(cfg.ppo.get("ent_coef_continuous", 0.001))


def _autocast_override(cfg: Any) -> str:
    """Read the GPU autocast override from ``compute.autocast_dtype``.

    Args:
        cfg: Run configuration mapping.

    Returns:
        The configured dtype name, or ``"auto"`` when unset or when ``compute`` is not a mapping.
    """
    compute = cfg.get("compute", {}) if hasattr(cfg, "get") else {}
    return str(compute.get("autocast_dtype", "auto")) if hasattr(compute, "get") else "auto"


def reapply_run_device_policy(model: Any, cfg: Any) -> Any:
    """Reapply a training run's device precision policy to a loaded policy.

    Training configures TF32 and cuDNN benchmarking for its device, then wraps the encoders in
    the run's autocast dtype when the policy is on CUDA. A checkpoint load skips both, so a
    replay that does not call this evaluates in fp32 and drifts from the recorded run.

    Args:
        model: Loaded policy; its ``device`` decides whether CUDA steps apply.
        cfg: Run configuration snapshot with ``compute.cudnn_benchmark`` and ``compute.autocast_dtype``.

    Returns:
        The same model, with its encoders wrapped when it lives on CUDA.
    """
    device = getattr(model, "device", None)
    configure_accelerator_for_training(
        device,
        cudnn_benchmark=bool(OmegaConf.select(cfg, "compute.cudnn_benchmark", default=True)),
    )
    return _finalize_cuda_policy(model, device, _autocast_override(cfg))


def _finalize_cuda_policy(
    model: Any, device: str | torch.device | None, autocast: str = "auto"
) -> Any:
    """Enable encoder autocast and record the rollout buffer's dtype when the policy lives on CUDA.

    Does nothing when ``device`` is None or not CUDA. On CUDA, the chosen dtype is stored on the
    rollout buffer, and autocast is enabled for every feature extractor the model owns. PPO has one
    extractor on its policy. SAC has separate extractors on its actor, critic, and target critic.
    Each extractor is handled once.

    Args:
        model: Built PPO or SAC model. Modified in place.
        device: Compute device the model is placed on.
        autocast: Encoder autocast override from ``compute.autocast_dtype``. ``"auto"`` keeps the
            default choice.

    Returns:
        The same model.
    """
    if device is None:
        return model
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda":
        return model
    policy = getattr(model, "policy", None)
    if policy is None:
        return model

    extractors = [getattr(policy, "features_extractor", None)]
    for component_name in ("actor", "critic", "critic_target"):
        component = getattr(policy, component_name, None)
        if component is not None:
            extractors.append(getattr(component, "features_extractor", None))

    autocast_dtype = get_autocast_dtype(dev, autocast)
    rollout_buffer = getattr(model, "rollout_buffer", None)
    if rollout_buffer is not None:
        rollout_buffer._autocast_dtype = autocast_dtype
    seen_extractors: set[int] = set()
    for extractor in extractors:
        if extractor is None or id(extractor) in seen_extractors:
            continue
        seen_extractors.add(id(extractor))
        enable_extractor_autocast(extractor, autocast_dtype)
    return model
