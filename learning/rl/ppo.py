"""PPO Gaussian policy with clamped log_std for Box overlay actions."""

from __future__ import annotations

from itertools import product
from typing import Any, cast

import torch

from decisioning.actions import build_action_schema

try:
    from stable_baselines3.common.policies import MultiInputActorCriticPolicy

    _SB3_AVAILABLE = True
except ImportError:
    MultiInputActorCriticPolicy = object  # type: ignore[assignment,misc]
    _SB3_AVAILABLE = False

#: Column index of each mode-prior name, keyed by action layout key. Rows are added below for every
#: flag combination that ``build_action_schema`` accepts.
_MODE_INDEX: dict[str, dict[str, int]] = {
    "5": {"stop": 1, "risk": 2, "target": 3, "exit": 4},
    "6_dir": {"direction": 0, "stop": 2, "risk": 3, "target": 4, "exit": 5},
    "6_sl": {"stop": 1, "risk": 2, "target": 3, "sl_mode": 4, "exit": 5},
    "6_tp": {"stop": 1, "risk": 2, "target": 3, "tp_mode": 4, "exit": 5},
    "7": {"direction": 0, "stop": 2, "risk": 3, "target": 4, "sl_mode": 5, "exit": 6},
    "7_tp": {"direction": 0, "stop": 2, "risk": 3, "target": 4, "tp_mode": 5, "exit": 6},
    "8": {
        "direction": 0,
        "stop": 2,
        "risk": 3,
        "target": 4,
        "sl_mode": 5,
        "tp_mode": 6,
        "exit": 7,
    },
    "10": {
        "direction": 0,
        "stop": 2,
        "risk": 3,
        "tp1_sel": 4,
        "tp2_sel": 5,
        "tp3_sel": 6,
        "target": 4,
        "sl_mode": 7,
        "tp_mode": 8,
        "exit": 9,
    },
    "12": {
        "direction": 0,
        "stop": 2,
        "risk": 3,
        "tp1_sel": 4,
        "tp2_sel": 5,
        "tp3_sel": 6,
        "target": 4,
        "sl_mode": 7,
        "tp_mode": 8,
        "z1": 9,
        "z2": 10,
        "exit": 11,
    },
    "11": {
        "intensity": 0,
        "stop": 1,
        "risk": 2,
        "tp1_sel": 3,
        "tp2_sel": 4,
        "tp3_sel": 5,
        "target": 4,
        "sl_mode": 6,
        "tp_mode": 7,
        "z1": 8,
        "z2": 9,
        "exit": 10,
    },
}
#: Order in which the mode-prior names are applied and reported.
_PRIOR_ORDER: tuple[str, ...] = (
    "direction",
    "stop",
    "risk",
    "target",
    "sl_mode",
    "tp_mode",
    "exit",
)

_LAYOUT_BY_FLAGS: dict[tuple[bool, bool, bool, bool, bool], str] = {}
for _values in product((False, True), repeat=5):
    _dir, _sl, _tp, _multi, _simplex = _values
    if _simplex and not _multi:
        continue
    _schema = build_action_schema(
        has_direction=_dir,
        has_sl_mode=_sl,
        has_tp_mode=_tp,
        has_multi_tp=_multi,
        has_simplex=_simplex,
    )
    _LAYOUT_BY_FLAGS[cast(tuple[bool, bool, bool, bool, bool], _values)] = _schema.key
    _MODE_INDEX[_schema.key] = {
        name: idx for name, idx in _schema.indices.items() if name != "intensity"
    }


def _layout_key(
    width: int,
    has_direction: bool = False,
    has_sl_mode: bool = False,
    has_tp_mode: bool = False,
    has_multi_tp: bool = False,
    has_simplex: bool = False,
) -> str:
    """Return the action layout key for the given width and optional-dimension flags.

    With all flags off, a bare width is accepted for backward compatibility: 6 maps to ``6_sl``, and
    any width that is a key of ``_MODE_INDEX`` maps to that key. Those bare-width lookups are
    ambiguous (6 could be several layouts), so new model construction should pass the flags.
    Other combinations are looked up in the schema table, and the width is checked against it.

    Args:
        width: Action-space width.
        has_direction: Whether the layout includes the direction coordinate.
        has_sl_mode: Whether the layout includes the stop-loss mode coordinate.
        has_tp_mode: Whether the layout includes the take-profit mode coordinate.
        has_multi_tp: Whether the layout includes multiple take-profit selectors.
        has_simplex: Whether the take-profit selectors form a simplex. Requires ``has_multi_tp``.

    Returns:
        Layout key, such as ``"5"`` or ``"6_dir"``.

    Raises:
        ValueError: If the flag combination is not a supported layout, or ``width`` differs from the
            width of the schema the flags describe.
    """
    flags = (has_direction, has_sl_mode, has_tp_mode, has_multi_tp, has_simplex)
    if width == 1 and flags == (False,) * 5:
        return "1"
    # Bare-width lookup is inherently ambiguous (6 means 6_sl here). Do not use it for new models.
    if flags == (False,) * 5 and width != 5:
        if width == 6:
            return "6_sl"
        if str(width) in _MODE_INDEX:
            return str(width)
    key = _LAYOUT_BY_FLAGS.get(flags)
    if key is None:
        raise ValueError(f"invalid action flags {flags}")
    schema = build_action_schema(
        has_direction=has_direction,
        has_sl_mode=has_sl_mode,
        has_tp_mode=has_tp_mode,
        has_multi_tp=has_multi_tp,
        has_simplex=has_simplex,
    )
    if width != schema.width:
        raise ValueError(f"action width {width} disagrees with {schema.names} ({schema.width})")
    return key


def mode_index(
    name: str,
    width: int,
    has_direction: bool = False,
    has_sl_mode: bool = False,
    has_tp_mode: bool = False,
    has_multi_tp: bool = False,
    has_simplex: bool = False,
) -> int:
    """Return the column index of a mode-prior name in the layout selected by width and flags.

    Args:
        name: Mode-prior name, such as ``"stop"`` or ``"exit"``.
        width: Action-space width.
        has_direction: Whether the layout includes the direction coordinate.
        has_sl_mode: Whether the layout includes the stop-loss mode coordinate.
        has_tp_mode: Whether the layout includes the take-profit mode coordinate.
        has_multi_tp: Whether the layout includes multiple take-profit selectors.
        has_simplex: Whether the take-profit selectors form a simplex.

    Returns:
        Column index of ``name`` in the action vector.

    Raises:
        ValueError: If the layout is unknown, or ``name`` is not a mode-prior name of that layout.
    """
    key = _layout_key(
        width,
        has_direction,
        has_sl_mode,
        has_tp_mode,
        has_multi_tp,
        has_simplex,
    )
    table = _MODE_INDEX.get(key)
    if table is None or name not in table:
        raise ValueError(f"no mode prior index for {name!r} at width {width} (layout {key})")
    return table[name]


def attach_mode_prior(
    mean_actions: torch.Tensor,
    coef: float,
    dims: tuple[int, ...],
) -> None:
    """Register a gradient hook that adds the gradient of ``coef * sum(mean(mu_d)^2)`` on ``dims``.

    The penalty is the square of each batch mean, so a state that wants -1 and a state that wants
    +1 can cancel. The hook is registered on ``mean_actions`` and runs during backward. It adds
    nothing when ``coef`` is zero, ``dims`` is empty, the tensor does not require grad, or the
    tensor is not a non-empty 2-D tensor.

    Args:
        mean_actions: Policy mean with shape ``[batch, action_dim]``. The hook is attached to this
            tensor.
        coef: Penalty weight.
        dims: Column indices that receive the penalty. Each must lie in ``[0, action_dim)``.

    Raises:
        ValueError: If a column in ``dims`` is outside the action width.
    """
    scale_coef = float(coef)
    if scale_coef == 0.0 or not dims or not mean_actions.requires_grad:
        return
    if mean_actions.ndim != 2 or mean_actions.shape[0] == 0 or mean_actions.shape[1] == 0:
        return
    width = int(mean_actions.shape[1])
    columns = tuple(int(dim) for dim in dims)
    if any(dim < 0 or dim >= width for dim in columns):
        raise ValueError(f"mode prior dims {columns} do not fit width {width}")
    batch = float(mean_actions.shape[0])

    def _hook(grad: torch.Tensor | None) -> torch.Tensor | None:
        """Add the mode-prior gradient to the incoming gradient.

        Args:
            grad: Gradient arriving at ``mean_actions``, or None.

        Returns:
            The adjusted gradient, or None when no gradient arrives.
        """
        if grad is None:
            return None
        extra = torch.zeros_like(grad)
        values = mean_actions.detach()
        scale = 2.0 * scale_coef / batch
        for dim in columns:
            extra[:, dim] = scale * values[:, dim].mean()
        return grad + extra

    mean_actions.register_hook(_hook)  # type: ignore[no-untyped-call]


def install_post_update_std_clip(model: Any, log_std_min: float, log_std_max: float) -> None:
    """Clamp ``log_std`` when ``model.train`` returns and record the clamped std.

    Rollout samples are already clamped inside the distribution build. SB3 records ``train/std``
    from the parameter immediately after the optimizer step, before the next forward pass. The
    clamp runs once ``train`` returns, so the entropy bonus never sees a value outside the band,
    and the logged value is the one the next rollout uses. Mode-prior statistics accumulated during
    ``train`` are logged on the same return. The wrapped ``train`` is replaced on ``model``.

    Args:
        model: PPO model whose ``train`` method is replaced in place.
        log_std_min: Lower clamp for ``log_std``.
        log_std_max: Upper clamp for ``log_std``.
    """
    orig = model.train

    def _train() -> None:
        """Reset mode-prior stats, run the original train, then clamp and log.

        Logs ``train/std`` only when the clamp was applied, which requires ``log_std`` and a logger.
        Mode-prior metrics are logged when the policy reports them.
        """
        policy = model.policy
        reset = getattr(policy, "reset_mode_prior_stats", None)
        if callable(reset):
            reset()
        orig()
        logger = getattr(model, "logger", None)
        if clip_policy_log_std(policy, log_std_min, log_std_max) and logger is not None:
            log_std = policy.log_std.detach()
            std = float(torch.exp(log_std).mean().item())
            logger.record("train/std", std)
        metrics = getattr(policy, "mode_prior_metrics", None)
        if logger is not None and callable(metrics):
            for key, value in metrics().items():
                logger.record(key, float(value))

    model.train = _train


def clip_policy_log_std(policy: Any, log_std_min: float, log_std_max: float) -> bool:
    """Clamp ``policy.log_std`` in place to ``[log_std_min, log_std_max]``.

    Args:
        policy: Policy whose ``log_std`` parameter, when present, is clamped in place.
        log_std_min: Lower clamp bound.
        log_std_max: Upper clamp bound.

    Returns:
        True when ``log_std`` exists and was clamped, False when the policy has no ``log_std``.
    """
    log_std = getattr(policy, "log_std", None)
    if log_std is None:
        return False
    with torch.no_grad():
        log_std.clamp_(float(log_std_min), float(log_std_max))
    return True


class ClampedStdMultiInputPolicy(MultiInputActorCriticPolicy):
    """Multi-input PPO policy that clamps Gaussian ``log_std`` on every distribution build.

    Without the clamp, the entropy bonus on ``Box[-1, 1]`` overlay actions can drive ``std`` far
    above the action range, which saturates tanh and the env's clipping.

    The account vector also feeds a zero-initialized linear term that is added to the value
    estimate, so the critic can read account state directly. The term starts with no effect.
    """

    def __init__(
        self,
        *args: Any,
        log_std_min: float = -0.7,
        log_std_max: float = 0.0,
        mode_prior_coef: float = 1e-3,
        bound_action_mean: bool = False,
        **kwargs: Any,
    ) -> None:
        """Set the clamp bounds and mode-prior weight, build the base policy, and add the account term.

        The account term's parameter is added to the existing optimizer group. It is created after
        ``super().__init__``, because the optimizer is built inside that call. A parameter missing
        from the optimizer would never update.

        Args:
            *args: Positional arguments forwarded to ``MultiInputActorCriticPolicy``.
            log_std_min: Lower clamp for ``log_std``, applied on every distribution build.
            log_std_max: Upper clamp for ``log_std``, applied on every distribution build.
            mode_prior_coef: Weight of the penalty that pulls each active mode mean toward zero.
                0.0 disables it.
            bound_action_mean: Pass the Gaussian mean through ``tanh`` so it stays inside the
                ``[-1, 1]`` action box. Without it the mean can drift past the box, where the
                environment clips the action and no reward gradient pulls it back.
            **kwargs: Keyword arguments forwarded to ``MultiInputActorCriticPolicy``.

        Raises:
            ImportError: If stable-baselines3 is not installed.
            ValueError: If the observation space has no vector ``account`` Box.
        """
        if not _SB3_AVAILABLE:
            raise ImportError("stable-baselines3 is required for ClampedStdMultiInputPolicy")
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.mode_prior_coef = float(mode_prior_coef)
        self.bound_action_mean = bool(bound_action_mean)
        self._active_prior: frozenset[str] = frozenset()
        self._action_layout_key = "5"
        super().__init__(*args, **kwargs)
        self.reset_mode_prior_stats()
        # The optimizer is built inside super().__init__, so a parameter created after that has to join
        # the existing Adam group or it never moves.
        account_space = self.observation_space.spaces.get("account")  # type: ignore[attr-defined]
        if account_space is None or account_space.shape is None:
            raise ValueError("policy observation space must define a vector 'account' Box")
        account_dim = int(account_space.shape[0])
        self.account_value_weight = torch.nn.Parameter(torch.zeros(account_dim, device=self.device))
        group = {
            key: value for key, value in self.optimizer.param_groups[0].items() if key != "params"
        }
        group["params"] = [self.account_value_weight]
        self.optimizer.add_param_group(group)

    def _account_value(self, obs: Any) -> torch.Tensor:
        """Return the account-state contribution to the value estimate.

        Args:
            obs: Observation dict with an ``account`` entry, or an object with an ``account``
                attribute. Non-tensor values are converted to float32 on this policy's device.

        Returns:
            Tensor of shape ``[batch, 1]`` to be added to the value estimate.
        """
        account = obs["account"] if isinstance(obs, dict) else obs.account
        if not isinstance(account, torch.Tensor):
            account = torch.as_tensor(account, dtype=torch.float32, device=self.device)
        extra = account.float() @ self.account_value_weight
        result: torch.Tensor = extra.unsqueeze(-1)
        return result

    def forward(
        self, obs: Any, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample actions and compute values with the clamped Box distribution.

        Args:
            obs: Observation dict or batch for the base policy.
            deterministic: Use the distribution mean instead of a sample.

        Returns:
            ``(actions, values, log_prob)``. ``values`` includes the account-state term.
        """
        actions, values, log_prob = super().forward(obs, deterministic=deterministic)
        return actions, values + self._account_value(obs), log_prob

    def predict_values(self, obs: Any) -> torch.Tensor:
        """Return the critic value, including the account-state term.

        Args:
            obs: Observation dict or batch for the base policy.

        Returns:
            Value estimates of shape ``[batch, 1]``.
        """
        return super().predict_values(obs) + self._account_value(obs)

    def evaluate_actions(
        self, obs: Any, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return the value, log-probability, and entropy of the given actions.

        Args:
            obs: Observation dict or batch for the base policy.
            actions: Actions whose likelihood is evaluated.

        Returns:
            ``(values, log_prob, entropy)``. ``values`` includes the account-state term. ``entropy``
            is None when the distribution does not provide it.
        """
        values, log_prob, entropy = super().evaluate_actions(obs, actions)
        return values + self._account_value(obs), log_prob, entropy

    def set_active_prior(self, names: set[str] | frozenset[str]) -> None:
        """Replace the set of mode-prior names that the next update pulls toward zero.

        Args:
            names: Names from the mode-prior order. An empty set disables the penalty.

        Raises:
            ValueError: If any name is not a known mode-prior name.
        """
        cleaned = {str(name) for name in names}
        unknown = cleaned.difference(_PRIOR_ORDER)
        if unknown:
            raise ValueError(f"unknown prior names: {sorted(unknown)}")
        self._active_prior = frozenset(cleaned)

    def reset_mode_prior_stats(self) -> None:
        """Clear the mode-prior totals accumulated since the last PPO update.

        The accumulators are device tensors that are zeroed in place. A captured update step keeps
        writing to the same storage after a reset. They are reallocated when they are missing or
        live on a different device from the policy.
        """
        device = next(self.parameters()).device
        sums = getattr(self, "_mode_term_sum", None)
        prior_sum = getattr(self, "_mode_prior_sum", None)
        if sums is None or prior_sum is None or prior_sum.device != device:
            # Created before the policy moved to its device, or never created: allocate on this device.
            self._mode_term_sum = {name: torch.zeros((), device=device) for name in _PRIOR_ORDER}
            self._mode_prior_sum = torch.zeros((), device=device)
            self._mode_batches = torch.zeros((), device=device)
            return
        for tensor in (*sums.values(), self._mode_prior_sum, self._mode_batches):
            tensor.zero_()

    def mode_prior_metrics(self) -> dict[str, float]:
        """Summarize the mode-prior penalty since the last reset.

        Returns:
            Empty when no batches were recorded. Otherwise ``train/mode_prior`` (the mean penalty per
            batch), a ``prior_active_<name>`` flag (0.0 or 1.0) for every prior name, and
            ``train/mode_prior_<name>`` (the mean per-batch term) for each active name.
        """
        batches = float(self._mode_batches.item())
        if batches <= 0:
            return {}
        metrics = {"train/mode_prior": float(self._mode_prior_sum.item()) / batches}
        for name in _PRIOR_ORDER:
            metrics[f"prior_active_{name}"] = 1.0 if name in self._active_prior else 0.0
            if name in self._active_prior:
                term_total = float(self._mode_term_sum[name].item())
                metrics[f"train/mode_prior_{name}"] = term_total / batches
        return metrics

    def _prior_dims(self, width: int) -> tuple[int, ...]:
        """Return the action columns that receive the mode penalty in the current layout.

        Args:
            width: Action width. Not used; the layout comes from ``_action_layout_key``.

        Returns:
            Column indices of the active names, in ``_PRIOR_ORDER``. Empty when no name is active or
            the layout key is unknown.
        """
        if not self._active_prior:
            return ()
        key = getattr(self, "_action_layout_key", "5")
        table = _MODE_INDEX.get(key)
        if table is None:
            return ()
        return tuple(
            table[name] for name in _PRIOR_ORDER if name in self._active_prior and name in table
        )

    def _note_mode_means(self, mean_actions: torch.Tensor) -> None:
        """Accumulate the mode-prior penalty for the current batch of policy means.

        Each active prior adds ``mode_prior_coef * mean(mu_d)^2`` to its total, where ``mu_d`` is the
        batch mean of that column. Does nothing for an empty batch or an unknown layout.

        Args:
            mean_actions: Policy mean with shape ``[batch, action_dim]``. Detached before use.
        """
        width = int(mean_actions.shape[1])
        if width < 1 or mean_actions.shape[0] == 0:
            return
        if (
            getattr(self, "_mode_prior_sum", None) is None
            or self._mode_prior_sum.device != mean_actions.device
        ):
            self.reset_mode_prior_stats()
        key = getattr(self, "_action_layout_key", "5")
        table = _MODE_INDEX.get(key)
        if table is None:
            return
        coef = float(self.mode_prior_coef)
        prior = torch.zeros((), device=mean_actions.device)
        for name in _PRIOR_ORDER:
            if name not in self._active_prior or name not in table:
                continue
            bar = mean_actions[:, table[name]].detach().mean()
            term = coef * bar * bar
            self._mode_term_sum[name].add_(term)
            prior = prior + term
        self._mode_prior_sum.add_(prior)
        self._mode_batches.add_(1.0)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        """Return the base constructor parameters plus the clamp bounds and mode-prior weight.

        Returns:
            Keyword arguments that rebuild this policy when passed to its constructor.
        """
        data = super()._get_constructor_parameters()
        data.update(
            log_std_min=self.log_std_min,
            log_std_max=self.log_std_max,
            mode_prior_coef=self.mode_prior_coef,
            bound_action_mean=self.bound_action_mean,
        )
        return data

    def _get_action_dist_from_latent(self, latent_pi: torch.Tensor) -> Any:
        """Clamp ``log_std``, build the base distribution, and attach the mode-prior penalty.

        With ``bound_action_mean`` the mean passes through ``tanh`` before the Gaussian is built.

        When the distribution mean is two-dimensional, its statistics are recorded and the penalty
        hook is attached to it.

        Args:
            latent_pi: Policy latent for the current observations.

        Returns:
            The base action distribution.
        """
        clip_policy_log_std(self, self.log_std_min, self.log_std_max)
        if self.bound_action_mean:
            mean_actions = torch.tanh(self.action_net(latent_pi))
            dist = self.action_dist.proba_distribution(mean_actions, self.log_std)
        else:
            dist = super()._get_action_dist_from_latent(latent_pi)
        mean = getattr(getattr(dist, "distribution", None), "loc", None)
        if isinstance(mean, torch.Tensor) and mean.ndim == 2:
            self._note_mode_means(mean)
            attach_mode_prior(mean, self.mode_prior_coef, self._prior_dims(int(mean.shape[1])))
        return dist


class LegacyClampedStdMultiInputPolicy(MultiInputActorCriticPolicy):
    """Policy without the account-value term, used only to load archived checkpoints."""

    def __init__(
        self,
        *args: Any,
        log_std_min: float = -0.7,
        log_std_max: float = 0.0,
        **kwargs: Any,
    ) -> None:
        """Set the clamp bounds and build the base policy.

        Args:
            *args: Positional arguments forwarded to ``MultiInputActorCriticPolicy``.
            log_std_min: Lower clamp for ``log_std``.
            log_std_max: Upper clamp for ``log_std``.
            **kwargs: Keyword arguments forwarded to ``MultiInputActorCriticPolicy``.

        Raises:
            ImportError: If stable-baselines3 is not installed.
        """
        if not _SB3_AVAILABLE:
            raise ImportError("stable-baselines3 is required for legacy policy loading")
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        """Return the base constructor parameters plus the clamp bounds.

        Returns:
            Keyword arguments that rebuild this policy when passed to its constructor.
        """
        data = super()._get_constructor_parameters()
        data.update(log_std_min=self.log_std_min, log_std_max=self.log_std_max)
        return data

    def _get_action_dist_from_latent(self, latent_pi: torch.Tensor) -> Any:
        """Clamp ``log_std`` and return the base action distribution.

        Args:
            latent_pi: Policy latent for the current observations.

        Returns:
            The base action distribution.
        """
        clip_policy_log_std(self, self.log_std_min, self.log_std_max)
        return super()._get_action_dist_from_latent(latent_pi)
