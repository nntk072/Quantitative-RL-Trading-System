"""Hybrid PPO action heads and distributions for Box actions.

Categorical coordinates (trade setup, entry execution, SL/TP mode, exit) are decoded from
Box values by nearest encoded center. Continuous coordinates use a Gaussian. The module
provides the flat hybrid policy and the trade-setup-conditioned variant, in which execution
parameters depend on the sampled setup.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, cast

import torch
from stable_baselines3.common.distributions import Distribution as SB3Distribution
from torch import nn
from torch.distributions import Categorical, Normal

from decisioning.trade_setup import NO_TRADE_ID, TRADE_SETUP_CATEGORY_COUNT, trade_setup_center
from learning.rl.feature_graph import FeatureGraphCache, GraphedForwardCache
from learning.rl.ppo import ClampedStdMultiInputPolicy, clip_policy_log_std

_SETUP_COORDINATES = {"trade_setup"}
#: Context-local flag set by ``masks_prevalidated``.
_PREVALIDATED_MASKS: ContextVar[bool] = ContextVar("_PREVALIDATED_MASKS", default=False)


@contextmanager
def masks_prevalidated() -> Iterator[None]:
    """Skip per-call eligibility checks while a whole rollout is validated once.

    The flag is context-local and nests: the previous value is restored on exit.

    Returns:
        Context manager (``contextlib`` generator-based) that sets the pre-validated flag on entry and restores the previous value on exit.

    Yields:
        None. Inside the block, ``_eligibility_mask`` returns the boolean mask without
        checking finiteness or the allowed-category count.
    """
    token = _PREVALIDATED_MASKS.set(True)
    try:
        yield
    finally:
        _PREVALIDATED_MASKS.reset(token)


@contextmanager
def distribution_validation_off() -> Iterator[None]:
    """Disable torch distribution argument validation, which forces host syncs during capture.

    The global default is changed for the duration of the block and restored on exit.

    Returns:
        Context manager (``contextlib`` generator-based) that sets the torch default distribution argument validation to off on entry and restores the previous default on exit.

    Yields:
        None. Distributions built inside the block skip argument validation.
    """
    previous = torch.distributions.Distribution._validate_args
    torch.distributions.Distribution.set_default_validate_args(False)
    try:
        yield
    finally:
        torch.distributions.Distribution.set_default_validate_args(previous)


def masked_category_logit(dtype: torch.dtype) -> float:
    """Return the logit that ineligible categories carry in a masked categorical.

    The value is the most negative finite number of ``dtype`` for float32/float64
    (or ``-1e4`` in fp16/bf16 to avoid ``-inf`` overflow in ``Categorical``), not ``-inf``.

    Args:
        dtype: Floating dtype of the logits the mask is applied to.

    Returns:
        Finite fill value for ineligible categories.
    """
    if dtype in (torch.float16, torch.bfloat16):
        return -1e4
    return float(torch.finfo(dtype).min)


def _eligibility_checks_skipped(mask_values: torch.Tensor) -> bool:
    """Return whether the per-call eligibility checks are skipped for these values.

    Inside ``masks_prevalidated`` the checks are skipped on CUDA: each check is a host
    sync that graph capture forbids, and upstream rollout validation covers the rows.
    CPU checks cost nothing, so they still run inside the context and reject an
    all-masked row instead of passing it through as uniform mass.

    Args:
        mask_values: Eligibility values aligned with the logits.

    Returns:
        True when the checks are skipped.
    """
    return bool(_PREVALIDATED_MASKS.get()) and mask_values.is_cuda


def _eligibility_mask(
    mask_values: torch.Tensor, logits_shape: tuple[int, ...], name: str
) -> torch.Tensor:
    """Return the boolean eligibility mask, failing closed on bad values.

    Args:
        mask_values: Eligibility values aligned with the logits. A category is eligible when its
            value is greater than 0.
        logits_shape: Shape the mask must match.
        name: Coordinate name used in error messages.

    Returns:
        Boolean mask of the eligible categories.

    Raises:
        ValueError: If checks are active and a value is non-finite, the shape differs from
            ``logits_shape``, or a row has no eligible category.
    """
    mask = mask_values > 0.0
    if _eligibility_checks_skipped(mask_values):
        return mask
    if not bool(torch.isfinite(mask_values).all()):
        raise ValueError(f"{name} eligibility mask must contain only finite values")
    if tuple(mask.shape) != logits_shape or not bool(mask.any(dim=1).all()):
        raise ValueError(f"{name} eligibility mask must match logits and allow a category")
    return mask


def _trade_setup_logits_width(action_net: Any) -> int:
    """Return the setup-category width from either supported hybrid actor head.

    Args:
        action_net: Standard or conditioned hybrid actor heads.

    Returns:
        Number of categories in the trade-setup logits layer.

    Raises:
        ValueError: If the action head has no linear trade-setup logits layer.
    """
    layer = getattr(action_net, "trade_setup_logits", None)
    if layer is None:
        categorical_logits = getattr(action_net, "categorical_logits", None)
        if categorical_logits is not None and "trade_setup" in categorical_logits:
            layer = categorical_logits["trade_setup"]
    if not isinstance(layer, nn.Linear):
        raise ValueError("trade-setup mask check requires a trade-setup logits layer")
    return int(layer.out_features)


_CATEGORICAL_COORDINATES = {*_SETUP_COORDINATES, "entry_execution", "sl_mode", "tp_mode", "exit"}


def _normal_distribution(means: torch.Tensor, scales: torch.Tensor) -> Normal:
    """Construct a ``Normal`` through an ``Any``-typed constructor.

    The cast works around torch type stubs that differ between versions.

    Args:
        means: Gaussian means, one per continuous coordinate.
        scales: Standard deviations, broadcast to the same shape as ``means``.

    Returns:
        Normal distribution with the given means and scales.
    """
    constructor: Any = Normal
    return cast(Normal, constructor(means, scales))


def _categorical_distribution(logits: torch.Tensor) -> Categorical:
    """Construct a ``Categorical`` from logits through an ``Any``-typed constructor.

    The cast works around torch type stubs that differ between versions.

    Args:
        logits: Unnormalized log-probabilities, with categories on the last dimension.

    Returns:
        Categorical distribution parameterized by ``logits``.
    """
    constructor: Any = Categorical
    return cast(Categorical, constructor(logits=logits))


def _encoded_centers(name: str, threshold: float) -> tuple[float, ...]:
    """Return the Box-encoded center of each category of a categorical coordinate.

    Args:
        name: Categorical coordinate name: ``trade_setup``, ``entry_execution``, ``sl_mode``,
            ``tp_mode``, or ``exit``.
        threshold: Defer threshold for ``sl_mode`` and ``tp_mode``. Ignored for other coordinates.

    Returns:
        Encoded center per category, ordered by category id. Values are in the normalized
        Box range that the environment decoder maps back to the same category.

    Raises:
        ValueError: If ``name`` is not a supported categorical coordinate, or if the defer
            threshold for ``sl_mode`` or ``tp_mode`` is not in ``[0, 1/6 - 1e-3)``.
    """
    if name in _SETUP_COORDINATES:
        return tuple(
            trade_setup_center(candidate_id) for candidate_id in range(TRADE_SETUP_CATEGORY_COUNT)
        )
    if name == "exit":
        return (-0.5, 0.5)
    if name == "entry_execution":
        return (-0.5, 0.5)
    if name in {"sl_mode", "tp_mode"}:
        if not 0.0 <= threshold < (1.0 / 6.0 - 1e-3):
            raise ValueError(f"hybrid {name} requires a defer threshold below 1/6, got {threshold}")
        # The center category means defer to the configured environment mode. The breakeven
        # value sits just outside the defer band but still decodes to bucket one in the
        # existing three-mode decoder.
        breakeven_u = 0.5 - threshold - 1e-3
        unit_values = (1.0 / 6.0, breakeven_u, 0.5, 5.0 / 6.0)
        return tuple(2.0 * value - 1.0 for value in unit_values)
    raise ValueError(f"unsupported categorical action coordinate: {name!r}")


class HybridActorHeads(nn.Module):
    """Separate categorical logits and Gaussian means over semantic coordinates."""

    bound_mean: bool = False

    def __init__(
        self, latent_dim: int, coordinates: Sequence[str], thresholds: dict[str, float]
    ) -> None:
        """Build one Gaussian mean head and one categorical logit head per categorical coordinate.

        Args:
            latent_dim: Width of the actor latent that feeds every head.
            coordinates: Coordinate names in Box order. Names in the categorical set get logit
                heads. The rest are continuous.
            thresholds: Defer thresholds keyed by coordinate name. Only ``sl_mode`` and
                ``tp_mode`` read them.

        Raises:
            ValueError: If there is no categorical coordinate, or no continuous coordinate.
        """
        super().__init__()
        self.coordinates = tuple(str(value) for value in coordinates)
        self.categorical_indices = {
            name: index
            for index, name in enumerate(self.coordinates)
            if name in _CATEGORICAL_COORDINATES
        }
        if not self.categorical_indices:
            raise ValueError("hybrid distribution requires at least one categorical coordinate")
        self.continuous_indices = tuple(
            index
            for index, name in enumerate(self.coordinates)
            if name not in self.categorical_indices
        )
        if not self.continuous_indices:
            raise ValueError("hybrid distribution requires at least one continuous coordinate")
        self.centers = {
            name: _encoded_centers(name, float(thresholds.get(name, 0.0)))
            for name in self.categorical_indices
        }
        self._device_constants: dict[tuple[Any, ...], torch.Tensor] = {}
        self.continuous_mean = nn.Linear(latent_dim, len(self.continuous_indices))
        self.categorical_logits = nn.ModuleDict(
            {name: nn.Linear(latent_dim, len(centers)) for name, centers in self.centers.items()}
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize continuous means and categorical logits near neutral actions.

        Raises:
            TypeError: If a categorical head is not an ``nn.Linear``.
        """
        nn.init.orthogonal_(self.continuous_mean.weight, gain=0.01)
        nn.init.zeros_(self.continuous_mean.bias)
        for layer in self.categorical_logits.values():
            if not isinstance(layer, nn.Linear):
                raise TypeError("categorical action head must be a linear layer")
            nn.init.orthogonal_(layer.weight, gain=0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, latent: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Produce continuous means and one categorical-logit tensor per mode.

        Args:
            latent: Actor features with shape ``[batch, latent_dim]``.

        Returns:
            Continuous-coordinate means with shape ``[batch, n_continuous]``, and categorical
            logits keyed by coordinate name.
        """
        logits = {name: layer(latent) for name, layer in self.categorical_logits.items()}
        means = self.continuous_mean(latent)
        return (torch.tanh(means) if self.bound_mean else means), logits

    def center_tensor(self, name: str, like: torch.Tensor) -> torch.Tensor:
        """Return encoded categorical centers cached by device and dtype.

        The cache is populated on first use and stored on this module. Later calls with the
        same device and dtype return the cached tensor, so no host-to-device copy happens
        inside a captured step.

        Args:
            name: Categorical action coordinate.
            like: Tensor whose device and dtype the centers must match.

        Returns:
            Center values as a tensor, ordered by category id.
        """
        key = ("centers", name, like.device, like.dtype)
        cached = self._device_constants.get(key)
        if cached is None:
            cached = torch.tensor(self.centers[name], device=like.device, dtype=like.dtype)
            self._device_constants[key] = cached
        return cached

    def continuous_index_tensor(self, like: torch.Tensor) -> torch.Tensor:
        """Return continuous action indices cached on the tensor's device.

        The cache is populated on first use per device, the same as ``center_tensor``.

        Args:
            like: Tensor whose device the indices must use.

        Returns:
            Long tensor of the continuous coordinate indices in Box order.
        """
        key = ("continuous", like.device)
        cached = self._device_constants.get(key)
        if cached is None:
            cached = torch.as_tensor(self.continuous_indices, dtype=torch.long, device=like.device)
            self._device_constants[key] = cached
        return cached


class HybridBoxDistribution(SB3Distribution):
    """Factorized categorical/Gaussian distribution encoded in the env's Box schema."""

    def __init__(self, actor: HybridActorHeads, action_width: int):
        """Store the actor heads and the Box width. The distribution is bound later.

        Args:
            actor: Heads that provide the category centers and coordinate indices.
            action_width: Width of the encoded Box action.
        """
        super().__init__()  # type: ignore[no-untyped-call]
        self.actor = actor
        self.action_width = int(action_width)
        self.mean: torch.Tensor | None = None
        self.normal: Normal | None = None
        self.categorical: dict[str, Categorical] = {}

    def proba_distribution_net(self, *args: Any, **kwargs: Any) -> nn.Module:
        """Reject SB3's generic head factory, because hybrid heads are prebuilt.

        Args:
            *args: Ignored positional arguments.
            **kwargs: Ignored keyword arguments.

        Returns:
            Never returns; the call always raises.

        Raises:
            NotImplementedError: Always.
        """
        del args, kwargs
        raise NotImplementedError("hybrid heads are built by HybridActorHeads")

    def proba_distribution(
        self,
        means: torch.Tensor,
        log_std: torch.Tensor,
        logits: dict[str, torch.Tensor],
        masks: dict[str, torch.Tensor] | None = None,
    ) -> HybridBoxDistribution:
        """Bind the Gaussian and categorical distributions for a policy batch.

        Side effects: replaces ``mean``, ``normal``, and ``categorical`` on this object. Masked
        setup categories are set to the dtype minimum before the categorical is built, so they
        get zero probability.

        Args:
            means: Gaussian means for continuous coordinates, ``[batch, n_continuous]``.
            log_std: Log standard deviations shared across the batch.
            logits: Categorical logits keyed by coordinate name.
            masks: Eligibility masks keyed by coordinate name. Required for the trade-setup
                coordinate.

        Returns:
            This distribution, bound in place.

        Raises:
            ValueError: If the trade-setup mask is missing, or fails the eligibility checks.
        """
        self.mean = means
        self.normal = _normal_distribution(means, log_std.exp().expand_as(means))
        self.categorical = {}
        for name, values in logits.items():
            if name in _SETUP_COORDINATES:
                if masks is None or name not in masks:
                    raise ValueError(
                        f"{name} categorical distribution requires its eligibility mask"
                    )
                mask_values = masks[name].to(device=values.device)
                mask = _eligibility_mask(mask_values, tuple(values.shape), name)
                values = values.masked_fill(~mask, masked_category_logit(values.dtype))
            self.categorical[name] = _categorical_distribution(values)
        return self

    def _pack(self, continuous: torch.Tensor, classes: dict[str, torch.Tensor]) -> torch.Tensor:
        """Pack continuous values and category ids into one Box action per row.

        Args:
            continuous: Continuous coordinate values, ``[batch, n_continuous]``.
            classes: Category ids keyed by coordinate name, ``[batch]`` each.

        Returns:
            Box actions with shape ``[batch, action_width]``. Each categorical slot holds the
            encoded center of the chosen category.

        Raises:
            RuntimeError: If ``proba_distribution`` has not been called.
        """
        if self.mean is None:
            raise RuntimeError("call proba_distribution before sampling actions")
        output = self.mean.new_zeros((self.mean.shape[0], self.action_width))
        continuous_index = self.actor.continuous_index_tensor(output)
        output = output.index_copy(1, continuous_index, continuous)
        for name, class_ids in classes.items():
            center_tensor = self.actor.center_tensor(name, output)
            output[:, self.actor.categorical_indices[name]] = center_tensor[class_ids]
        return output

    def sample(self) -> torch.Tensor:
        """Draw reparameterized continuous values and categorical samples, packed as a Box action.

        Returns:
            Box actions with shape ``[batch, action_width]``.

        Raises:
            RuntimeError: If ``proba_distribution`` has not been called.
        """
        if self.normal is None:
            raise RuntimeError("call proba_distribution before sampling actions")
        continuous = self.normal.rsample()
        classes = {
            name: cast(torch.Tensor, dist.sample())  # type: ignore[no-untyped-call]
            for name, dist in self.categorical.items()
        }
        return self._pack(continuous, classes)

    def mode(self) -> torch.Tensor:
        """Pack Gaussian means and categorical argmax values as a Box action.

        Returns:
            Box actions with shape ``[batch, action_width]``.

        Raises:
            RuntimeError: If ``proba_distribution`` has not been called.
        """
        if self.normal is None:
            raise RuntimeError("call proba_distribution before choosing actions")
        classes = {name: dist.logits.argmax(dim=-1) for name, dist in self.categorical.items()}
        return self._pack(self.normal.mean, classes)

    def get_actions(self, deterministic: bool = False) -> torch.Tensor:
        """Choose the mode or draw a stochastic action from the bound distribution.

        Args:
            deterministic: Use ``mode()`` when true. Otherwise use ``sample()``.

        Returns:
            Box actions with shape ``[batch, action_width]``.
        """
        return self.mode() if deterministic else self.sample()

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        """Sum component log probabilities for actions in environment Box encoding.

        The categorical classes are recovered from the encoded values by nearest center. When
        a trade-setup head is present, rows whose setup is the no-trade id contribute zero
        execution log probability.

        Args:
            actions: Batched encoded actions with shape ``[batch, action_width]``.

        Returns:
            One joint log probability per batch row.

        Raises:
            RuntimeError: If ``proba_distribution`` has not been called.
        """
        if self.normal is None:
            raise RuntimeError("call proba_distribution before evaluating actions")
        continuous_index = self.actor.continuous_index_tensor(actions)
        setup_name = next((name for name in _SETUP_COORDINATES if name in self.categorical), None)
        setup_ids: torch.Tensor | None = None
        if setup_name is not None:
            setup_index = self.actor.categorical_indices[setup_name]
            setup_centers = self.actor.center_tensor(setup_name, actions)
            setup_ids = (
                (actions[:, setup_index : setup_index + 1] - setup_centers[None, :])
                .abs()
                .argmin(dim=1)
            )
            active = setup_ids != NO_TRADE_ID
        else:
            active = None

        cont_actions = actions.index_select(1, continuous_index)
        if active is not None:
            cont_actions = torch.where(
                active.unsqueeze(1), cont_actions, torch.zeros_like(cont_actions)
            )
        execution_log_prob = cast(
            torch.Tensor,
            self.normal.log_prob(cont_actions),  # type: ignore[no-untyped-call]
        ).sum(dim=1)
        if active is not None:
            execution_log_prob = torch.where(active, execution_log_prob, 0.0)
        result = execution_log_prob
        for name, dist in self.categorical.items():
            if name == setup_name and setup_ids is not None:
                classes = setup_ids
            else:
                index = self.actor.categorical_indices[name]
                centers = self.actor.center_tensor(name, actions)
                classes = (actions[:, index : index + 1] - centers[None, :]).abs().argmin(dim=1)
            component_log_prob = cast(
                torch.Tensor,
                dist.log_prob(classes),  # type: ignore[no-untyped-call]
            )
            if name != setup_name and active is not None:
                component_log_prob = torch.where(active, component_log_prob, 0.0)
            result = result + component_log_prob
        return result

    def entropy(self) -> torch.Tensor:
        """Sum Gaussian and categorical entropies for each batch row.

        When a trade-setup head is present, the result is the setup entropy plus the
        active-setup probability times the execution entropy.

        Returns:
            Entropy per batch row, shape ``[batch]``.

        Raises:
            RuntimeError: If ``proba_distribution`` has not been called.
        """
        if self.normal is None:
            raise RuntimeError("call proba_distribution before evaluating entropy")
        setup_name = next((name for name in _SETUP_COORDINATES if name in self.categorical), None)
        execution_entropy = cast(
            torch.Tensor,
            self.normal.entropy(),  # type: ignore[no-untyped-call]
        ).sum(dim=1)
        setup_entropy = torch.zeros_like(execution_entropy)
        for name, dist in self.categorical.items():
            component_entropy = cast(
                torch.Tensor,
                dist.entropy(),  # type: ignore[no-untyped-call]
            )
            if name == setup_name:
                setup_entropy = component_entropy
            else:
                execution_entropy = execution_entropy + component_entropy
        if setup_name is None:
            return execution_entropy
        setup_dist = self.categorical[setup_name]
        active_probability = 1.0 - setup_dist.probs[:, NO_TRADE_ID]
        return setup_entropy + active_probability * execution_entropy

    def trade_setup_entropy(self) -> torch.Tensor:
        """Return the masked categorical entropy for the setup coordinate.

        Returns:
            Entropy per batch row of the masked trade-setup distribution.

        Raises:
            RuntimeError: If no trade-setup categorical head is bound.
        """
        setup_name = next((name for name in _SETUP_COORDINATES if name in self.categorical), None)
        if setup_name is None:
            raise RuntimeError("distribution has no trade-setup categorical head")
        return cast(
            torch.Tensor,
            self.categorical[setup_name].entropy(),  # type: ignore[no-untyped-call]
        )

    def categorical_coordinate_entropy(self, name: str) -> torch.Tensor | None:
        """Return the categorical entropy for one encoded action coordinate.

        Args:
            name: Categorical action-coordinate name.

        Returns:
            Per-batch entropy tensor, or ``None`` when the coordinate is continuous.
        """
        distribution = self.categorical.get(name)
        if distribution is None:
            return None
        return cast(torch.Tensor, distribution.entropy())  # type: ignore[no-untyped-call]

    def trade_setup_probabilities(self) -> torch.Tensor:
        """Return the masked primary setup probabilities for the current batch.

        Returns:
            Probability tensor over eligible setup categories, ``[batch, n_setup_categories]``.

        Raises:
            RuntimeError: If no trade-setup categorical head is bound.
        """
        distribution = self.categorical.get("trade_setup")
        if distribution is None:
            raise RuntimeError("distribution has no trade-setup categorical head")
        return distribution.probs

    def actions_from_params(
        self,
        means: torch.Tensor,
        log_std: torch.Tensor,
        logits: dict[str, torch.Tensor],
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Bind the parameters, then sample or take the mode.

        Side effect: rebinds this object's distribution state through ``proba_distribution``.

        Args:
            means: Gaussian means for continuous coordinates.
            log_std: Log standard deviations shared across the batch.
            logits: Categorical logits keyed by coordinate name.
            deterministic: Take the mode when true. Otherwise sample.

        Returns:
            Box actions with shape ``[batch, action_width]``.
        """
        self.proba_distribution(means, log_std, logits)
        return self.get_actions(deterministic)

    def log_prob_from_params(
        self,
        means: torch.Tensor,
        log_std: torch.Tensor,
        logits: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a sampled action and its joint log probability.

        Side effect: rebinds this object's distribution state through ``actions_from_params``.

        Args:
            means: Gaussian means for continuous coordinates.
            log_std: Log standard deviations shared across the batch.
            logits: Categorical logits keyed by coordinate name.

        Returns:
            Tuple of the sampled Box actions and their joint log probabilities, ``[batch]``.
        """
        actions = self.actions_from_params(means, log_std, logits)
        return actions, self.log_prob(actions)


class HybridClampedStdMultiInputPolicy(ClampedStdMultiInputPolicy):
    """SB3 PPO policy with categorical SL/TP/exit modes and Gaussian remainder."""

    def __init__(
        self,
        *args: Any,
        hybrid_action_coordinates: Sequence[str],
        sl_mode_defer_threshold: float = 0.1,
        tp_mode_defer_threshold: float = 0.1,
        trade_setup_mask_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Store the hybrid coordinate layout and thresholds, then build the SB3 policy.

        The attributes are set before ``super().__init__`` because SB3 calls ``_build`` from
        there, and ``_build`` reads them.

        Args:
            *args: Positional arguments forwarded to ``ClampedStdMultiInputPolicy``.
            hybrid_action_coordinates: Coordinate names in Box order.
            sl_mode_defer_threshold: Defer threshold for the ``sl_mode`` coordinate.
            tp_mode_defer_threshold: Defer threshold for the ``tp_mode`` coordinate.
            trade_setup_mask_key: Observation key of the trade-setup eligibility mask. Defaults
                to ``trade_setup_mask``.
            **kwargs: Keyword arguments forwarded to ``ClampedStdMultiInputPolicy``.
        """
        self.hybrid_action_coordinates = tuple(str(value) for value in hybrid_action_coordinates)
        self.setup_coordinate = next(
            (name for name in ("trade_setup",) if name in self.hybrid_action_coordinates),
            None,
        )
        self.hybrid_thresholds = {
            "sl_mode": float(sl_mode_defer_threshold),
            "tp_mode": float(tp_mode_defer_threshold),
        }
        self.trade_setup_mask_key = trade_setup_mask_key or "trade_setup_mask"
        self._distribution_masks: dict[str, torch.Tensor] | None = None
        self.last_trade_setup_entropy: torch.Tensor | None = None
        self.last_trade_setup_probabilities: torch.Tensor | None = None
        super().__init__(*args, **kwargs)
        self._feature_graph: FeatureGraphCache | None = None
        self._rollout_graph: GraphedForwardCache | None = None
        self._collecting_rollout = False

    def enable_feature_graph(self) -> None:
        """Replay the shared feature extractor from a CUDA graph in no-grad forward passes.

        Side effect: sets ``_feature_graph``. ``extract_features`` uses it only when autograd
        is off.

        Raises:
            ValueError: If the policy is not on CUDA or its features extractor is not shared.
        """
        if self.device.type != "cuda":
            raise ValueError("rollout feature graph requires the policy on a CUDA device")
        if not self.share_features_extractor:
            raise ValueError("rollout feature graph requires a shared features extractor")
        self._feature_graph = FeatureGraphCache(self._eager_features)

    def _eager_features(self, obs: Any, features_extractor: Any) -> torch.Tensor:
        """Run the features extractor eagerly on preprocessed observations.

        Args:
            obs: Preprocessed observation tensors.
            features_extractor: Feature extractor to apply.

        Returns:
            Features extracted from ``obs``.
        """
        return cast(torch.Tensor, super().extract_features(obs, features_extractor))

    def extract_features(  # type: ignore[override]
        self, obs: Any, features_extractor: Any = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Extract features, replaying a captured graph for no-grad rollout batches.

        Args:
            obs: Preprocessed observation tensors.
            features_extractor: Feature extractor to apply. Defaults to the shared one.

        Returns:
            Features from the eager path, or from the captured graph when the graph is enabled
            and autograd is off.
        """
        if self._feature_graph is None or torch.is_grad_enabled():
            return super().extract_features(obs, features_extractor)
        extractor = self.features_extractor if features_extractor is None else features_extractor
        return self._feature_graph(obs, extractor)

    def _build(self, lr_schedule: Any) -> None:
        """Replace the SB3 action head with ``HybridActorHeads`` and a per-coordinate ``log_std``.

        Side effects: removes the old action-head and ``log_std`` parameters from the optimizer,
        then adds a parameter group for the new ones with the learning rate from
        ``lr_schedule(1)``.

        Args:
            lr_schedule: Learning-rate schedule, called with ``1`` for the new parameter group.

        Raises:
            ValueError: If the action space is not one-dimensional, or its width differs from
                the number of hybrid coordinates.
        """
        super()._build(lr_schedule)
        action_shape = getattr(self.action_space, "shape", None)
        if action_shape is None or len(action_shape) != 1:
            raise ValueError("hybrid PPO requires a one-dimensional Box action space")
        if len(self.hybrid_action_coordinates) != int(action_shape[0]):
            raise ValueError("hybrid coordinate count differs from action-space width")
        old_parameters = set(self.action_net.parameters()) | {self.log_std}
        actor_heads = HybridActorHeads(
            self.mlp_extractor.latent_dim_pi,
            self.hybrid_action_coordinates,
            self.hybrid_thresholds,
        )
        actor_heads.bound_mean = self.bound_action_mean
        self.action_net = actor_heads
        continuous_count = len(actor_heads.continuous_indices)
        self.log_std = nn.Parameter(
            torch.full((continuous_count,), float(self.log_std_init), device=self.device)
        )
        base_group = (
            {k: v for k, v in self.optimizer.param_groups[0].items() if k != "params"}
            if self.optimizer.param_groups
            else {}
        )
        for group in self.optimizer.param_groups:
            group["params"] = [
                parameter for parameter in group["params"] if parameter not in old_parameters
            ]
        self.optimizer.add_param_group(
            {
                **base_group,
                "params": list(self.action_net.parameters()) + [self.log_std],
                "lr": lr_schedule(1),
            }
        )
        self.hybrid_distribution = HybridBoxDistribution(actor_heads, int(action_shape[0]))

    def _get_action_dist_from_latent(self, latent_pi: torch.Tensor) -> SB3Distribution:
        """Bind the hybrid distribution to the actor latent and record setup diagnostics.

        Side effects: clips ``log_std`` in place. Sets ``last_trade_setup_entropy`` and
        ``last_trade_setup_probabilities`` to detached tensors, or to ``None`` when the policy
        has no setup coordinate.

        Args:
            latent_pi: Actor latent features.

        Returns:
            The hybrid distribution, bound to this latent and the current setup mask.
        """
        clip_policy_log_std(self, self.log_std_min, self.log_std_max)
        means, logits = self.action_net(latent_pi)
        distribution = self.hybrid_distribution.proba_distribution(
            means, self.log_std, logits, masks=self._distribution_masks
        )
        self.last_trade_setup_entropy = (
            distribution.trade_setup_entropy().detach()
            if self.setup_coordinate is not None
            else None
        )
        self.last_trade_setup_probabilities = (
            distribution.trade_setup_probabilities().detach()
            if self.setup_coordinate is not None
            else None
        )
        return distribution

    def _set_distribution_mask(self, obs: Any) -> None:
        """Set the setup eligibility mask that the next distribution call will use.

        Side effect: sets ``_distribution_masks``. It is ``None`` when the policy has no
        setup coordinate.

        Args:
            obs: Observation batch. For a setup policy it must be a dict that contains
                ``trade_setup_mask_key``.

        Raises:
            ValueError: If the policy has a setup coordinate and ``obs`` lacks the mask key.
        """
        if self.setup_coordinate is None:
            self._distribution_masks = None
            return
        if not isinstance(obs, dict) or self.trade_setup_mask_key not in obs:
            raise ValueError("setup hybrid policy requires its configured eligibility mask")
        self._distribution_masks = {self.setup_coordinate: obs[self.trade_setup_mask_key]}

    @property
    def rollout_mask_width(self) -> int:
        """Number of trade-setup categories emitted by the policy.

        Returns:
            The width of the trade-setup logits.

        Raises:
            ValueError: If the policy's setup coordinate is not ``trade_setup``.
        """
        if self.setup_coordinate != "trade_setup":
            raise ValueError("rollout host mask check requires a trade-setup policy")
        return _trade_setup_logits_width(self.action_net)

    def validate_rollout_masks(self, observations: dict[str, torch.Tensor]) -> None:
        """Validate flattened rollout masks against the policy's setup logits.

        Inside ``masks_prevalidated()``, the eligibility checks in ``_eligibility_mask`` are
        skipped, so this call does nothing extra there.

        Args:
            observations: Flattened observations, one row per rollout transition.

        Raises:
            ValueError: If the policy has no trade-setup coordinate, the configured mask key is
                missing, or the mask fails the eligibility checks.
        """
        if self.setup_coordinate != "trade_setup" or self.trade_setup_mask_key not in observations:
            raise ValueError("rollout host mask check requires the configured trade-setup mask")
        mask_values = observations[self.trade_setup_mask_key]
        _eligibility_mask(
            mask_values,
            (int(mask_values.shape[0]), self.rollout_mask_width),
            "setup",
        )

    def enable_rollout_policy_graph(self) -> None:
        """Replay the whole rollout forward from a CUDA graph while a rollout is collected.

        Side effect: sets ``_rollout_graph``. ``forward`` uses it only while
        ``_collecting_rollout`` is true and autograd is off.

        Raises:
            ValueError: If the policy is not on CUDA or its features extractor is not shared.
        """
        if self.device.type != "cuda":
            raise ValueError("rollout policy graph requires the policy on a CUDA device")
        if not self.share_features_extractor:
            raise ValueError("rollout policy graph requires a shared features extractor")
        self._rollout_graph = GraphedForwardCache(self._forward_for_graph, self._capture_context)

    @contextmanager
    def _capture_context(self) -> Iterator[None]:
        """Disable the feature graph and device checks while the rollout forward is captured.

        The feature graph is restored on exit, including after an exception.

        Yields:
            None. The forward runs with the feature graph off, distribution validation off, and
            eligibility checks prevalidated.
        """
        saved_feature_graph = self._feature_graph
        self._feature_graph = None
        try:
            with distribution_validation_off(), masks_prevalidated():
                yield
        finally:
            self._feature_graph = saved_feature_graph

    def _forward_for_graph(
        self, obs: Any, deterministic: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Eager forward used as the captured callable.

        Args:
            obs: Observation tensors for the policy.
            deterministic: Take deterministic actions when true.

        Returns:
            Actions, values, and log probabilities.
        """
        return self._forward_eager(obs, deterministic)

    def forward(
        self, obs: Any, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the PPO policy, replaying the captured rollout forward while collecting.

        The captured forward is used only when a rollout graph is enabled, ``_collecting_rollout``
        is set, and autograd is off. Otherwise the call runs eagerly.

        Args:
            obs: Observation batch, including the setup mask when the policy has a setup
                coordinate.
            deterministic: Take deterministic actions when true.

        Returns:
            Actions, values, and log probabilities, as ``ClampedStdMultiInputPolicy.forward``
            returns them.
        """
        if (
            self._rollout_graph is not None
            and self._collecting_rollout
            and not torch.is_grad_enabled()
        ):
            return cast(
                tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                self._rollout_graph(obs, bool(deterministic)),
            )
        return self._forward_eager(obs, deterministic)

    def _forward_eager(
        self, obs: Any, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the PPO policy eagerly with the observation's setup eligibility mask.

        Side effect: clears ``_distribution_masks`` on exit, including after an exception.

        Args:
            obs: Observation batch, including the setup mask when the policy has a setup
                coordinate.
            deterministic: Take deterministic actions when true.

        Returns:
            Actions, values, and log probabilities, as ``ClampedStdMultiInputPolicy.forward``
            returns them.
        """
        self._set_distribution_mask(obs)
        try:
            return super().forward(obs, deterministic=deterministic)
        finally:
            self._distribution_masks = None

    def evaluate_actions(
        self, obs: Any, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Evaluate actions with the observation's setup mask, then clear the mask.

        Args:
            obs: Observation batch, including the setup mask when the policy has a setup
                coordinate.
            actions: Encoded Box actions, one row per observation.

        Returns:
            Values, log probabilities, and entropy, as SB3's ``evaluate_actions`` returns them.
            Entropy may be ``None``.
        """
        self._set_distribution_mask(obs)
        try:
            return super().evaluate_actions(obs, actions)
        finally:
            self._distribution_masks = None

    def get_distribution(self, obs: Any) -> SB3Distribution:
        """Build the policy distribution for an observation, using its setup mask.

        Args:
            obs: Observation batch, including the setup mask when the policy has a setup
                coordinate.

        Returns:
            The SB3 distribution bound to the observation's setup mask.
        """
        self._set_distribution_mask(obs)
        try:
            return super().get_distribution(obs)
        finally:
            self._distribution_masks = None

    def _get_constructor_parameters(self) -> dict[str, Any]:
        """Return the constructor arguments needed to rebuild this policy, for SB3 save and load.

        Returns:
            Mapping of constructor keyword names to values. ``trade_setup_mask_key`` is
            included only when the policy has a trade-setup coordinate.
        """
        data = super()._get_constructor_parameters()
        data.update(
            hybrid_action_coordinates=self.hybrid_action_coordinates,
            sl_mode_defer_threshold=self.hybrid_thresholds["sl_mode"],
            tp_mode_defer_threshold=self.hybrid_thresholds["tp_mode"],
        )
        if self.setup_coordinate == "trade_setup":
            data["trade_setup_mask_key"] = self.trade_setup_mask_key
        return data


class TradeSetupConditionedActorHeads(nn.Module):
    """Market-only trade_setup selector with an execution actor conditioned on that trade_setup."""

    bound_mean: bool = False

    def __init__(
        self,
        latent_dim: int,
        coordinates: Sequence[str],
        thresholds: dict[str, float],
        embedding_dim: int = 32,
        hidden_dim: int = 128,
    ) -> None:
        """Build the market-only setup head and the setup-conditioned execution actor.

        Args:
            latent_dim: Width of the actor latent. The setup head reads it directly, and the
                execution body reads it concatenated with the setup embedding.
            coordinates: Coordinate names in Box order.
            thresholds: Defer thresholds keyed by coordinate name. Only ``sl_mode`` and
                ``tp_mode`` read them.
            embedding_dim: Width of the learned setup embedding.
            hidden_dim: Width of the two execution hidden layers.

        Raises:
            ValueError: If there is no trade_setup coordinate, or no continuous coordinate.
        """
        super().__init__()
        self.coordinates = tuple(str(value) for value in coordinates)
        self.categorical_indices = {
            name: index
            for index, name in enumerate(self.coordinates)
            if name in _CATEGORICAL_COORDINATES
        }
        setup_coordinate = "trade_setup" if "trade_setup" in self.categorical_indices else None
        if setup_coordinate is None:
            raise ValueError("setup-conditioned policy requires a setup action coordinate")
        self.setup_coordinate: str = setup_coordinate
        self.execution_categorical_indices = {
            name: index
            for name, index in self.categorical_indices.items()
            if name != self.setup_coordinate
        }
        self.continuous_indices = tuple(
            index
            for index, name in enumerate(self.coordinates)
            if name not in self.categorical_indices
        )
        if not self.continuous_indices:
            raise ValueError(
                "trade_setup-conditioned policy requires continuous execution coordinates"
            )
        self.centers = {
            name: _encoded_centers(name, float(thresholds.get(name, 0.0)))
            for name in self.categorical_indices
        }
        self.latent_dim = int(latent_dim)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.trade_setup_logits = nn.Linear(latent_dim, TRADE_SETUP_CATEGORY_COUNT)
        self.trade_setup_embedding = nn.Embedding(TRADE_SETUP_CATEGORY_COUNT, embedding_dim)
        self.execution_body = nn.Sequential(
            nn.Linear(latent_dim + embedding_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.continuous_mean = nn.Linear(hidden_dim, len(self.continuous_indices))
        self.execution_categorical_logits = nn.ModuleDict(
            {
                name: nn.Linear(hidden_dim, len(self.centers[name]))
                for name in self.execution_categorical_indices
            }
        )
        self._device_constants: dict[tuple[Any, ...], torch.Tensor] = {}
        self.reset_parameters()

    def center_tensor(self, name: str, like: torch.Tensor) -> torch.Tensor:
        """Return the encoded centers of one categorical coordinate on ``like``'s device.

        Cached per device and dtype, so no host-to-device copy happens inside a captured step.

        Args:
            name: Categorical coordinate name.
            like: Tensor whose device and dtype the centers must match.

        Returns:
            Center values as a tensor, ordered by category id.
        """
        key = ("centers", name, like.device, like.dtype)
        cached = self._device_constants.get(key)
        if cached is None:
            cached = torch.tensor(self.centers[name], device=like.device, dtype=like.dtype)
            self._device_constants[key] = cached
        return cached

    def continuous_index_tensor(self, like: torch.Tensor) -> torch.Tensor:
        """Return the continuous coordinate indices on ``like``'s device, cached.

        Args:
            like: Tensor whose device the indices must live on.

        Returns:
            Long tensor of the continuous coordinate indices in Box order.
        """
        key = ("continuous", like.device)
        cached = self._device_constants.get(key)
        if cached is None:
            cached = torch.as_tensor(self.continuous_indices, dtype=torch.long, device=like.device)
            self._device_constants[key] = cached
        return cached

    def reset_parameters(self) -> None:
        """Initialize the setup, embedding, and conditioned execution layers.

        Output layers get small orthogonal weights so the initial policy is near neutral. The
        execution body uses unit-gain orthogonal weights.

        Raises:
            TypeError: If an execution categorical head is not an ``nn.Linear``.
        """
        for output_layer in (self.trade_setup_logits, self.continuous_mean):
            nn.init.orthogonal_(output_layer.weight, gain=0.01)
            nn.init.zeros_(output_layer.bias)
        nn.init.normal_(self.trade_setup_embedding.weight, mean=0.0, std=0.02)
        for module in self.execution_body:
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                nn.init.zeros_(module.bias)
        for module in self.execution_categorical_logits.values():
            if not isinstance(module, nn.Linear):
                raise TypeError("execution categorical head must be a linear layer")
            nn.init.orthogonal_(module.weight, gain=0.01)
            nn.init.zeros_(module.bias)

    def trade_setup(self, market_latent: torch.Tensor) -> torch.Tensor:
        """Compute primary setup logits from the market latent alone.

        Args:
            market_latent: Market-only actor latent, ``[batch, latent_dim]``.

        Returns:
            Unmasked setup logits, ``[batch, TRADE_SETUP_CATEGORY_COUNT]``.
        """
        return cast(torch.Tensor, self.trade_setup_logits(market_latent))

    def execution(
        self, market_latent: torch.Tensor, trade_setup_ids: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute execution parameters conditioned on the selected trade_setup.

        Args:
            market_latent: Market-only actor latent, ``[batch, latent_dim]``.
            trade_setup_ids: Selected setup category id per row, ``[batch]``.

        Returns:
            Continuous means, ``[batch, n_continuous]``, and execution categorical logits keyed
            by coordinate name.
        """
        context = torch.cat(
            (market_latent, self.trade_setup_embedding(trade_setup_ids.long())), dim=-1
        )
        latent = self.execution_body(context)
        logits = {name: layer(latent) for name, layer in self.execution_categorical_logits.items()}
        means = cast(torch.Tensor, self.continuous_mean(latent))
        return (torch.tanh(means) if self.bound_mean else means), logits


class TradeSetupConditionedHybridBoxDistribution(SB3Distribution):
    """Hierarchical Box distribution: select trade_setup, then condition execution on it."""

    def __init__(self, actor: TradeSetupConditionedActorHeads, action_width: int):
        """Store the actor and the Box width. The distribution is bound later.

        Args:
            actor: Actor heads that provide the setup logits and conditioned execution heads.
            action_width: Width of the encoded Box action.
        """
        super().__init__()  # type: ignore[no-untyped-call]
        self.actor = actor
        self.setup_coordinate = actor.setup_coordinate
        self.action_width = int(action_width)
        self.market_latent: torch.Tensor | None = None
        self.log_std: torch.Tensor | None = None
        self.trade_setup: Categorical | None = None
        self.normal: Normal | None = None
        self.categorical: dict[str, Categorical] = {}
        self.mask: torch.Tensor | None = None

    def proba_distribution_net(self, *args: Any, **kwargs: Any) -> nn.Module:
        """Reject SB3's generic head factory, because hierarchical heads are prebuilt.

        Args:
            *args: Ignored positional arguments.
            **kwargs: Ignored keyword arguments.

        Returns:
            Never returns; the call always raises.

        Raises:
            NotImplementedError: Always.
        """
        del args, kwargs
        raise NotImplementedError("hierarchical heads are built by TradeSetupConditionedActorHeads")

    def proba_distribution(
        self,
        market_latent: torch.Tensor,
        log_std: torch.Tensor,
        trade_setup_logits: torch.Tensor,
        masks: dict[str, torch.Tensor] | None = None,
    ) -> TradeSetupConditionedHybridBoxDistribution:
        """Bind the masked setup logits and retain the market latent for execution.

        Side effects: replaces ``market_latent``, ``log_std``, ``mask``, and ``trade_setup`` on
        this object. Masked setup categories are set to the dtype minimum, so they get zero
        probability.

        Args:
            market_latent: Market-only actor latent, used by the setup and execution heads.
            log_std: Log standard deviation for the continuous execution coordinates.
            trade_setup_logits: Unmasked logits for the primary setup choice.
            masks: Eligibility masks keyed by the setup coordinate. Required.

        Returns:
            This distribution, bound in place.

        Raises:
            ValueError: If the setup mask is missing, or fails the eligibility checks.
        """
        self.market_latent = market_latent
        self.log_std = log_std
        if masks is None or self.setup_coordinate not in masks:
            raise ValueError("setup-conditioned distribution requires its eligibility mask")
        mask_values = masks[self.setup_coordinate].to(device=trade_setup_logits.device)
        mask = _eligibility_mask(mask_values, tuple(trade_setup_logits.shape), "setup")
        self.mask = mask
        self.trade_setup = _categorical_distribution(
            trade_setup_logits.masked_fill(~mask, masked_category_logit(trade_setup_logits.dtype))
        )
        return self

    def _selected_distributions(
        self, trade_setup_ids: torch.Tensor
    ) -> tuple[Normal, dict[str, Categorical]]:
        """Build the execution Gaussian and categorical heads for the selected setups.

        Side effect: stores the categorical distributions in ``self.categorical``.

        Args:
            trade_setup_ids: Selected setup category id per row, ``[batch]``.

        Returns:
            The execution Gaussian, and the execution categorical distributions keyed by
            coordinate name.

        Raises:
            RuntimeError: If ``proba_distribution`` has not been called.
        """
        if self.market_latent is None or self.log_std is None:
            raise RuntimeError("call proba_distribution before evaluating the policy")
        means, logits = self.actor.execution(self.market_latent, trade_setup_ids)
        normal = _normal_distribution(means, self.log_std.exp().expand_as(means))
        categorical = {name: _categorical_distribution(values) for name, values in logits.items()}
        self.categorical = categorical
        return normal, categorical

    def _class_ids(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        """Map each categorical coordinate's encoded value to its nearest category id.

        Args:
            actions: Encoded Box actions, ``[batch, action_width]``.

        Returns:
            Category id per row, keyed by coordinate name, including the setup coordinate.
        """
        result: dict[str, torch.Tensor] = {}
        for name, index in self.actor.categorical_indices.items():
            centers = self.actor.center_tensor(name, actions)
            result[name] = (actions[:, index : index + 1] - centers[None, :]).abs().argmin(dim=1)
        return result

    def _pack(self, continuous: torch.Tensor, classes: dict[str, torch.Tensor]) -> torch.Tensor:
        """Pack continuous values and category ids into one Box action per row.

        Args:
            continuous: Continuous coordinate values, ``[batch, n_continuous]``.
            classes: Category ids keyed by coordinate name, ``[batch]`` each.

        Returns:
            Box actions with shape ``[batch, action_width]``.

        Raises:
            RuntimeError: If ``proba_distribution`` has not been called.
        """
        if self.market_latent is None:
            raise RuntimeError("call proba_distribution before packing actions")
        output = self.market_latent.new_zeros((self.market_latent.shape[0], self.action_width))
        continuous_index = self.actor.continuous_index_tensor(output)
        output = output.index_copy(1, continuous_index, continuous)
        for name, class_ids in classes.items():
            index = self.actor.categorical_indices[name]
            output[:, index] = self.actor.center_tensor(name, output)[class_ids]
        return output

    def sample(self) -> torch.Tensor:
        """Draw a primary setup, then sample execution conditioned on that setup.

        Returns:
            Box actions with shape ``[batch, action_width]``.

        Raises:
            RuntimeError: If ``proba_distribution`` has not been called.
        """
        if self.trade_setup is None:
            raise RuntimeError("call proba_distribution before sampling actions")
        trade_setup_ids = cast(torch.Tensor, self.trade_setup.sample())  # type: ignore[no-untyped-call]
        normal, categorical = self._selected_distributions(trade_setup_ids)
        classes = {self.setup_coordinate: trade_setup_ids}
        classes.update(
            {name: cast(torch.Tensor, dist.sample()) for name, dist in categorical.items()}  # type: ignore[no-untyped-call]
        )
        return self._pack(normal.rsample(), classes)

    def mode(self) -> torch.Tensor:
        """Choose the most likely setup, then the most likely conditional execution modes.

        Returns:
            Box actions with shape ``[batch, action_width]``.

        Raises:
            RuntimeError: If ``proba_distribution`` has not been called.
        """
        if self.trade_setup is None:
            raise RuntimeError("call proba_distribution before selecting an action")
        trade_setup_ids = self.trade_setup.logits.argmax(dim=-1)
        normal, categorical = self._selected_distributions(trade_setup_ids)
        classes = {self.setup_coordinate: trade_setup_ids}
        classes.update({name: dist.logits.argmax(dim=-1) for name, dist in categorical.items()})
        return self._pack(normal.mean, classes)

    def get_actions(self, deterministic: bool = False) -> torch.Tensor:
        """Choose the hierarchical mode, or draw a stochastic Box action.

        Args:
            deterministic: Use ``mode()`` when true. Otherwise use ``sample()``.

        Returns:
            Box actions with shape ``[batch, action_width]``.
        """
        return self.mode() if deterministic else self.sample()

    def actions_from_params(
        self,
        market_latent: torch.Tensor,
        log_std: torch.Tensor,
        trade_setup_logits: torch.Tensor,
        masks: dict[str, torch.Tensor] | None = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Bind the hierarchical parameters, then sample or take the mode.

        Side effect: rebinds this object's distribution state through ``proba_distribution``.

        Args:
            market_latent: Market-only actor latent.
            log_std: Log standard deviation for the continuous execution coordinates.
            trade_setup_logits: Unmasked logits for the primary setup choice.
            masks: Eligibility masks keyed by the setup coordinate.
            deterministic: Take the mode when true. Otherwise sample.

        Returns:
            Box actions with shape ``[batch, action_width]``.
        """
        self.proba_distribution(market_latent, log_std, trade_setup_logits, masks=masks)
        return self.get_actions(deterministic)

    def log_prob_from_params(
        self,
        market_latent: torch.Tensor,
        log_std: torch.Tensor,
        trade_setup_logits: torch.Tensor,
        masks: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a sampled hierarchical action and its joint log probability.

        Side effect: rebinds this object's distribution state through ``actions_from_params``.

        Args:
            market_latent: Market-only actor latent.
            log_std: Log standard deviation for the continuous execution coordinates.
            trade_setup_logits: Unmasked logits for the primary setup choice.
            masks: Eligibility masks keyed by the setup coordinate.

        Returns:
            Tuple of the sampled Box actions and their joint log probabilities, ``[batch]``.
        """
        actions = self.actions_from_params(market_latent, log_std, trade_setup_logits, masks=masks)
        return actions, self.log_prob(actions)

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        """Evaluate setup and conditional execution log probabilities.

        Side effect: rebinds ``self.categorical`` for the setup ids implied by ``actions``.
        Rows whose setup is the no-trade id contribute only the setup log probability.

        Args:
            actions: Batched Box-encoded actions in configured coordinate order.

        Returns:
            One joint hierarchical log probability per batch row.

        Raises:
            RuntimeError: If ``proba_distribution`` has not been called.
        """
        if self.trade_setup is None:
            raise RuntimeError("call proba_distribution before evaluating actions")
        classes = self._class_ids(actions)
        trade_setup_ids = classes[self.setup_coordinate]
        normal, categorical = self._selected_distributions(trade_setup_ids)
        continuous_index = self.actor.continuous_index_tensor(actions)
        setup_log_prob = cast(
            torch.Tensor,
            self.trade_setup.log_prob(trade_setup_ids),  # type: ignore[no-untyped-call]
        )
        active = trade_setup_ids != NO_TRADE_ID
        cont_actions = torch.where(
            active.unsqueeze(1),
            actions.index_select(1, continuous_index),
            torch.zeros(
                (actions.shape[0], continuous_index.numel()),
                device=actions.device,
                dtype=actions.dtype,
            ),
        )
        execution_log_prob = cast(
            torch.Tensor,
            normal.log_prob(cont_actions),  # type: ignore[no-untyped-call]
        ).sum(dim=1)
        for name, dist in categorical.items():
            execution_log_prob = execution_log_prob + cast(
                torch.Tensor,
                dist.log_prob(classes[name]),  # type: ignore[no-untyped-call]
            )
        return setup_log_prob + torch.where(active, execution_log_prob, 0.0)

    def trade_setup_entropy(self) -> torch.Tensor:
        """Return the entropy of the masked primary setup distribution.

        Returns:
            Entropy per batch row.

        Raises:
            RuntimeError: If ``proba_distribution`` has not been called.
        """
        if self.trade_setup is None:
            raise RuntimeError("call proba_distribution before evaluating entropy")
        return cast(
            torch.Tensor,
            self.trade_setup.entropy(),  # type: ignore[no-untyped-call]
        )

    def trade_setup_probabilities(self) -> torch.Tensor:
        """Return the masked primary setup probabilities for the current batch.

        Returns:
            Probability tensor over eligible setup categories, ``[batch, n_setup_categories]``.

        Raises:
            RuntimeError: If ``proba_distribution`` has not been called.
        """
        if self.trade_setup is None:
            raise RuntimeError("call proba_distribution before reading setup probabilities")
        return self.trade_setup.probs

    def categorical_coordinate_entropy(self, name: str) -> torch.Tensor | None:
        """Return the entropy of one conditional categorical coordinate.

        The entropy is taken over the categorical distribution bound by the most recent
        ``sample``, ``mode``, or ``log_prob`` call, which selects the setup ids it conditions on.

        Args:
            name: Conditional categorical action-coordinate name.

        Returns:
            Per-batch entropy, or ``None`` if the coordinate is not categorical.
        """
        distribution = self.categorical.get(name)
        if distribution is None:
            return None
        return cast(torch.Tensor, distribution.entropy())  # type: ignore[no-untyped-call]

    def entropy(self) -> torch.Tensor:
        """Exact entropy of the hierarchical policy via the chain rule.

        Computes setup entropy plus the setup-probability-weighted conditional entropy of the
        active categories, summed over every setup category.

        Returns:
            Entropy per batch row, shape ``[batch]``.

        Raises:
            RuntimeError: If ``proba_distribution`` has not been called.
        """
        if (
            self.trade_setup is None
            or self.market_latent is None
            or self.log_std is None
            or self.mask is None
        ):
            raise RuntimeError("call proba_distribution before evaluating entropy")
        batch = self.market_latent.shape[0]
        # Fixed shape over every (row, category) pair: masked categories carry exactly zero
        # probability, and the form stays capturable in a CUDA graph.
        width = int(self.mask.shape[1])
        row_ids = torch.arange(batch, device=self.market_latent.device).repeat_interleave(width)
        trade_setup_ids = torch.arange(width, device=self.market_latent.device).repeat(batch)
        means, logits = self.actor.execution(self.market_latent[row_ids], trade_setup_ids)
        normal = _normal_distribution(means, self.log_std.exp().expand_as(means))
        conditional = cast(torch.Tensor, normal.entropy()).sum(dim=1)  # type: ignore[no-untyped-call]
        for values in logits.values():
            dist = _categorical_distribution(values)
            conditional = conditional + cast(
                torch.Tensor,
                dist.entropy(),  # type: ignore[no-untyped-call]
            )
        active = trade_setup_ids != NO_TRADE_ID
        conditional_weight = (
            self.trade_setup.probs[row_ids, trade_setup_ids]
            * conditional
            * active.to(dtype=conditional.dtype)
        )
        conditional_by_row = conditional_weight.reshape(batch, width).sum(dim=1)
        return self.trade_setup_entropy() + conditional_by_row


class TradeSetupConditionedClampedStdMultiInputPolicy(HybridClampedStdMultiInputPolicy):
    """PPO policy with a market-only trade_setup head and trade_setup-conditioned execution."""

    def __init__(
        self,
        *args: Any,
        trade_setup_embedding_dim: int = 32,
        trade_setup_execution_hidden_dim: int = 128,
        **kwargs: Any,
    ) -> None:
        """Store the conditioned-actor sizes, then build the parent policy.

        Args:
            *args: Positional arguments forwarded to ``HybridClampedStdMultiInputPolicy``.
            trade_setup_embedding_dim: Width of the learned setup embedding.
            trade_setup_execution_hidden_dim: Width of the conditioned execution hidden layers.
            **kwargs: Keyword arguments forwarded to ``HybridClampedStdMultiInputPolicy``.
        """
        self.trade_setup_embedding_dim = int(trade_setup_embedding_dim)
        self.trade_setup_execution_hidden_dim = int(trade_setup_execution_hidden_dim)
        self.conditioned_actor: TradeSetupConditionedActorHeads | None = None
        self.conditioned_distribution: TradeSetupConditionedHybridBoxDistribution | None = None
        super().__init__(*args, **kwargs)

    def validate_rollout_masks(self, observations: dict[str, torch.Tensor]) -> None:
        """Run the trade_setup eligibility checks once over a flattened rollout.

        Unlike the parent method, this does not check the policy's setup coordinate. It reads
        the mask key directly and checks it against the setup logits width.

        Args:
            observations: Flattened rollout observations, one row per transition.

        Raises:
            KeyError: If ``observations`` lacks the configured trade-setup mask key.
            ValueError: If any row of the trade_setup mask is non-finite or has no eligible
                category.
        """
        mask_values = observations[self.trade_setup_mask_key]
        logits_layer = cast(nn.Linear, self.action_net.trade_setup_logits)
        width = int(logits_layer.out_features)
        _eligibility_mask(mask_values, (int(mask_values.shape[0]), width), "setup")

    def _build(self, lr_schedule: Any) -> None:
        """Replace the action head with the setup-conditioned actor, and build the rest as usual.

        Calls the grandparent ``_build`` on purpose. That skips the parent's flat hybrid action
        head, which would otherwise be built and then discarded.

        Side effects: the same optimizer changes as ``HybridClampedStdMultiInputPolicy._build``.
        Also sets ``conditioned_actor`` and ``conditioned_distribution``.

        Args:
            lr_schedule: Learning-rate schedule, called with ``1`` for the new parameter group.

        Raises:
            ValueError: If the action space is not one-dimensional, or its width differs from
                the number of hybrid coordinates.
        """
        super(HybridClampedStdMultiInputPolicy, self)._build(lr_schedule)
        action_shape = getattr(self.action_space, "shape", None)
        if action_shape is None or len(action_shape) != 1:
            raise ValueError(
                "trade_setup-conditioned PPO requires a one-dimensional Box action space"
            )
        if len(self.hybrid_action_coordinates) != int(action_shape[0]):
            raise ValueError("hybrid coordinate count differs from action-space width")
        old_parameters = set(self.action_net.parameters()) | {self.log_std}
        actor_heads = TradeSetupConditionedActorHeads(
            self.mlp_extractor.latent_dim_pi,
            self.hybrid_action_coordinates,
            self.hybrid_thresholds,
            self.trade_setup_embedding_dim,
            self.trade_setup_execution_hidden_dim,
        )
        actor_heads.bound_mean = self.bound_action_mean
        self.action_net = actor_heads
        self.conditioned_actor = actor_heads
        self.log_std = nn.Parameter(
            torch.full(
                (len(actor_heads.continuous_indices),), float(self.log_std_init), device=self.device
            )
        )
        base_group = (
            {k: v for k, v in self.optimizer.param_groups[0].items() if k != "params"}
            if self.optimizer.param_groups
            else {}
        )
        for group in self.optimizer.param_groups:
            group["params"] = [p for p in group["params"] if p not in old_parameters]
        self.optimizer.add_param_group(
            {
                **base_group,
                "params": list(self.action_net.parameters()) + [self.log_std],
                "lr": lr_schedule(1),
            }
        )
        self.conditioned_distribution = TradeSetupConditionedHybridBoxDistribution(
            actor_heads, int(action_shape[0])
        )

    def _get_action_dist_from_latent(
        self, latent_pi: torch.Tensor
    ) -> TradeSetupConditionedHybridBoxDistribution:
        """Bind the conditioned distribution to the actor latent and record setup diagnostics.

        Side effects: clips ``log_std`` in place. Sets ``last_trade_setup_entropy`` and
        ``last_trade_setup_probabilities`` to detached tensors.

        Args:
            latent_pi: Market-only actor latent.

        Returns:
            The conditioned distribution, bound to this latent and the current setup mask.

        Raises:
            RuntimeError: If the policy has not been built.
        """
        clip_policy_log_std(self, self.log_std_min, self.log_std_max)
        if self.conditioned_actor is None or self.conditioned_distribution is None:
            raise RuntimeError("trade_setup-conditioned policy was not built")
        trade_setup_logits = self.conditioned_actor.trade_setup(latent_pi)
        distribution = self.conditioned_distribution.proba_distribution(
            latent_pi, self.log_std, trade_setup_logits, masks=self._distribution_masks
        )
        self.last_trade_setup_entropy = distribution.trade_setup_entropy().detach()
        self.last_trade_setup_probabilities = distribution.trade_setup_probabilities().detach()
        return distribution

    def _get_constructor_parameters(self) -> dict[str, Any]:
        """Return the constructor arguments needed to rebuild this policy, for SB3 save and load.

        Returns:
            Mapping of constructor keyword names to values. Includes the trade-setup mask key
            and the conditioned-actor sizes, in addition to the hybrid parameters.
        """
        data = super(HybridClampedStdMultiInputPolicy, self)._get_constructor_parameters()
        data.update(
            hybrid_action_coordinates=self.hybrid_action_coordinates,
            sl_mode_defer_threshold=self.hybrid_thresholds["sl_mode"],
            tp_mode_defer_threshold=self.hybrid_thresholds["tp_mode"],
        )
        data.update(
            trade_setup_mask_key=self.trade_setup_mask_key,
            trade_setup_embedding_dim=self.trade_setup_embedding_dim,
            trade_setup_execution_hidden_dim=self.trade_setup_execution_hidden_dim,
        )
        return data


# Checkpoint state dictionaries use the stable ``trade_setup_*`` parameter names.
__all__ = [
    "HybridActorHeads",
    "HybridBoxDistribution",
    "HybridClampedStdMultiInputPolicy",
    "TradeSetupConditionedActorHeads",
    "TradeSetupConditionedHybridBoxDistribution",
    "TradeSetupConditionedClampedStdMultiInputPolicy",
]
