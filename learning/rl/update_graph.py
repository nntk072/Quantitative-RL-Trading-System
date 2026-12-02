"""CUDA-graph replay of one PPO minibatch (forward, loss, backward, clip) for the trade-setup policy.

The optimizer step stays eager, so Adam state and step counts are untouched by capture. The
update loop follows SB3's ``PPO.train`` order and logging, without early stopping.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import chain
from typing import Any

import numpy as np
import torch
from stable_baselines3.common.utils import explained_variance
from torch.nn import functional as F

from learning.rl.hybrid import distribution_validation_off, masks_prevalidated

_WARMUP_ITERATIONS = 3


class _StepGraph:
    """Static buffers and the captured minibatch step for one minibatch shape."""

    def __init__(
        self,
        model: Any,
        sample: Any,
        *,
        rollout_tensors: dict[str, torch.Tensor] | None = None,
        batch_size: int | None = None,
    ) -> None:
        """Allocate static buffers from one minibatch or full rollout and capture the step.

        Args:
            model: PPO model whose policy is stepped.
            sample: Minibatch whose shapes the captured step is fixed to.
            rollout_tensors: Optional full staged rollout tensors for in-graph indexing.
            batch_size: Minibatch size when ``rollout_tensors`` is provided.
        """
        self.model = model
        device = model.policy.device
        self._indexed_mode = rollout_tensors is not None
        if rollout_tensors is not None:
            if batch_size is None:
                raise ValueError("batch_size is required for indexed CUDA graph capture")
            self.rollout_obs = {
                key.removeprefix("observation:"): value.clone()
                for key, value in rollout_tensors.items()
                if key.startswith("observation:")
            }
            self.rollout_actions = rollout_tensors["actions"].clone()
            self.rollout_old_log_prob = rollout_tensors["log_probs"].flatten().clone()
            self.rollout_advantages = rollout_tensors["advantages"].flatten().clone()
            self.rollout_returns = rollout_tensors["returns"].flatten().clone()
            self.batch_indices = torch.arange(batch_size, dtype=torch.long, device=device)
            self.obs = {}
            self.actions = self.rollout_actions[:batch_size]
            self.old_log_prob = self.rollout_old_log_prob[:batch_size]
            self.advantages = self.rollout_advantages[:batch_size]
            self.returns = self.rollout_returns[:batch_size]
        else:
            self.obs = {key: value.clone() for key, value in sample.observations.items()}
            self.actions = sample.actions.clone()
            self.old_log_prob = sample.old_log_prob.clone()
            self.advantages = sample.advantages.clone()
            self.returns = sample.returns.clone()
        self.clip = torch.zeros((), device=device)
        self.stats = torch.zeros(4, device=device)
        self.stats_total = torch.zeros(4, device=device)
        self.kl = torch.zeros((), device=device)
        self.kl_epoch = torch.zeros((), device=device)
        self.loss = torch.zeros((), device=device)
        self.bad = torch.zeros((), dtype=torch.bool, device=device)
        optimizer = model.policy.optimizer
        self._capturable_optimizer = bool(
            optimizer.param_groups
            and all(bool(group.get("capturable", False)) for group in optimizer.param_groups)
        )
        saved_lrs: list[float] = []
        if self._capturable_optimizer:
            for group in optimizer.param_groups:
                lr_val = group["lr"]
                saved_lr = (
                    float(lr_val.item()) if isinstance(lr_val, torch.Tensor) else float(lr_val)
                )
                saved_lrs.append(saved_lr)
                if not isinstance(lr_val, torch.Tensor):
                    group["lr"] = torch.zeros((), dtype=torch.float32, device=device)
                else:
                    lr_val.zero_()
        for parameter in model.policy.parameters():
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
        side = torch.cuda.Stream()  # type: ignore[no-untyped-call]
        side.wait_stream(torch.cuda.current_stream())
        with distribution_validation_off(), masks_prevalidated():
            with torch.cuda.stream(side):
                for _ in range(_WARMUP_ITERATIONS):
                    self._step()
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            # Warm-up autograd nodes still point at the side stream; redirect them to the capture stream.
            # Present in the CUDA torch build; absent in the ROCm build used on MI210.
            _set_stale_capture = getattr(
                torch.autograd.graph, "set_override_stale_capture_stream", None
            )
            if _set_stale_capture is not None:
                _set_stale_capture(True)
            try:
                with torch.cuda.graph(self.graph, capture_error_mode="thread_local"):
                    self._step()
            finally:
                if _set_stale_capture is not None:
                    _set_stale_capture(False)
        torch.cuda.synchronize()
        if self._capturable_optimizer:
            for group, saved_lr in zip(optimizer.param_groups, saved_lrs, strict=True):
                group["lr"].fill_(saved_lr)
            for slot in optimizer.state.values():
                if isinstance(slot, dict):
                    for tensor in slot.values():
                        if isinstance(tensor, torch.Tensor):
                            tensor.zero_()
        # Warm-up and capture ran the Python side effects once; undo them.
        model.policy.reset_mode_prior_stats()
        self.bad.zero_()
        self.stats_total.zero_()
        self.kl_epoch.zero_()

    def _step(self) -> None:
        """Forward, loss, backward, and gradient clip into the static buffers."""
        model = self.model
        policy = model.policy
        if getattr(self, "_indexed_mode", False):
            obs = {
                key: torch.index_select(tensor, 0, self.batch_indices)
                for key, tensor in self.rollout_obs.items()
            }
            actions = torch.index_select(self.rollout_actions, 0, self.batch_indices)
            old_log_prob = torch.index_select(self.rollout_old_log_prob, 0, self.batch_indices)
            advantages = torch.index_select(self.rollout_advantages, 0, self.batch_indices)
            returns = torch.index_select(self.rollout_returns, 0, self.batch_indices)
        else:
            obs = self.obs
            actions = self.actions
            old_log_prob = self.old_log_prob
            advantages = self.advantages
            returns = self.returns
        values, log_prob, entropy = policy.evaluate_actions(obs, actions)
        values = values.flatten()
        if model.normalize_advantage and advantages.shape[0] > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        ratio = torch.exp(log_prob - old_log_prob)
        clip = self.clip
        policy_loss_1 = advantages * ratio
        policy_loss_2 = advantages * torch.clamp(ratio, 1 - clip, 1 + clip)
        policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()
        clip_fraction = torch.mean((torch.abs(ratio - 1) > clip).float())
        value_loss = F.mse_loss(returns, values)
        entropy_loss = -torch.mean(-log_prob) if entropy is None else -torch.mean(entropy)
        loss = policy_loss + model.ent_coef * entropy_loss + model.vf_coef * value_loss
        with torch.no_grad():
            log_ratio = log_prob - old_log_prob
            approx_kl = torch.mean((torch.exp(log_ratio) - 1) - log_ratio)
        policy.optimizer.zero_grad(set_to_none=False)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), model.max_grad_norm)
        if self._capturable_optimizer:
            policy.optimizer.step()
        self.stats.copy_(
            torch.stack(
                (
                    policy_loss.detach(),
                    value_loss.detach(),
                    entropy_loss.detach(),
                    clip_fraction.detach(),
                )
            )
        )
        self.kl.copy_(approx_kl.detach())
        self.loss.copy_(loss.detach())
        self.bad.logical_or_(~torch.isfinite(loss.detach()))
        if getattr(self, "_indexed_mode", False):
            self.stats_total.add_(self.stats)
            self.kl_epoch.add_(self.kl)

    def load_rollout(self, rollout_tensors: dict[str, torch.Tensor]) -> None:
        """Copy one full staged rollout into the fixed-address GPU rollout buffers.

        Args:
            rollout_tensors: Staged rollout dictionary from ``DeviceDictRolloutBuffer``.
        """
        for key, dst in self.rollout_obs.items():
            dst.copy_(rollout_tensors[f"observation:{key}"])
        self.rollout_actions.copy_(rollout_tensors["actions"])
        self.rollout_old_log_prob.copy_(rollout_tensors["log_probs"].flatten())
        self.rollout_advantages.copy_(rollout_tensors["advantages"].flatten())
        self.rollout_returns.copy_(rollout_tensors["returns"].flatten())

    def run_indexed(self, batch_indices_gpu: torch.Tensor) -> None:
        """Copy one minibatch index vector in and replay the captured indexed step.

        Args:
            batch_indices_gpu: 1D ``int64`` device tensor of minibatch row indices.
        """
        self.batch_indices.copy_(batch_indices_gpu)
        self.graph.replay()
        if not getattr(self, "_capturable_optimizer", False):
            self.model.policy.optimizer.step()

    def run(self, sample: Any, stats_total: torch.Tensor, kl_epoch: torch.Tensor) -> None:
        """Copy one minibatch in, replay the captured step, then step the optimizer eagerly.

        Args:
            sample: Minibatch from the rollout buffer.
            stats_total: Device accumulator for the four logged minibatch statistics.
            kl_epoch: Device accumulator for approximate KL over the current epoch.
        """
        for key, value in sample.observations.items():
            self.obs[key].copy_(value)
        self.actions.copy_(sample.actions)
        self.old_log_prob.copy_(sample.old_log_prob)
        self.advantages.copy_(sample.advantages)
        self.returns.copy_(sample.returns)
        self.graph.replay()
        if not getattr(self, "_capturable_optimizer", False):
            self.model.policy.optimizer.step()
        stats_total.add_(self.stats)
        kl_epoch.add_(self.kl)


def _graph_supported(model: Any) -> bool:
    """Return whether the captured update applies to this model.

    Args:
        model: PPO model about to train.

    Returns:
        True for the trade-setup policy on CUDA with no value clipping or early stopping.
    """
    policy = model.policy
    return (
        getattr(model, "target_kl", None) is None
        and getattr(model, "clip_range_vf", None) is None
        and hasattr(policy, "validate_rollout_masks")
        and policy.device.type == "cuda"
    )


def _graphed_train(model: Any, original_train: Callable[[], None], state: dict[str, Any]) -> None:
    """Train one PPO update with the minibatch step captured in a CUDA graph.

    Args:
        model: PPO model whose rollout buffer is full.
        original_train: SB3 train method, used when the update is not supported.
        state: Per-model cache holding the captured step.
    """
    buffer = model.rollout_buffer
    batch_size = int(model.batch_size)
    sample_count = int(buffer.buffer_size * buffer.n_envs)
    if not _graph_supported(model) or sample_count % batch_size != 0:
        original_train()
        return
    policy = model.policy
    policy.set_training_mode(True)
    param_groups = getattr(policy.optimizer, "param_groups", None)
    if (
        isinstance(param_groups, list)
        and param_groups
        and isinstance(param_groups[0].get("lr"), torch.Tensor)
    ):
        new_lr = float(model.lr_schedule(model._current_progress_remaining))
        for group in param_groups:
            group["lr"].fill_(new_lr)
        model.logger.record("train/learning_rate", new_lr)
    else:
        model._update_learning_rate(policy.optimizer)
    clip_range = model.clip_range(model._current_progress_remaining)

    batches_per_epoch = sample_count // batch_size
    mask_key = policy.trade_setup_mask_key
    if hasattr(buffer, "stage_to_device"):
        rollout_tensors = buffer.stage_to_device()
        policy.validate_rollout_masks({mask_key: rollout_tensors[f"observation:{mask_key}"]})
        if "indexed_graph" not in state:
            state["indexed_graph"] = _StepGraph(
                model, None, rollout_tensors=rollout_tensors, batch_size=batch_size
            )
        else:
            state["indexed_graph"].load_rollout(rollout_tensors)
        graph: _StepGraph = state["indexed_graph"]
        graph.clip.fill_(float(clip_range))
        graph.stats_total.zero_()
        perms = np.stack(
            [np.random.permutation(sample_count) for _ in range(model.n_epochs)]
        ).reshape(model.n_epochs, batches_per_epoch, batch_size)
        all_idx_gpu = torch.as_tensor(perms, dtype=torch.long, device=policy.device)
        for epoch in range(model.n_epochs):
            graph.kl_epoch.zero_()
            for mb in range(batches_per_epoch):
                graph.run_indexed(all_idx_gpu[epoch, mb])
            model._n_updates += 1
        stats_total = graph.stats_total
        kl_last_epoch = graph.kl_epoch
    else:
        # Epoch 0 draws its permutation on the first next(); the first sample also stages the rollout.
        minibatches = buffer.get(batch_size)
        first = next(minibatches)
        policy.validate_rollout_masks({mask_key: buffer._device_rollout[f"observation:{mask_key}"]})
        if "graph" not in state:
            state["graph"] = _StepGraph(model, first)
        graph = state["graph"]
        graph.clip.fill_(float(clip_range))

        stats_total = torch.zeros(4, device=policy.device)
        kl_last_epoch = torch.zeros((), device=policy.device)
        for epoch in range(model.n_epochs):
            kl_last_epoch.zero_()
            epoch_samples = chain([first], minibatches) if epoch == 0 else buffer.get(batch_size)
            for sample in epoch_samples:
                graph.run(sample, stats_total, kl_last_epoch)
            model._n_updates += 1

    if bool(graph.bad.item()):
        raise ValueError("non-finite PPO loss during graphed update")
    means = (stats_total / float(model.n_epochs * batches_per_epoch)).tolist()
    logger = model.logger
    logger.record("train/entropy_loss", means[2])
    logger.record("train/policy_gradient_loss", means[0])
    logger.record("train/value_loss", means[1])
    logger.record("train/approx_kl", float(kl_last_epoch.item()) / batches_per_epoch)
    logger.record("train/clip_fraction", means[3])
    logger.record("train/loss", float(graph.loss.item()))
    explained_var = explained_variance(buffer.values.flatten(), buffer.returns.flatten())
    logger.record("train/explained_variance", explained_var)
    if hasattr(policy, "log_std"):
        logger.record("train/std", float(torch.exp(policy.log_std).mean().item()))
    logger.record("train/n_updates", model._n_updates, exclude="tensorboard")
    logger.record("train/clip_range", clip_range)


def install_graphed_update(model: Any) -> None:
    """Route ``model.train`` through the captured minibatch step when the model supports it.

    Args:
        model: PPO model to patch in place.
    """
    original_train = model.train
    state: dict[str, Any] = {}

    def _train() -> None:
        """Run the captured update, or the original SB3 update when unsupported."""
        _graphed_train(model, original_train, state)

    model.train = _train


__all__ = ["install_graphed_update"]
