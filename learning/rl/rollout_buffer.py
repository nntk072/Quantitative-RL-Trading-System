"""One-copy insert into SB3's dict rollout buffer.

SB3's ``DictRolloutBuffer.add`` does ``np.array(obs)`` and then assigns that
temporary into the buffer slot. Both steps copy the window. The parent does
this on every collect step, after the workers have already returned.
"""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.buffers import DictRolloutBuffer
from stable_baselines3.common.type_aliases import DictRolloutBufferSamples


def install_single_copy_add(buffer: Any) -> None:
    """Replace ``buffer.add`` so each observation is copied once.

    Args:
        buffer: Buffer used by the operation described above.
    """
    if getattr(buffer, "_single_copy_add", False):
        return
    if not isinstance(getattr(buffer, "observations", None), dict):
        return
    buffer.add = _single_copy_add.__get__(buffer, type(buffer))
    buffer._single_copy_add = True


def install_pinned_rollout_obs(model: Any) -> None:
    """Use pinned host staging and non-blocking H2D copies during ``collect_rollouts``.

    Args:
        model: PPO model whose ``collect_rollouts`` method is wrapped on CUDA.
    """
    if getattr(model, "_pinned_rollout_obs", False):
        return
    device = getattr(model, "device", None)
    if device is None or torch.device(device).type != "cuda":
        return
    try:
        import stable_baselines3.common.on_policy_algorithm as opa
    except ImportError:
        return

    original_collect = model.collect_rollouts
    original_obs_as_tensor = opa.obs_as_tensor  # type: ignore[attr-defined]
    pinned_pool: dict[str, torch.Tensor] = {}
    device_pool: dict[str, torch.Tensor] = {}

    def _pinned_obs_as_tensor(obs: Any, target_device: Any) -> Any:
        """Copy NumPy observation dicts to CUDA via persistent pinned host buffers.

        Args:
            obs: Observation array or dict of observation arrays.
            target_device: Target PyTorch device.

        Returns:
            Device tensor or dict of device tensors.
        """
        if not isinstance(obs, dict):
            return original_obs_as_tensor(obs, target_device)
        dev = (
            target_device
            if isinstance(target_device, torch.device)
            else torch.device(target_device)
        )
        if dev.type != "cuda":
            return original_obs_as_tensor(obs, target_device)
        out: dict[str, torch.Tensor] = {}
        for key, arr in obs.items():
            np_arr = np.asarray(arr)
            src_dtype = torch.from_numpy(np_arr[:0]).dtype
            pinned = pinned_pool.get(key)
            if (
                pinned is None
                or tuple(pinned.shape) != tuple(np_arr.shape)
                or pinned.dtype != src_dtype
            ):
                pinned = torch.empty(np_arr.shape, dtype=src_dtype, pin_memory=True)
                pinned_pool[key] = pinned
            np.copyto(pinned.numpy(), np_arr)
            dst = device_pool.get(key)
            if dst is None or tuple(dst.shape) != tuple(np_arr.shape) or dst.dtype != src_dtype:
                dst = torch.empty(np_arr.shape, dtype=src_dtype, device=dev)
                device_pool[key] = dst
            dst.copy_(pinned, non_blocking=True)
            out[key] = dst
        return out

    def _collect_with_pinned_obs(*args: Any, **kwargs: Any) -> Any:
        """Collect rollouts with pinned async observation transfers enabled.

        Args:
            *args: Positional arguments forwarded to ``collect_rollouts``.
            **kwargs: Keyword arguments forwarded to ``collect_rollouts``.

        Returns:
            Result returned by ``collect_rollouts``.
        """
        opa.obs_as_tensor = _pinned_obs_as_tensor  # type: ignore[attr-defined,assignment]
        try:
            return original_collect(*args, **kwargs)
        finally:
            opa.obs_as_tensor = original_obs_as_tensor  # type: ignore[attr-defined]

    model.collect_rollouts = _collect_with_pinned_obs
    model._pinned_rollout_obs = True


def _single_copy_add(
    self: Any,
    obs: dict[str, np.ndarray[Any, Any]],
    action: np.ndarray[Any, Any],
    reward: np.ndarray[Any, Any],
    episode_start: np.ndarray[Any, Any],
    value: Any,
    log_prob: Any,
) -> None:
    """Process copy add.

    Args:
        self: Rollout buffer whose storage is updated.
        obs: Key-value data used for the obs.
        action: Action to apply to the current state.
        reward: Reward used by the operation described above.
        episode_start: Episode start used by the operation described above.
        value: Value to process.
        log_prob: Log prob used by the operation described above.
    """
    if len(log_prob.shape) == 0:
        log_prob = log_prob.reshape(-1, 1)

    for key in self.observations:
        src = obs[key]
        if isinstance(self.observation_space.spaces[key], spaces.Discrete):
            src = np.reshape(src, (self.n_envs,) + self.obs_shape[key])
        dst = self.observations[key][self.pos]
        if src.shape != dst.shape or src.dtype != dst.dtype:
            src = np.array(src, copy=True, dtype=dst.dtype).reshape(dst.shape)
        np.copyto(dst, src)

    action = np.reshape(action, (self.n_envs, self.action_dim))
    self.actions[self.pos] = np.array(action)
    self.rewards[self.pos] = np.array(reward)
    self.episode_starts[self.pos] = np.array(episode_start)
    self.values[self.pos] = value.clone().cpu().numpy().flatten()
    self.log_probs[self.pos] = log_prob.clone().cpu().numpy()
    self.pos += 1
    if self.pos == self.buffer_size:
        self.full = True


class DeviceDictRolloutBuffer(DictRolloutBuffer):
    """Keep a flattened PPO rollout on the learner device during updates.

    Collection remains backed by the normal NumPy buffer. On the first
    ``get`` call after collection, this class stages each complete array once
    on ``self.device``. Minibatches then use device-side indexing across every
    PPO epoch. NumPy still generates the permutation so its sampling sequence
    matches ``DictRolloutBuffer``.
    """

    def reset(self) -> None:
        """Discard staged device tensors before resetting the NumPy rollout."""
        self._device_rollout: dict[str, torch.Tensor] = {}
        super().reset()

    def _stage_array_to_device(
        self,
        cache_key: str,
        array: np.ndarray[Any, Any],
        *,
        target_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Copy one NumPy array to ``self.device`` using pinned async staging on CUDA.

        Args:
            cache_key: Stable key identifying the staged tensor slot.
            array: Source NumPy array to transfer.
            target_dtype: Optional target dtype on the destination device.

        Returns:
            Staged tensor on ``self.device``.
        """
        if self.device.type != "cuda":
            tensor = torch.as_tensor(array, device=self.device)
            return tensor.to(dtype=target_dtype) if target_dtype is not None else tensor

        pinned_pool: dict[str, torch.Tensor] | None = getattr(self, "_pinned_host", None)
        if pinned_pool is None:
            pinned_pool = {}
            self._pinned_host = pinned_pool
        dev_pool: dict[str, torch.Tensor] | None = getattr(self, "_persistent_device_pool", None)
        if dev_pool is None:
            dev_pool = {}
            self._persistent_device_pool = dev_pool

        src_torch_dtype = torch.from_numpy(array[:0]).dtype
        pinned = pinned_pool.get(cache_key)
        if (
            pinned is None
            or tuple(pinned.shape) != tuple(array.shape)
            or pinned.dtype != src_torch_dtype
        ):
            pinned = torch.empty(array.shape, dtype=src_torch_dtype, pin_memory=True)
            pinned_pool[cache_key] = pinned
        np.copyto(pinned.numpy(), array)

        dst_dtype = src_torch_dtype if target_dtype is None else target_dtype
        dst = dev_pool.get(cache_key)
        if dst is None or tuple(dst.shape) != tuple(array.shape) or dst.dtype != dst_dtype:
            dst = torch.empty(array.shape, dtype=dst_dtype, device=self.device)
            dev_pool[cache_key] = dst
        dst.copy_(pinned, non_blocking=True)
        return dst

    def stage_to_device(self) -> dict[str, torch.Tensor]:
        """Flatten and stage the complete rollout onto ``self.device`` once.

        Returns:
            Mapping of staged device tensors keyed by observation and rollout field.
        """
        assert self.full, ""
        if self.generator_ready and self._device_rollout:
            return self._device_rollout
        use_bf16_seq = getattr(self, "_autocast_dtype", None) == torch.bfloat16
        for key, observations in self.observations.items():
            flattened = self.swap_and_flatten(observations)
            seq_dtype = (
                torch.bfloat16
                if use_bf16_seq and (key == "seq" or key.startswith("seq_"))
                else None
            )
            self._device_rollout[f"observation:{key}"] = self._stage_array_to_device(
                f"observation:{key}", flattened, target_dtype=seq_dtype
            )
            self.observations[key] = flattened

        for name in ("actions", "values", "log_probs", "advantages", "returns"):
            flattened = self.swap_and_flatten(getattr(self, name))
            if name == "actions":
                flattened = flattened.astype(np.float32, copy=False)
            self._device_rollout[name] = self._stage_array_to_device(name, flattened)
            setattr(self, name, flattened)
        self.generator_ready = True
        return self._device_rollout

    def get(self, batch_size: int | None = None) -> Generator[DictRolloutBufferSamples, None, None]:  # type: ignore[override]
        """Yield shuffled PPO minibatches from the staged device-side rollout.

        Args:
            batch_size: Transitions per batch; defaults to the full rollout.

        Yields:
            Dict observations and PPO targets indexed on the learner device.
            The value managed within the operation's context.
        """
        assert self.full, ""
        sample_count = self.buffer_size * self.n_envs
        indices = np.random.permutation(sample_count)

        if not self.generator_ready:
            self.stage_to_device()

        if batch_size is None:
            batch_size = sample_count
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        for start_idx in range(0, sample_count, batch_size):
            batch_indices = torch.as_tensor(
                indices[start_idx : start_idx + batch_size],
                dtype=torch.long,
                device=self.device,
            )
            yield DictRolloutBufferSamples(
                observations={
                    key: self._device_rollout[f"observation:{key}"].index_select(0, batch_indices)
                    for key in self.observations
                },
                actions=self._device_rollout["actions"].index_select(0, batch_indices),
                old_values=self._device_rollout["values"].index_select(0, batch_indices).flatten(),
                old_log_prob=self._device_rollout["log_probs"]
                .index_select(0, batch_indices)
                .flatten(),
                advantages=self._device_rollout["advantages"]
                .index_select(0, batch_indices)
                .flatten(),
                returns=self._device_rollout["returns"].index_select(0, batch_indices).flatten(),
            )


def install_single_copy_replay_add(buffer: Any) -> None:
    """Replace a dict replay buffer's ``add`` so each observation is copied once (SAC path).

    SB3's ``DictReplayBuffer.add`` copies each observation twice: once into a temporary with
    ``np.array`` and once into the slot. This version writes straight into the slot with
    ``np.copyto``. Everything else matches SB3, including the timeout flags and the wrap-around.

    Args:
        buffer: A ``DictReplayBuffer``; other buffers are left unchanged.
    """
    if getattr(buffer, "_single_copy_replay_add", False):
        return
    if not isinstance(getattr(buffer, "observations", None), dict):
        return
    buffer.add = _single_copy_replay_add.__get__(buffer, type(buffer))
    buffer._single_copy_replay_add = True


def _single_copy_replay_add(
    self: Any,
    obs: dict[str, np.ndarray[Any, Any]],
    next_obs: dict[str, np.ndarray[Any, Any]],
    action: np.ndarray[Any, Any],
    reward: np.ndarray[Any, Any],
    done: np.ndarray[Any, Any],
    infos: list[dict[str, Any]],
) -> None:
    """Store one transition of every environment in the replay buffer, copying each array once.

    Args:
        self: Replay buffer whose storage is updated.
        obs: Observations of the current step, keyed by observation name.
        next_obs: Observations after the step, keyed by observation name.
        action: Actions taken, one row per environment.
        reward: Rewards, one per environment.
        done: Termination flags, one per environment.
        infos: Per-environment info dictionaries, read for the time-limit flag.
    """
    for key in self.observations:
        src = obs[key]
        if isinstance(self.observation_space.spaces[key], spaces.Discrete):
            src = np.reshape(src, (self.n_envs,) + self.obs_shape[key])
        dst = self.observations[key][self.pos]
        if src.shape != dst.shape or src.dtype != dst.dtype:
            src = np.array(src, copy=True, dtype=dst.dtype).reshape(dst.shape)
        np.copyto(dst, src)

    for key in self.next_observations:
        src = next_obs[key]
        if isinstance(self.observation_space.spaces[key], spaces.Discrete):
            src = np.reshape(src, (self.n_envs,) + self.obs_shape[key])
        dst = self.next_observations[key][self.pos]
        if src.shape != dst.shape or src.dtype != dst.dtype:
            src = np.array(src, copy=True, dtype=dst.dtype).reshape(dst.shape)
        np.copyto(dst, src)

    action = np.reshape(action, (self.n_envs, self.action_dim))
    self.actions[self.pos] = np.array(action)
    self.rewards[self.pos] = np.array(reward)
    self.dones[self.pos] = np.array(done)
    if self.handle_timeout_termination:
        self.timeouts[self.pos] = np.array(
            [info.get("TimeLimit.truncated", False) for info in infos]
        )
    self.pos += 1
    if self.pos == self.buffer_size:
        self.full = True
        self.pos = 0
