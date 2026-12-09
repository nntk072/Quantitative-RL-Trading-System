"""Contracts for the hybrid categorical-continuous PPO action distribution."""

from __future__ import annotations

from typing import Any, cast

import gymnasium as gym
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
import torch
from gymnasium import spaces
from stable_baselines3 import PPO

from decisioning.actions import build_action_schema
from decisioning.trade_setup import (
    TRADE_SETUP_CATEGORY_COUNT,
    build_trade_setup_action_schema,
    decode_trade_setup_execution_choice,
    trade_setup_id_from_box,
)
from learning.rl.callbacks import LearningDiagnosticsCallback
from learning.rl.hybrid import (
    HybridActorHeads,
    HybridBoxDistribution,
    HybridClampedStdMultiInputPolicy,
    TradeSetupConditionedActorHeads,
    TradeSetupConditionedClampedStdMultiInputPolicy,
    TradeSetupConditionedHybridBoxDistribution,
    _encoded_centers,
)
from models.encoders import TCNEncoder
from trading.orders.selection import decode_tp_mode


def _prefer_non_no_trade_setup(policy: Any) -> None:
    actor = getattr(policy, "conditioned_actor", None)
    logits = (
        actor.trade_setup_logits
        if actor is not None
        else policy.action_net.categorical_logits["trade_setup"]
    )
    with torch.no_grad():
        logits.weight.zero_()
        logits.bias.fill_(-10.0)
        logits.bias[12] = 10.0


def test_hybrid_mode_centers_match_existing_box_decoders() -> None:
    sl_tp = _encoded_centers("sl_mode", 0.1)
    units = tuple((value + 1.0) / 2.0 for value in sl_tp)
    assert int(units[0] * 3) == 0
    assert int(units[1] * 3) == 1
    assert abs(units[2] - 0.5) < 0.1
    assert int(units[3] * 3) == 2
    assert _encoded_centers("exit", 0.0) == (-0.5, 0.5)
    assert _encoded_centers("entry_execution", 0.0) == (-0.5, 0.5)

    tp_centers = _encoded_centers("tp_mode", 0.1)
    decoded = [
        decode_tp_mode((center + 1.0) / 2.0, "fixed", 0.1, is_unit=True) for center in tp_centers
    ]
    assert decoded == [
        ("fixed", True),
        ("breakeven", True),
        ("fixed", False),
        ("trailing", True),
    ]


def test_hybrid_distribution_samples_box_actions_and_has_finite_gradients() -> None:
    coordinates = ("intensity", "risk", "sl_mode", "tp_mode", "exit")
    actor = HybridActorHeads(8, coordinates, {"sl_mode": 0.1, "tp_mode": 0.1})
    distribution = HybridBoxDistribution(actor, len(coordinates))
    latent = torch.randn(16, 8)
    means, logits = actor(latent)
    log_std = torch.zeros(len(actor.continuous_indices), requires_grad=True)
    distribution.proba_distribution(means, log_std, logits)

    actions = distribution.sample()
    assert actions.shape == (16, len(coordinates))
    for name, index in actor.categorical_indices.items():
        allowed = actions.new_tensor(actor.centers[name])
        assert torch.isfinite(actions[:, index]).all()
        assert torch.allclose(
            (actions[:, index : index + 1] - allowed[None, :]).abs().min(dim=1).values,
            torch.zeros(16),
        )
    assert torch.isfinite(actions[:, actor.continuous_indices]).all()
    assert torch.isfinite(distribution.log_prob(actions)).all()
    assert torch.isfinite(distribution.entropy()).all()

    objective = -distribution.log_prob(actions).mean() - distribution.entropy().mean()
    torch.autograd.backward(objective)
    assert actor.continuous_mean.weight.grad is not None
    assert actor.categorical_logits["sl_mode"].weight.grad is not None
    assert actor.categorical_logits["tp_mode"].weight.grad is not None
    assert actor.categorical_logits["exit"].weight.grad is not None
    assert torch.isfinite(actor.continuous_mean.weight.grad).all()


def test_hybrid_distribution_deterministic_mode_uses_valid_category_codes() -> None:
    coordinates = ("intensity", "sl_mode", "exit")
    actor = HybridActorHeads(4, coordinates, {"sl_mode": 0.1})
    distribution = HybridBoxDistribution(actor, len(coordinates))
    means, logits = actor(torch.randn(3, 4))
    distribution.proba_distribution(means, torch.zeros(1), logits)

    actions = distribution.mode()
    assert actions.shape == (3, len(coordinates))
    assert torch.isfinite(distribution.log_prob(actions)).all()


def test_hybrid_distribution_reuses_device_constants_after_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    actor = HybridActorHeads(4, ("risk", "sl_mode"), {"sl_mode": 0.1})
    distribution = HybridBoxDistribution(actor, action_width=2)
    means = torch.tensor([[0.25], [0.75]])
    logits = {"sl_mode": torch.zeros((2, 4))}
    distribution.proba_distribution(means, torch.zeros(1), logits)
    classes = {"sl_mode": torch.tensor([2, 3])}
    expected = torch.tensor([[0.25, 0.0], [0.75, 2.0 / 3.0]])

    # The first forward is the graph warm-up that may create per-device constants.
    distribution._pack(means, classes)

    def reject_host_tensor_creation(*args: Any, **kwargs: Any) -> torch.Tensor:
        del args, kwargs
        raise AssertionError("action packing reconstructed a host constant after warm-up")

    monkeypatch.setattr(torch, "tensor", reject_host_tensor_creation)
    monkeypatch.setattr(torch, "as_tensor", reject_host_tensor_creation)
    monkeypatch.setattr(torch.Tensor, "new_tensor", reject_host_tensor_creation)

    packed = distribution._pack(means, classes)

    torch.testing.assert_close(packed, expected)


def test_hybrid_distribution_log_prob_reuses_device_constants_after_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    actor = HybridActorHeads(4, ("risk", "sl_mode"), {"sl_mode": 0.1})
    distribution = HybridBoxDistribution(actor, action_width=2)
    means = torch.tensor([[0.25], [0.75]])
    logits = {"sl_mode": torch.zeros((2, 4))}
    distribution.proba_distribution(means, torch.zeros(1), logits)
    actions = torch.tensor([[0.25, 0.0], [0.75, 2.0 / 3.0]])
    distribution._pack(means, {"sl_mode": torch.tensor([2, 3])})

    def reject_host_tensor_creation(*args: Any, **kwargs: Any) -> torch.Tensor:
        del args, kwargs
        raise AssertionError("log-probability reconstructed a host constant after warm-up")

    monkeypatch.setattr(torch, "tensor", reject_host_tensor_creation)
    monkeypatch.setattr(torch, "as_tensor", reject_host_tensor_creation)
    monkeypatch.setattr(torch.Tensor, "new_tensor", reject_host_tensor_creation)

    log_prob = distribution.log_prob(actions)

    assert torch.isfinite(log_prob).all()


def test_trade_setup_hybrid_distribution_samples_only_each_rows_valid_candidates() -> None:
    coordinates = ("trade_setup", "risk", "exit")
    actor = HybridActorHeads(4, coordinates, {})
    distribution = HybridBoxDistribution(actor, len(coordinates))
    latent = torch.randn(3, 4)
    means, logits = actor(latent)
    masks = torch.zeros((3, TRADE_SETUP_CATEGORY_COUNT), dtype=torch.float32)
    masks[0, 0] = 1.0
    masks[1, 0] = 1.0
    masks[1, 5] = 1.0
    masks[1, 37] = 1.0
    masks[2, 2] = 1.0
    distribution.proba_distribution(
        means, torch.zeros(len(actor.continuous_indices)), logits, masks={"trade_setup": masks}
    )
    probabilities = distribution.trade_setup_probabilities()
    assert probabilities.shape == masks.shape
    assert torch.all(probabilities[~masks.bool()] == 0.0)
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(len(masks)))

    for deterministic in (False, True):
        actions = distribution.get_actions(deterministic=deterministic)
        assert torch.isfinite(actions).all()
        selected = [trade_setup_id_from_box(float(value.detach())) for value in actions[:, 0]]
        assert selected[0] == 0
        assert selected[1] in {0, 5, 37}
        assert selected[2] == 2


def test_trade_setup_distribution_rejects_nonfinite_eligibility_mask() -> None:
    coordinates = ("trade_setup", "risk", "exit")
    actor = HybridActorHeads(4, coordinates, {})
    distribution = HybridBoxDistribution(actor, len(coordinates))
    means, logits = actor(torch.zeros(1, 4))
    mask = torch.zeros((1, TRADE_SETUP_CATEGORY_COUNT), dtype=torch.float32)
    mask[0, 0] = 1.0
    mask[0, 5] = float("nan")

    with pytest.raises(ValueError, match="finite"):
        distribution.proba_distribution(
            means,
            torch.zeros(len(actor.continuous_indices)),
            logits,
            masks={"trade_setup": mask},
        )


def test_setup_conditioned_distribution_rejects_nonfinite_eligibility_mask() -> None:
    coordinates = ("trade_setup", "risk", "sl_mode", "entry_execution", "exit")
    actor = TradeSetupConditionedActorHeads(4, coordinates, {"sl_mode": 0.1})
    distribution = TradeSetupConditionedHybridBoxDistribution(actor, len(coordinates))
    latent = torch.zeros(1, 4)
    setup_logits = actor.trade_setup(latent)
    mask = torch.zeros((1, TRADE_SETUP_CATEGORY_COUNT), dtype=torch.float32)
    mask[0, 0] = 1.0
    mask[0, 5] = float("nan")

    with pytest.raises(ValueError, match="finite"):
        distribution.proba_distribution(
            latent,
            torch.zeros(len(actor.continuous_indices)),
            setup_logits,
            masks={"trade_setup": mask},
        )


def test_trade_setup_distribution_rejects_all_masked_candidates() -> None:
    coordinates = ("trade_setup", "risk", "exit")
    actor = HybridActorHeads(4, coordinates, {})
    distribution = HybridBoxDistribution(actor, len(coordinates))
    means, logits = actor(torch.zeros(1, 4))
    mask = torch.zeros((1, TRADE_SETUP_CATEGORY_COUNT), dtype=torch.float32)

    with pytest.raises(ValueError, match="allow a category"):
        distribution.proba_distribution(
            means,
            torch.zeros(len(actor.continuous_indices)),
            logits,
            masks={"trade_setup": mask},
        )


def test_setup_conditioned_distribution_rejects_all_masked_candidates() -> None:
    coordinates = ("trade_setup", "risk", "sl_mode", "entry_execution", "exit")
    actor = TradeSetupConditionedActorHeads(4, coordinates, {"sl_mode": 0.1})
    distribution = TradeSetupConditionedHybridBoxDistribution(actor, len(coordinates))
    latent = torch.zeros(1, 4)
    setup_logits = actor.trade_setup(latent)
    mask = torch.zeros((1, TRADE_SETUP_CATEGORY_COUNT), dtype=torch.float32)

    with pytest.raises(ValueError, match="allow a category"):
        distribution.proba_distribution(
            latent,
            torch.zeros(len(actor.continuous_indices)),
            setup_logits,
            masks={"trade_setup": mask},
        )


def test_trade_setup_entry_execution_is_a_categorical_policy_choice() -> None:
    schema = build_trade_setup_action_schema(has_entry_execution=True)
    actor = HybridActorHeads(8, schema.names, {})
    distribution = HybridBoxDistribution(actor, schema.width)
    latent = torch.randn(12, 8)
    means, logits = actor(latent)
    execution_bias = torch.zeros_like(logits["entry_execution"])
    execution_bias[::2, 0] = 20.0
    execution_bias[1::2, 1] = 20.0
    logits["entry_execution"] = logits["entry_execution"] + execution_bias
    masks = torch.zeros((len(latent), TRADE_SETUP_CATEGORY_COUNT), dtype=torch.float32)
    masks[:, 0] = 1.0
    masks[1::2, 5] = 1.0
    distribution.proba_distribution(
        means,
        torch.zeros(len(actor.continuous_indices)),
        logits,
        masks={"trade_setup": masks},
    )

    actions = distribution.sample()
    execution_index = schema.indices["entry_execution"]
    centers = actions.new_tensor(_encoded_centers("entry_execution", 0.0))
    assert "entry_execution" in actor.categorical_indices
    assert torch.allclose(
        (actions[:, execution_index : execution_index + 1] - centers[None, :])
        .abs()
        .min(dim=1)
        .values,
        torch.zeros(len(actions)),
    )
    decoded = [
        decode_trade_setup_execution_choice(
            action.clamp(-1.0, 1.0).tolist(),
            schema,
            max_limit_offset_atr=1.0,
            max_limit_ttl_bars=60,
        )
        for action in actions
    ]
    assert {choice.order_type for choice in decoded} == {"market", "limit"}
    assert torch.isfinite(distribution.log_prob(actions)).all()

    loss = -distribution.log_prob(actions).mean()
    cast(Any, loss).backward()
    assert actor.categorical_logits["entry_execution"].weight.grad is not None
    logits = cast(torch.nn.Linear, actor.categorical_logits["entry_execution"])
    assert logits.weight.grad is not None
    assert torch.isfinite(logits.weight.grad).all()
    assert torch.isfinite(distribution.log_prob(actions)).all()
    assert torch.isfinite(distribution.entropy()).all()


def test_trade_setup_conditioned_distribution_masks_and_conditions_execution() -> None:
    torch.manual_seed(91)
    coordinates = ("trade_setup", "risk", "sl_mode", "entry_execution", "exit")
    actor = TradeSetupConditionedActorHeads(8, coordinates, {"sl_mode": 0.1})
    distribution = TradeSetupConditionedHybridBoxDistribution(actor, len(coordinates))
    latent = torch.randn(2, 8)
    trade_setup_logits = actor.trade_setup(latent)
    masks = torch.zeros((2, TRADE_SETUP_CATEGORY_COUNT), dtype=torch.float32)
    masks[0, [0, 5, 31]] = 1.0
    masks[1, [0, 12]] = 1.0
    distribution.proba_distribution(
        latent,
        torch.zeros(len(actor.continuous_indices), requires_grad=True),
        trade_setup_logits,
        masks={"trade_setup": masks},
    )

    assert distribution.trade_setup is not None
    assert torch.all(distribution.trade_setup.probs[~masks.bool()] == 0.0)
    probabilities = distribution.trade_setup_probabilities()
    assert probabilities.shape == masks.shape
    assert torch.all(probabilities[~masks.bool()] == 0.0)
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(len(masks)))
    first, _ = actor.execution(latent[:1], torch.tensor([5]))
    second, _ = actor.execution(latent[:1], torch.tensor([31]))
    assert not torch.allclose(first, second)
    # The selector receives only market latent; changing a proposed execution
    # trade_setup cannot feed back into primary-trade_setup logits.
    assert torch.equal(actor.trade_setup(latent), trade_setup_logits)

    for deterministic in (False, True):
        actions = distribution.get_actions(deterministic=deterministic)
        selected = [trade_setup_id_from_box(float(value.detach())) for value in actions[:, 0]]
        execution_index = actor.categorical_indices["entry_execution"]
        execution_centers = actions.new_tensor(actor.centers["entry_execution"])
        assert torch.allclose(
            (actions[:, execution_index : execution_index + 1] - execution_centers[None, :])
            .abs()
            .min(dim=1)
            .values,
            torch.zeros(len(actions)),
        )
        assert selected[0] in {0, 5, 31}
        assert selected[1] in {0, 12}
        assert torch.isfinite(distribution.log_prob(actions)).all()
        assert torch.isfinite(distribution.entropy()).all()
        assert torch.isfinite(distribution.trade_setup_entropy()).all()
    objective = -distribution.log_prob(actions).mean() - distribution.entropy().mean()
    torch.autograd.backward(objective)
    assert actor.trade_setup_logits.weight.grad is not None
    assert actor.trade_setup_embedding.weight.grad is not None
    assert actor.execution_body[0].weight.grad is not None
    assert actor.continuous_mean.weight.grad is not None
    assert actor.execution_categorical_logits["sl_mode"].weight.grad is not None
    assert actor.execution_categorical_logits["entry_execution"].weight.grad is not None
    assert actor.execution_categorical_logits["exit"].weight.grad is not None
    assert torch.isfinite(actor.trade_setup_embedding.weight.grad).all()


def test_trade_setup_conditioned_entropy_matches_full_category_reference() -> None:
    torch.manual_seed(17)
    coordinates = ("trade_setup", "risk", "sl_mode", "exit")
    actor = TradeSetupConditionedActorHeads(8, coordinates, {"sl_mode": 0.1})
    distribution = TradeSetupConditionedHybridBoxDistribution(actor, len(coordinates))
    latent = torch.randn(3, 8)
    trade_setup_logits = actor.trade_setup(latent)
    masks = torch.zeros((3, TRADE_SETUP_CATEGORY_COUNT), dtype=torch.float32)
    masks[0, 0] = 1.0
    masks[1, [0, 5]] = 1.0
    masks[2, [0, 12, 31, 84]] = 1.0
    log_std = torch.zeros(len(actor.continuous_indices))
    distribution.proba_distribution(
        latent,
        log_std,
        trade_setup_logits,
        masks={"trade_setup": masks},
    )

    actual = distribution.entropy()
    with torch.no_grad():
        all_ids = torch.arange(TRADE_SETUP_CATEGORY_COUNT).repeat(len(latent))
        all_latent = latent.repeat_interleave(TRADE_SETUP_CATEGORY_COUNT, dim=0)
        means, logits = actor.execution(all_latent, all_ids)
        normal = torch.distributions.Normal(means, log_std.exp().expand_as(means))
        normal_entropy = normal.entropy()  # type: ignore[no-untyped-call]
        conditional = normal_entropy.sum(dim=1)
        for values in logits.values():
            categorical = torch.distributions.Categorical(logits=values)
            conditional += categorical.entropy()  # type: ignore[no-untyped-call]
        conditional = conditional.reshape(len(latent), TRADE_SETUP_CATEGORY_COUNT)
        assert distribution.trade_setup is not None
        probs = distribution.trade_setup.probs
        active_probs = probs.clone()
        active_probs[:, 0] = 0.0
        reference = distribution.trade_setup_entropy() + (active_probs * conditional).sum(dim=1)

    assert torch.allclose(actual, reference, atol=1e-6, rtol=1e-6)
    assert torch.isfinite(actual).all()


def test_trade_setup_conditioned_ppo_update_and_checkpoint_roundtrip(tmp_path) -> None:
    env = _TradeSetupOverlayEnv(has_entry_execution=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    diagnostics_path = tmp_path / "learning_diagnostics.csv"
    coordinates = (
        "trade_setup",
        "risk",
        "exit",
        "entry_execution",
        "limit_offset_atr",
        "limit_ttl_bars",
    )
    model = PPO(
        TradeSetupConditionedClampedStdMultiInputPolicy,
        env,
        policy_kwargs={
            "hybrid_action_coordinates": coordinates,
            "trade_setup_mask_key": "trade_setup_mask",
            "trade_setup_embedding_dim": 16,
            "trade_setup_execution_hidden_dim": 32,
            "net_arch": {"pi": [32], "vf": [32]},
            "features_extractor_class": TCNEncoder,
            "features_extractor_kwargs": {
                "seq_len": 8,
                "n_features": 3,
                "account_dim": 6,
            },
        },
        n_steps=2,
        batch_size=2,
        n_epochs=1,
        device=device,
    )
    _prefer_non_no_trade_setup(model.policy)
    model.learn(
        total_timesteps=4,
        callback=LearningDiagnosticsCallback(diagnostics_path),
    )
    training_diagnostics = pd.read_csv(diagnostics_path)
    assert len(training_diagnostics) == 2
    assert training_diagnostics["trade_setup/entropy_mean_nats"].notna().all()
    assert training_diagnostics["entry_execution/entropy_mean_nats"].notna().all()
    assert np.allclose(
        training_diagnostics["entry_execution/market_selection_rate"]
        + training_diagnostics["entry_execution/limit_selection_rate"],
        1.0,
    )
    assert (training_diagnostics["trade_setup/invalid_selection_count"] == 0).all()
    observation, _ = env.reset()
    predicted, _ = model.predict(observation, deterministic=True)
    assert trade_setup_id_from_box(float(predicted[0])) in {0, 12, 51}
    probabilities = model.policy.last_trade_setup_probabilities
    assert isinstance(probabilities, torch.Tensor)
    assert probabilities.shape == (1, TRADE_SETUP_CATEGORY_COUNT)
    probability_sums = torch.sum(probabilities, dim=1)
    assert torch.allclose(probability_sums, torch.ones_like(probability_sums))
    observation_tensor, _ = model.policy.obs_to_tensor(observation)
    _, log_prob, entropy = model.policy.evaluate_actions(
        observation_tensor, torch.as_tensor(predicted, device=model.device).reshape(1, -1)
    )
    stored_action_distribution = model.policy.get_distribution(observation_tensor)
    expected_log_prob = stored_action_distribution.log_prob(
        torch.as_tensor(predicted, device=model.device).reshape(1, -1)
    )
    assert torch.isfinite(log_prob).all()
    assert entropy is not None
    assert torch.isfinite(entropy).all()
    assert torch.allclose(log_prob, expected_log_prob)

    checkpoint = tmp_path / "trade_setup_conditioned_policy.zip"
    model.save(checkpoint)
    loaded = PPO.load(checkpoint, device=device)
    assert loaded.policy.trade_setup_embedding_dim == 16
    assert loaded.policy.trade_setup_execution_hidden_dim == 32
    loaded_action, _ = loaded.predict(observation, deterministic=True)
    assert np.allclose(loaded_action, predicted)


class _TradeSetupOverlayEnv(gym.Env[dict[str, npt.NDArray[np.float32]], npt.NDArray[np.float32]]):
    def __init__(self, *, has_entry_execution: bool = False) -> None:
        self.has_entry_execution = has_entry_execution
        self.observation_space = spaces.Dict(
            {
                "seq": spaces.Box(-1.0, 1.0, (8, 3), dtype=np.float32),
                "seq_mask": spaces.Box(0.0, 1.0, (8,), dtype=np.float32),
                "account": spaces.Box(-10.0, 10.0, (6,), dtype=np.float32),
                "trade_setup_mask": spaces.Box(
                    0.0, 1.0, (TRADE_SETUP_CATEGORY_COUNT,), dtype=np.float32
                ),
            }
        )
        self.action_space = spaces.Box(
            -1.0, 1.0, (6 if has_entry_execution else 3,), dtype=np.float32
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, object] | None = None,
    ) -> tuple[dict[str, npt.NDArray[np.float32]], dict[str, object]]:
        super().reset(seed=seed)
        observation = {
            "seq": np.zeros((8, 3), dtype=np.float32),
            "seq_mask": np.ones(8, dtype=np.float32),
            "account": np.zeros(6, dtype=np.float32),
        }
        mask = np.zeros(TRADE_SETUP_CATEGORY_COUNT, dtype=np.float32)
        mask[[0, 12, 51]] = 1.0
        observation["trade_setup_mask"] = mask
        return observation, {}

    def step(
        self, action: npt.NDArray[np.float32]
    ) -> tuple[dict[str, npt.NDArray[np.float32]], float, bool, bool, dict[str, object]]:
        del action
        observation, _ = self.reset()
        return observation, 0.0, True, False, {}


def test_trade_setup_hybrid_ppo_update_and_checkpoint_roundtrip(tmp_path) -> None:
    env = _TradeSetupOverlayEnv(has_entry_execution=True)
    diagnostics_path = tmp_path / "hybrid_learning_diagnostics.csv"
    model = PPO(
        HybridClampedStdMultiInputPolicy,
        env,
        policy_kwargs={
            "hybrid_action_coordinates": (
                "trade_setup",
                "risk",
                "exit",
                "entry_execution",
                "limit_offset_atr",
                "limit_ttl_bars",
            ),
            "trade_setup_mask_key": "trade_setup_mask",
            "net_arch": {"pi": [32], "vf": [32]},
            "features_extractor_class": TCNEncoder,
            "features_extractor_kwargs": {
                "seq_len": 8,
                "n_features": 3,
                "account_dim": 6,
            },
        },
        n_steps=2,
        batch_size=2,
        n_epochs=1,
        device="cpu",
    )
    _prefer_non_no_trade_setup(model.policy)
    model.learn(
        total_timesteps=4,
        callback=LearningDiagnosticsCallback(diagnostics_path),
    )
    diagnostics = pd.read_csv(diagnostics_path)
    assert diagnostics["entry_execution/entropy_mean_nats"].notna().all()
    assert np.allclose(
        diagnostics["entry_execution/market_selection_rate"]
        + diagnostics["entry_execution/limit_selection_rate"],
        1.0,
    )
    observation, _ = env.reset()
    for deterministic in (False, True):
        action, _ = model.predict(observation, deterministic=deterministic)
        assert trade_setup_id_from_box(float(action[0])) in {0, 12, 51}
        probabilities = model.policy.last_trade_setup_probabilities
        assert isinstance(probabilities, torch.Tensor)
        assert probabilities.shape == (1, TRADE_SETUP_CATEGORY_COUNT)
        probability_sums = torch.sum(probabilities, dim=1)
        assert torch.allclose(probability_sums, torch.ones_like(probability_sums))
    checkpoint = tmp_path / "trade_setup_hybrid_policy.zip"
    model.save(checkpoint)
    loaded = PPO.load(checkpoint, device="cpu")
    action, _ = loaded.predict(observation, deterministic=True)
    assert trade_setup_id_from_box(float(action[0])) in {0, 12, 51}


class _HybridOverlayEnv(gym.Env[dict[str, npt.NDArray[np.float32]], npt.NDArray[np.float32]]):
    def __init__(self) -> None:
        self.observation_space = spaces.Dict(
            {
                "seq": spaces.Box(-1.0, 1.0, (8, 3), dtype=np.float32),
                "seq_mask": spaces.Box(0.0, 1.0, (8,), dtype=np.float32),
                "account": spaces.Box(-10.0, 10.0, (6,), dtype=np.float32),
            }
        )
        self.action_space = spaces.Box(-1.0, 1.0, (12,), dtype=np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[dict[str, npt.NDArray[np.float32]], dict[str, object]]:
        super().reset(seed=seed)
        return {
            "seq": np.zeros((8, 3), dtype=np.float32),
            "seq_mask": np.ones(8, dtype=np.float32),
            "account": np.zeros(6, dtype=np.float32),
        }, {}

    def step(
        self, action: npt.NDArray[np.float32]
    ) -> tuple[dict[str, npt.NDArray[np.float32]], float, bool, bool, dict[str, object]]:
        observation, _ = self.reset()
        return observation, 0.0, True, False, {}


def test_hybrid_ppo_learns_and_roundtrips_policy(tmp_path) -> None:
    coordinates = build_action_schema(
        has_direction=True,
        has_sl_mode=True,
        has_tp_mode=True,
        has_multi_tp=True,
        has_simplex=True,
    ).names
    model = PPO(
        HybridClampedStdMultiInputPolicy,
        _HybridOverlayEnv(),
        policy_kwargs={
            "hybrid_action_coordinates": coordinates,
            "sl_mode_defer_threshold": 0.1,
            "tp_mode_defer_threshold": 0.1,
            "net_arch": {"pi": [32], "vf": [32]},
            "features_extractor_class": TCNEncoder,
            "features_extractor_kwargs": {
                "seq_len": 8,
                "n_features": 3,
                "account_dim": 6,
            },
        },
        n_steps=2,
        batch_size=2,
        n_epochs=1,
        device="cpu",
    )
    model.learn(total_timesteps=4)
    checkpoint = tmp_path / "hybrid_policy.zip"
    model.save(checkpoint)
    loaded = PPO.load(checkpoint, device="cpu")
    observation, _ = _HybridOverlayEnv().reset()
    predicted, _ = loaded.predict(observation, deterministic=True)
    assert predicted.shape == (12,)
    assert torch.isfinite(torch.as_tensor(predicted)).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm accelerator")
@pytest.mark.gpu
def test_hybrid_ppo_accelerator_update_and_roundtrip(tmp_path) -> None:
    coordinates = build_action_schema(
        has_direction=True,
        has_sl_mode=True,
        has_tp_mode=True,
        has_multi_tp=True,
        has_simplex=True,
    ).names
    env = _HybridOverlayEnv()
    model = PPO(
        HybridClampedStdMultiInputPolicy,
        env,
        policy_kwargs={
            "hybrid_action_coordinates": coordinates,
            "sl_mode_defer_threshold": 0.1,
            "tp_mode_defer_threshold": 0.1,
            "net_arch": {"pi": [32], "vf": [32]},
            "features_extractor_class": TCNEncoder,
            "features_extractor_kwargs": {
                "seq_len": 8,
                "n_features": 3,
                "account_dim": 6,
            },
        },
        n_steps=2,
        batch_size=2,
        n_epochs=1,
        device="cuda",
    )
    model.learn(total_timesteps=4)
    torch.cuda.synchronize()
    checkpoint = tmp_path / "hybrid_policy_accelerator.zip"
    model.save(checkpoint)
    loaded = PPO.load(checkpoint, device="cuda")
    observation, _ = env.reset()
    predicted, _ = loaded.predict(observation, deterministic=True)
    assert predicted.shape == (12,)
    assert torch.isfinite(torch.as_tensor(predicted)).all()
