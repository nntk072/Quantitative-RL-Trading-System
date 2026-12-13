# Learning

`learning/` constructs and updates supported agents, connects model
architectures to RL algorithms, and manages policy/checkpoint compatibility.
It consumes transition batches from training and does not own market-data
preparation or account execution rules.

| Area | Responsibility |
|---|---|
| `learning/rl/` | PPO/SAC setup, policy distributions, callbacks, optimization, and model loading. |
| `learning/supervised/` | Reference-policy and supervised components used by supported workflows. |
| `learner_factory.py`, contracts | Backend-neutral learner construction and interfaces. |

An algorithm, encoder, action schema, and experiment variant are distinct
choices. Their compatibility is established by the resolver and policy
factory, not by name similarity. PPO is on-policy; SAC uses replay. Their
training diagnostics should be interpreted alongside realized account
outcomes and risk costs.

See the [learning guide](../docs/reference/packages/learning.md),
[model architecture](../docs/architecture/model_and_policy_architecture.md),
and [action schemas](../docs/reference/action_schemas.md).

## Training boundary

```mermaid
flowchart LR
    Batch[Environment transition batch] --> Buffer[Algorithm storage]
    Buffer --> Update[PPO/SAC update]
    Encoder[Model encoder] --> Policy[Policy/value modules]
    Update --> Policy
    Policy --> Checkpoint[Versioned checkpoint]
```

PPO collects on-policy rollouts and updates against the policy that generated
them; SAC stores transitions for off-policy replay. Callbacks can report
diagnostics or shape supported risk costs, but the environment remains the
authority for hard account limits. The learner should not redefine fill,
position, or reward accounting.

## Extension and verification

Add algorithm setup behind the learner factory and explicit backend contract.
Verify action distribution log-probability and entropy behavior, masks,
checkpoint resume, and deterministic inference where applicable. Focused
coverage is under `tests/unit/learning/`; end-to-end transition-to-update tests
live in integration/smoke suites. Learning reward and financial outcome are
separate evidence and must both be reported.

## Purpose

Learning contains reinforcement-learning and reference-learning algorithms that update model parameters from training data.

## Public API

Use the algorithm, callback, and policy interfaces in the `learning` subpackages; training orchestration belongs to `training`.

## Invariants

Keep fitting within the training split and preserve configured seeds, policy contracts, and checkpoint identity.
## Module size exceptions

| Module | Reason |
| --- | --- |
| `rl/callbacks.py` | Callback ordering and checkpoint serialization share lifecycle state; extraction needs callback-order and resume characterization tests. |
| `rl/hybrid.py` | Hybrid action distributions, masking, and graph capture share policy state; extraction needs action, entropy, masking, and capture equivalence tests. |
| `rl/agent.py` | Agent construction binds schemas, environments, policy options, and CUDA hooks; extraction needs configuration-matrix and checkpoint round-trip coverage. |
